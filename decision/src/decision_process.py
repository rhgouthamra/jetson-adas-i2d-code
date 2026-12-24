"""decision_process.py -- run the decision layer in its own OS process (27 Nov 2026).

NEW CODE (path_v2). Why: on the Orin the decision step ran beside the two model lanes in ONE Python process and
spent about 8 ms per frame waiting for the GIL (23 Nov profile: 24.0 ms wall = 16.1 ms CPU + 7.9 ms wait).
A separate process has its own interpreter and GIL, so the decision work and the lanes no longer block each other.

ProcessDecisionLayer has the same step(da, ll, detections, t_capture, speed_mps) -> DecisionOutput call as the
decision layers, so the inherited runner (run_adas_lanes.main, unmodified) uses it without any change: its decision
thread sends the frame and blocks on the pipe (which releases the GIL) until the child returns the output.

The child builds the SAME layer from the same arguments, so its outputs are identical to an in-process layer
(checked by analysis/speed_harness.py --proc). Not supported in this mode, because they wrap methods of the layer
object itself: --feature-log, --profile-decision, --dashboard (run_adas_lanes_v3.py refuses them).
"""
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _paths():
    sys.dont_write_bytecode = True
    os.environ.setdefault("DECISION_SRC", os.path.join(ROOT, "inherited", "decision_src"))
    for p in (os.path.join(ROOT, "inherited", "jetson"), HERE):
        if p not in sys.path:
            sys.path.insert(0, p)


def build_layer(spec):
    """spec: dict(layer, car (CarConfig kwargs), side, gate, cl_geometry, fast). Same constructors as run_adas_lanes_v2."""
    _paths()
    import decision_layer_v2 as V
    from decision_layer import CarConfig, DecisionLayer
    car = CarConfig(**spec["car"])
    name = spec["layer"]
    if name == "obstacle":
        layer = V.DecisionLayerV6(car, traffic_side=spec["side"], cl_geometry=spec.get("cl_geometry"))
    elif name == "final":
        layer = V.DecisionLayerV5(car, traffic_side=spec["side"], scene_gate=spec.get("gate", False))
    elif name == "baseline":
        layer = DecisionLayer(car)
    else:
        layer = {"3a": V.DecisionLayerV2, "3b": V.DecisionLayerV3b, "3c": V.DecisionLayerV3c}[name](car)
    if spec.get("fast"):
        import decision_speedup
        decision_speedup.apply(layer)
    return layer


def _worker(conn, spec, core):
    if core is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {int(core)})
        except OSError as e:
            print(f"[decision-process] could not pin to core {core}: {e}", flush=True)
    try:
        layer = build_layer(spec)
        conn.send(("ready", os.getpid()))
    except Exception as e:                                  # report construction errors to the parent
        conn.send(("error", repr(e)))
        return
    while True:
        msg = conn.recv()
        if msg is None:
            break
        da, ll, dets, t_cap, speed = msg
        try:
            out = layer.step(da, ll, dets, t_capture=t_cap, speed_mps=speed)
            conn.send(("ok", out))
        except Exception as e:
            conn.send(("error", repr(e)))
    conn.close()


class ProcessDecisionLayer:
    """Drop-in for a decision layer: step() runs in a child process. One request in flight at a time."""

    def __init__(self, spec, core=None, timeout_s=30.0):
        ctx = mp.get_context("spawn")                       # never fork a process that holds a CUDA context
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child, spec, core), daemon=True, name="decision")
        self._proc.start()
        if not self._conn.poll(timeout_s):
            raise RuntimeError("decision process did not start")
        kind, val = self._conn.recv()
        if kind != "ready":
            raise RuntimeError(f"decision process failed to build the layer: {val}")
        self.pid = val
        self.last_rtt_ms = 0.0

    def step(self, da, ll, detections, t_capture, speed_mps):
        t0 = time.perf_counter()
        self._conn.send((da, ll, detections, t_capture, speed_mps))
        kind, val = self._conn.recv()                       # blocks here; the GIL is released while waiting
        self.last_rtt_ms = (time.perf_counter() - t0) * 1e3
        if kind != "ok":
            raise RuntimeError(f"decision process: {val}")
        return val

    def close(self):
        try:
            self._conn.send(None)
            self._proc.join(2.0)
        except (OSError, EOFError, BrokenPipeError):
            pass
        if self._proc.is_alive():
            self._proc.terminate()
