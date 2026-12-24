"""
run_adas_lanes_v3.py -- run_adas_lanes_v2.py plus two decision-speed options (27 Nov 2026). v2 is left unchanged.

  --decision-process        run the decision layer in its own OS process (src/decision_process.py): no GIL sharing
                            with the model lanes. Not combinable with --feature-log / --profile-decision / --dashboard
                            (they hook methods of the in-process layer object). The decision log (--decision-log) is
                            unaffected and records every output.
  --decision-core N         core for the decision process (default 5; cores 0-4 are main, YOLO and TwinLiteNet+ lanes)
  --fast-decision           output-identical hot-spot replacements (src/decision_speedup.py), in either mode

Everything below is the v2 text.

run_adas_lanes_v2.py -- the archC_w2 -> decision -> STM32 runner with a path_v2 decision layer.

NEW CODE (path_v2). Runs the INHERITED, unmodified run_adas_lanes.main() (same options, same lanes-pipeline hooks,
same ControlTx / AdasLink / feature log / dashboard / profiler) after rebinding the module's DecisionLayer name to a
path_v2 layer. Two extra options are consumed here and removed before run_adas_lanes parses its own:

  --path-layer {obstacle,final,3c,3b,3a,baseline}   default final (= DecisionLayerV5: Phase 3c corridor + Phase 5)
                                           obstacle = DecisionLayerV6 (Phase 7, src/obstacle_aware.py)
  --traffic-side {right,left}              default right (US / UAE: oncoming on the left); India / Japan: left
  --scene-gate {on,off}                    default off (final layer: Phase 3c gate bypassed; see JETSON_JAPAN_RESULT)

Usage on the Jetson, from ~/sequential_pipeline (the full command is in docs/JETSON_RUN.md, Test B):
  python3 ~/path_v2/src/run_adas_lanes_v2.py --path-layer final --lanes-dir cpu_lanes --port /dev/ttyACM0 \
      --camera-profile road_mp4 --v-max 0.30 [--feature-log f.jsonl --profile-decision p.csv --dashboard ...] \
      -- --arch archc --archc-workers 2 --decision-thread --camera-fps 30 --max-frames 0 --baseline-dir . \
      --harness-dir ./dvsr_experiment --twin-engine ./twinlite_384x640_int8.engine \
      --yolo-engine ./yolov8n_int8_old.engine --video ./road.mp4 --out adas_runs --tag v2_final --quiet
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("DECISION_SRC", os.path.join(ROOT, "inherited", "decision_src"))
for p in (os.path.join(ROOT, "inherited", "jetson"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def _take(argv, name, default):
    if name in argv:
        i = argv.index(name)
        val = argv[i + 1]
        del argv[i:i + 2]
        return val
    for i, a in enumerate(argv):
        if a.startswith(name + "="):
            del argv[i]
            return a.split("=", 1)[1]
    return default


head = sys.argv[:sys.argv.index("--")] if "--" in sys.argv else sys.argv[:]
tail = sys.argv[len(head):]
LAYER = _take(head, "--path-layer", "final")
SIDE = _take(head, "--traffic-side", "right")
# Phase 3c scene gate (final layer only). Default OFF since 24 Nov: it measured a TwinLiteNet+ top-edge artefact
# and gated 73 % of japan_road on the Jetson (docs/JETSON_JAPAN_RESULT.md). 'on' reproduces the road.mp4 results.
GATE = _take(head, "--scene-gate", "off")
if LAYER not in ("obstacle", "final", "3c", "3b", "3a", "baseline") or SIDE not in ("right", "left") or GATE not in ("on", "off"):
    sys.exit("run_adas_lanes_v2.py: --path-layer final|3c|3b|3a|baseline, --traffic-side right|left, "
             "--scene-gate on|off")
sys.argv = head + tail

import decision_layer_v2 as V  # noqa: E402
import run_adas_lanes  # noqa: E402  (inherited, unmodified)

# Dashboard / feature log (25 Nov, docs/AUDIT_TTC_VELOCITY.md): v2 = FeatureTapV2 + dashboard_v2 (TTC status, closing
# speed, decision object, braking state, ages, units). v1 = the inherited ones. Neither changes a decision.
# v5 (default since 25 Nov, user's choice of design B): the same FeatureTapV2 record, table layout (dashboard_v5).
DASH = _take(head, "--dash", "v5")
if DASH not in ("v5", "v2", "v1"):
    sys.exit("run_adas_lanes_v2.py: --dash v5|v2|v1")
# Centre-line geometry (obstacle layer; user, 25 Nov): "pitch,mount" used ONLY by the centre-line estimator and the
# steering path; obstacles / TTC / closing speed keep --pitch/--mount-height. road.mp4: 0.31,0.512 (the 24 Nov
# centre line) with --pitch -9.11 --mount-height 0.291 (corrected ranging). Omitted = one geometry for everything.
CLG = _take(head, "--centerline-geometry", None)
CL_GEOMETRY = tuple(float(v) for v in CLG.split(",")) if CLG else None
sys.argv = head + tail
if DASH in ("v2", "v5"):
    import feature_tap_v2  # noqa: E402
    run_adas_lanes.FeatureTap = feature_tap_v2.FeatureTapV2
    if DASH == "v5":
        import dashboard_v5  # noqa: E402
        run_adas_lanes.DashboardSender = dashboard_v5.DashboardSenderV5
    else:
        import dashboard_v2  # noqa: E402
        run_adas_lanes.DashboardSender = dashboard_v2.DashboardSenderV2

PROC = "--decision-process" in head
if PROC:
    head.remove("--decision-process")
FAST = "--fast-decision" in head
if FAST:
    head.remove("--fast-decision")
DCORE = int(_take(head, "--decision-core", "5"))
sys.argv = head + tail
if PROC:
    bad = [o for o in ("--feature-log", "--profile-decision", "--dashboard") if any(x.startswith(o) for x in head)]
    if bad:
        sys.exit(f"run_adas_lanes_v3.py: {', '.join(bad)} cannot be used with --decision-process")

if LAYER == "obstacle":           # Phase 7: final (gate off) + obstacle-aware trajectory / speed
    run_adas_lanes.DecisionLayer = lambda car: V.DecisionLayerV6(car, traffic_side=SIDE, cl_geometry=CL_GEOMETRY)
elif LAYER == "final":
    run_adas_lanes.DecisionLayer = lambda car: V.DecisionLayerV5(car, traffic_side=SIDE, scene_gate=(GATE == "on"))
elif LAYER != "baseline":
    run_adas_lanes.DecisionLayer = {"3a": V.DecisionLayerV2, "3b": V.DecisionLayerV3b, "3c": V.DecisionLayerV3c}[LAYER]

_base_factory = run_adas_lanes.DecisionLayer
if PROC:                          # 27 Nov: decision layer in its own process (same layer, same arguments)
    import atexit  # noqa: E402
    import dataclasses  # noqa: E402

    import decision_process  # noqa: E402

    def _proc_factory(car):
        spec = {"layer": LAYER, "car": dataclasses.asdict(car), "side": SIDE, "gate": GATE == "on",
                "cl_geometry": CL_GEOMETRY, "fast": FAST}
        lay = decision_process.ProcessDecisionLayer(spec, core=DCORE)
        atexit.register(lay.close)
        print(f"[path_v2] decision process pid {lay.pid}, core {DCORE}" + (", fast hot spots" if FAST else ""),
              flush=True)
        return lay
    run_adas_lanes.DecisionLayer = _proc_factory
elif FAST:                        # 27 Nov: output-identical hot-spot replacements, in process
    import decision_speedup  # noqa: E402

    def _fast_factory(car):
        lay = _base_factory(car)
        print(f"[path_v2] fast hot spots: {decision_speedup.apply(lay)}", flush=True)
        return lay
    run_adas_lanes.DecisionLayer = _fast_factory

if __name__ == "__main__":      # (the spawned dashboard process re-imports this file; it does not print or decide)
    print(f"[path_v2] dashboard / feature log: {DASH}", flush=True)
    print(f"[path_v2] decision layer: {LAYER} (traffic side {SIDE}"
          + (f", scene gate {GATE})" if LAYER == "final" else
             ", scene gate off, obstacle-aware" + (f", centre-line geometry pitch {CL_GEOMETRY[0]} mount "
                                                    f"{CL_GEOMETRY[1]}" if CL_GEOMETRY else "") + ")"
             if LAYER == "obstacle" else ")"), flush=True)
    run_adas_lanes.main()
