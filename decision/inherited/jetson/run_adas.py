#!/usr/bin/env python3
"""
run_adas.py -- camera/video -> perception -> decision & control -> 9-byte UART -> STM32.

The perception side is the measured harness ``dvsr_experiment/dvsr_pipeline.py`` (UNMODIFIED, md5
81f1ecb6...). Its main loop calls ``busy_wait_ms()`` -- the 7.3 ms decision-layer stand-in -- after each
output is released. This wrapper replaces that one function with the real decision layer, at exactly
the place the stand-in occupied, so the harness's own latency/decision_ms logging now measures the
real thing. Nothing else in the harness changes. Commands go out on a separate fixed-rate thread
(control_tx.py), so inference delays cannot stall the command stream.

    # on the Jetson, from ~/sequential_pipeline (where engines, road.mp4, parallel_37fps.py live):
    python3 ~/adas_integration/jetson/run_adas.py --port auto --v-max 0.30 --control-log ctl.csv -- \
        --mode dec --k-max 2 --camera-fps 30 --max-frames 3000 \
        --baseline-dir . --twin-engine ./twinlite_384x640_int8.engine \
        --yolo-engine ./yolov8n_int8_old.engine --video ./road.mp4 --out adas_runs --tag adas_dec_k2 --quiet

    --port none   : dry run, no serial (packets are still built and logged)

Supported harness modes: seq, dec, dvsr (they expose the masks used for each frame). Use a FULL-FRAME
detector for control (``--mode dec`` or ``--mode seq --full-frame-roi``): the decision layer was
validated with full-frame detections, and the road-shaped ROI halves on-road recall (BDD100K).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from adas_link import AdasLink  # noqa: E402
from control_tx import ControlTx, Mailbox  # noqa: E402
from decision_layer import CarConfig, DecisionLayer, scale_detections  # noqa: E402


class NullLink:
    """--port none: accepts packets, sends nothing."""
    stats = {}

    def start(self):
        return self

    def send_packet(self, pkt):
        return True

    def request_status(self):
        return True

    def close(self):
        pass

    def summary(self):
        return "dry run (no serial)"


def main():
    if "--" not in sys.argv:
        sys.exit("usage: run_adas.py [adas options] -- <dvsr_pipeline options>")
    k = sys.argv.index("--")
    own, harness_argv = sys.argv[1:k], sys.argv[k + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness-dir", default=os.environ.get("HARNESS_DIR", "dvsr_experiment"),
                    help="folder containing dvsr_pipeline.py")
    ap.add_argument("--port", default="auto", help="auto | /dev/ttyACM0 | /dev/serial/by-id/... | COMx | none")
    ap.add_argument("--tx-hz", type=float, default=50.0)
    ap.add_argument("--max-age-ms", type=float, default=250.0)
    ap.add_argument("--v-max", type=float, default=0.30, help="speed cap, m/s (report: 0.30 operating)")
    ap.add_argument("--lane-width", type=float, default=0.46)
    ap.add_argument("--adjacent", default="left", choices=["left", "right", "none"])
    ap.add_argument("--mount-height", type=float, default=0.20)
    ap.add_argument("--pitch", type=float, default=8.0)
    ap.add_argument("--camera-x", type=float, default=0.0)
    ap.add_argument("--control-log", default="adas_control.csv", help="per-command TX log")
    ap.add_argument("--decision-log", default="adas_decisions.csv", help="per-frame decision log")
    a = ap.parse_args(own)

    sys.path.insert(0, os.path.abspath(a.harness_dir))
    import dvsr_pipeline as H                                   # unmodified harness

    car = CarConfig(lane_width_m=a.lane_width, adjacent_side="" if a.adjacent == "none" else a.adjacent,
                    mount_height_m=a.mount_height, pitch_deg=a.pitch, camera_x_offset_m=a.camera_x,
                    v_max_mps=a.v_max)
    layer = DecisionLayer(car)
    link = NullLink() if a.port == "none" else AdasLink(a.port).start()
    if a.port != "none" and not link.wait_connected(3.0):
        print("[adas] WARNING: STM32 not connected yet; commands will start when it appears", flush=True)
    mailbox = Mailbox()
    tx = ControlTx(link, mailbox, tx_hz=a.tx_hz, max_age_s=a.max_age_ms / 1e3, log_path=a.control_log)
    tx.start()

    holder = {"f": None, "dets": None, "pipe": None}
    drows = []
    orig_make = H.make_pipeline_class

    def make(base, cuda):
        Base = orig_make(base, cuda)

        class WithHook(Base):
            def __init__(self, *args, **kw):
                super().__init__(*args, **kw)
                holder["pipe"] = self

            def step_seq(self, f):
                r = super().step_seq(f)
                holder["f"], holder["dets"] = f, r[0]
                return r

            def step_dec(self, f):
                r = super().step_dec(f)
                holder["f"], holder["dets"] = f, r[0]
                return r

            def step_dvsr(self, f, src):
                r = super().step_dvsr(f, src)
                holder["f"], holder["dets"] = f, r[0]
                return r
        return WithHook

    def decision(ms=0.0, mode="busy"):                          # replaces the 7.3 ms stand-in
        f, pipe = holder["f"], holder["pipe"]
        holder["f"] = None
        if f is None or pipe is None or pipe.mask is None:
            return
        m = pipe.mask
        da = m["da"]
        ll = m["ll"] if m["ll"] is not None else np.zeros_like(da)
        h, w = f.image.shape[:2]
        dets = scale_detections(holder["dets"] or [], w, h)
        out = layer.step(da, ll, dets, t_capture=f.t_cap, speed_mps=tx.applied_speed_mps())
        out.frame_idx = f.idx
        mailbox.put(out)
        drows.append([f.idx, f"{f.t_cap:.6f}", f.idx - m["idx"], len(dets), out.valid,
                      f"{out.steer_deg:+.3f}", f"{out.speed_mps:.4f}", f"{out.speed_pp_mps:.4f}",
                      out.threat, out.perception_state, out.planner_state, out.safety_state,
                      f"{out.lateral_offset_m:+.3f}", f"{out.closest_distance_m:.3f}",
                      f"{out.closest_ttc_s:.3f}", f"{out.control_ms:.2f}", out.pursuit_reason])

    H.make_pipeline_class = make
    H.busy_wait_ms = decision
    if not any(x in harness_argv for x in ("--mode",)):
        sys.exit("harness options must include --mode (seq, dec or dvsr)")
    mode = harness_argv[harness_argv.index("--mode") + 1]
    if mode not in ("seq", "dec", "dvsr"):
        sys.exit(f"--mode {mode} does not expose per-frame masks; use seq, dec or dvsr")
    t0 = time.perf_counter()
    try:
        H.main(harness_argv)
    finally:
        tx.stop()
        link.close()
        with open(a.decision_log, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["frame_idx", "t_capture", "mask_age_frames", "n_dets", "path_valid",
                         "steer_deg_left", "speed_mps", "speed_pp_mps", "threat", "perception",
                         "planner", "safety", "offset_m", "closest_m", "closest_ttc_s", "control_ms",
                         "pursuit_reason"])
            wr.writerows(drows)
        cms = [float(r[15]) for r in drows]
        print(f"[adas] {len(drows)} decisions in {time.perf_counter() - t0:.1f} s; decision cost "
              f"mean {np.mean(cms) if cms else float('nan'):.2f} ms p95 "
              f"{np.percentile(cms, 95) if cms else float('nan'):.2f} ms; TX sent {tx.n_sent}, "
              f"stop-for-stale {tx.n_stale}", flush=True)
        print(f"[adas] link: {link.summary()}", flush=True)
        print(f"[adas] logs: {a.decision_log}, {a.control_log}", flush=True)


if __name__ == "__main__":
    main()
