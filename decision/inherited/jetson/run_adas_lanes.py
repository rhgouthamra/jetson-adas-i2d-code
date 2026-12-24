#!/usr/bin/env python3
"""
run_adas_lanes.py -- the real decision layer + STM32 link on Architecture C with CPU lanes (archc_w2:
same frame to TwinLiteNet+ and YOLOv8n, each model's CPU work on its own pinned lane, main lane on core 0).

The perception side is cpu_lanes/lanes_pipeline.py, UNMODIFIED. It imports busy_wait_ms (the 7.3 ms
decision stand-in) from dvsr_pipeline inside main(), so replacing dvsr_pipeline.busy_wait_ms before main()
puts the real decision layer exactly where the stand-in was. Work.segment / Work.detect are wrapped only to
copy each frame's masks and detections; their work and timing are untouched.

Inline (default): the archc main lane emits frame N only after BOTH models returned N and runs the decision
before taking N+1, so the decision is exactly frame N. The cost is that the decision (about 11 ms on the Orin)
lengthens the main-lane cycle: 25.9 + 11 = 36.9 ms against a 33.3 ms camera period at 30 FPS.

--decision-thread (lanes_pipeline's own option): the decision runs on its own thread (--main-cores) and the
main lane moves on to N+1 at once. The decision always takes the NEWEST frame with both results, and a
queued older frame is skipped (latest-wins, as a controller should). Skipped frames appear in the harness
log with decision_ms of about 0 and are absent from --decision-log, so the gaps in frame_idx are the skips.

    cd ~/sequential_pipeline
    python3 ~/adas_integration/jetson/run_adas_lanes.py --lanes-dir cpu_lanes --port /dev/ttyACM0 --v-max 0.30 \
        --control-log adas_w2_control.csv --decision-log adas_w2_decisions.csv -- \
        --arch archc --archc-workers 2 --camera-fps 30 --max-frames 900 --baseline-dir . \
        --harness-dir ./dvsr_experiment --twin-engine ./twinlite_384x640_int8.engine \
        --yolo-engine ./yolov8n_int8_old.engine --video ./road.mp4 --out adas_runs --tag adas_archc_w2 --quiet
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from adas_link import AdasLink  # noqa: E402
from control_tx import ControlTx, Mailbox  # noqa: E402
from decision_layer import CarConfig, DecisionLayer, scale_detections  # noqa: E402
from decision_profiler import DecisionProfiler  # noqa: E402
from feature_tap import FeatureTap  # noqa: E402
from dashboard import DashboardSender  # noqa: E402
from run_adas import NullLink  # noqa: E402


# Camera geometry the decision layer projects masks with (CarConfig). Only these numbers differ; the decision
# code and its thresholds are identical for both.
#   rc        the RC car's IMX219 mount (decision_layer.CarConfig defaults, validated in simulation).
#   road_mp4  fitted 23 Nov to road.mp4's own TwinLiteNet+ lane masks (12,396 frames): ego-lane width in pixels is
#             linear in the row, width = 1.125 * (row - 189.8) -> horizon row 189.8 (pitch 0.31 deg for the model's
#             fy 411.7) and, keeping the car's 0.46 m lane (a scale world, so the RC thresholds stay meaningful),
#             mount height 0.512 m. Model vs measured lane width agrees within 5 px at rows 300-350.
#             With 'rc' on road.mp4: BRAKE on 898/900 frames (motors never move); with 'road_mp4': MONITOR 265,
#             CAUTION 517, BRAKE 111, IGNORE 7, moving on 80 % of frames.
CAMERA_PROFILES = {
    "rc": {"pitch_deg": 8.0, "mount_height_m": 0.20, "lane_width_m": 0.46},
    "road_mp4": {"pitch_deg": 0.31, "mount_height_m": 0.512, "lane_width_m": 0.46},
}


def opt(argv, name, default=None):
    if name in argv:
        return argv[argv.index(name) + 1]
    for x in argv:
        if x.startswith(name + "="):
            return x.split("=", 1)[1]
    return default


def strip_arch_a_banner(text: str) -> str:
    """parallel_37fps.ParallelPipeline.__init__ prints an 'ARCHITECTURE A + GPU ROI ... YOLO(N) ||
    TwinLiteNet+(N+1)' summary. lanes_pipeline only builds that object to load the engines and reuse its
    pre/post-processing, so the block describes a schedule that is NOT running. Remove just that block
    (separator, title, separator, settings, separator); keep the engine-loading lines."""
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if "PARALLEL ADAS PIPELINE" in ln and "ARCHITECTURE A" in ln:
            start = i - 1 if i > 0 and lines[i - 1].startswith("=") else i
            seps = [j for j in range(i + 1, len(lines)) if lines[j].startswith("=")]
            if len(seps) >= 2:
                return "\n".join(lines[:start] + lines[seps[1] + 1:])
    return text


def archc_banner(lp_argv, port: str, tx_hz: float = 50.0, cam_desc: str = "") -> str:
    workers = opt(lp_argv, "--archc-workers", "2")
    nopin = "--no-pin" in lp_argv
    def cores(flag, d):
        c = opt(lp_argv, flag, d)
        return "unpinned" if nopin else ("cores " if "," in c or "-" in c else "core ") + c
    if workers == "2":
        sched = [f"  TwinLiteNet+:     own lane, {cores('--seg-cores', '3,4')}  (384x640)",
                 f"  YOLOv8n:          own lane, {cores('--det-cores', '1,2')}  (640x640, full frame)",
                 f"  Main lane:        {cores('--main-cores', '0')}  (frame N to both lanes, release N when both done)"]
    else:
        sched = [f"  Both models:      one thread, {cores('--serial-cores', '1,2')}  (v4 order)"]
    dec = ("own thread, " + cores("--main-cores", "0") + "  (latest frame wins)"
           if "--decision-thread" in lp_argv else "inline in the main lane (next frame waits for it)")
    fps = opt(lp_argv, "--camera-fps", "30")
    bar = "=" * 64
    return "\n".join([bar, f"  ARCHITECTURE C + CPU LANES (archc_w{workers})  ->  real decision  ->  STM32", bar,
                      "  Frame schedule:   SAME frame to both models, no ROI"] + sched +
                     [f"  Decision:         {dec}",
                      f"  Camera:           {'free-run' if fps in ('0', '0.0') else fps + ' FPS paced'}, "
                      f"{opt(lp_argv, '--video', './road.mp4')}"] +
                     ([f"  Camera model:     {cam_desc}"] if cam_desc else []) +
                     [f"  STM32 link:       {port}, commands at {tx_hz:g} Hz"
                      + ("  (dry run, nothing sent)" if port == "none" else ""), bar, ""])


def install_banner_fix(lp_argv, port: str, tx_hz: float, cam_desc: str = ""):
    """Wrap ParallelPipeline.__init__ (frozen file untouched): drop its Architecture-A banner, print ours.
    Only for the real Jetson backend (the emu/laptop backends patch modules before importing it)."""
    if opt(lp_argv, "--backend", "jetson") != "jetson":
        return
    import contextlib
    import io
    import parallel_37fps as base
    orig_init = base.ParallelPipeline.__init__

    def init(self, *args, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            orig_init(self, *args, **kw)
        sys.stdout.write(strip_arch_a_banner(buf.getvalue()))
        print(archc_banner(lp_argv, port, tx_hz, cam_desc), flush=True)

    base.ParallelPipeline.__init__ = init


def main():
    if "--" not in sys.argv:
        sys.exit("usage: run_adas_lanes.py [adas options] -- <lanes_pipeline options>")
    k = sys.argv.index("--")
    own, lp_argv = sys.argv[1:k], sys.argv[k + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes-dir", default="cpu_lanes", help="folder containing lanes_pipeline.py")
    ap.add_argument("--port", default="auto")
    ap.add_argument("--tx-hz", type=float, default=50.0)
    ap.add_argument("--max-age-ms", type=float, default=250.0)
    ap.add_argument("--v-max", type=float, default=0.30)
    ap.add_argument("--lane-width", type=float, default=None)
    ap.add_argument("--adjacent", default="left", choices=["left", "right", "none"])
    ap.add_argument("--camera-profile", default="rc", choices=sorted(CAMERA_PROFILES),
                    help="rc = the car's IMX219 mount (validated); road_mp4 = geometry fitted to road.mp4's lane "
                         "masks (scale world). Explicit --pitch / --mount-height / --lane-width override it.")
    ap.add_argument("--mount-height", type=float, default=None)
    ap.add_argument("--pitch", type=float, default=None)
    ap.add_argument("--camera-x", type=float, default=0.0)
    ap.add_argument("--control-log", default="adas_w2_control.csv")
    ap.add_argument("--decision-log", default="adas_w2_decisions.csv")
    ap.add_argument("--feature-log", default=None, metavar="JSONL",
                    help="per decided frame: centre line, lateral deviation, obstacles with TTC, decision, "
                         "command bytes, STM32 echo (feature_tap.py)")
    ap.add_argument("--dashboard", action="store_true",
                    help="live visual output in a separate process (core 5): browser at http://<jetson-ip>:PORT/")
    ap.add_argument("--dashboard-port", type=int, default=8080)
    ap.add_argument("--dashboard-host", default="0.0.0.0", help="0.0.0.0 = reachable from the lab network")
    ap.add_argument("--dashboard-video", default=None, metavar="MP4", help="also save the dashboard as a video")
    ap.add_argument("--dashboard-window", action="store_true", help="also open a window (monitor on the Jetson)")
    ap.add_argument("--dashboard-core", type=int, default=5)
    ap.add_argument("--profile-decision", default=None, metavar="CSV",
                    help="time every DecisionLayer stage (wall + thread CPU) and write per-frame rows here")
    a = ap.parse_args(own)

    if opt(lp_argv, "--arch") not in ("archc", "serial"):
        sys.exit("run_adas_lanes.py supports --arch archc (and serial): frame N is emitted and decided before N+1")

    for d in (opt(lp_argv, "--harness-dir", "./dvsr_experiment"), opt(lp_argv, "--baseline-dir", "."), a.lanes_dir):
        sys.path.insert(0, os.path.abspath(d))
    import dvsr_pipeline as H                     # unmodified; lanes_pipeline imports busy_wait_ms from here
    import lanes_pipeline as LP                   # unmodified
    prof_vals = CAMERA_PROFILES[a.camera_profile]
    lane_w = a.lane_width if a.lane_width is not None else prof_vals["lane_width_m"]
    mount = a.mount_height if a.mount_height is not None else prof_vals["mount_height_m"]
    pitch = a.pitch if a.pitch is not None else prof_vals["pitch_deg"]
    cam_desc = (f"{a.camera_profile} profile: pitch {pitch:g} deg, mount {mount:g} m, lane {lane_w:g} m"
                + ("  (fitted to road.mp4, scale world)" if a.camera_profile == "road_mp4" else ""))
    dash = (DashboardSender(opt(lp_argv, "--video", "./road.mp4"), a.dashboard_host, a.dashboard_port,
                            a.dashboard_video, a.dashboard_window, a.dashboard_core) if a.dashboard else None)
    install_banner_fix(lp_argv, a.port, a.tx_hz, cam_desc)

    car = CarConfig(lane_width_m=lane_w, adjacent_side="" if a.adjacent == "none" else a.adjacent,
                    mount_height_m=mount, pitch_deg=pitch, camera_x_offset_m=a.camera_x,
                    v_max_mps=a.v_max)
    layer = DecisionLayer(car)
    link = NullLink() if a.port == "none" else AdasLink(a.port).start()
    if a.port != "none" and not link.wait_connected(3.0):
        print("[adas] WARNING: STM32 not connected yet; commands will start when it appears", flush=True)
    mailbox = Mailbox()
    tx = ControlTx(link, mailbox, tx_hz=a.tx_hz, max_age_s=a.max_age_ms / 1e3, log_path=a.control_log)
    tx.start()

    lock = threading.Lock()
    segs, dets_by = {}, {}                        # frame idx -> mask record / (detections, frame shape)
    orig_seg, orig_det = LP.Work.segment, LP.Work.detect

    def seg_hook(self, f, io, S, with_roi=True):
        m = orig_seg(self, f, io, S, with_roi)
        with lock:
            segs[f.idx] = m
        return m

    def det_hook(self, f, roi, io, S):
        d = orig_det(self, f, roi, io, S)
        with lock:
            dets_by[f.idx] = (d, f.image.shape[:2], f.t_cap)
        return d

    LP.Work.segment, LP.Work.detect = seg_hook, det_hook
    drows = []

    prof = DecisionProfiler().instrument(layer) if a.profile_decision else None
    tap = (FeatureTap(a.feature_log, link).instrument(layer)                 # outside the profiler
           if (a.feature_log or dash is not None) else None)

    def nosec(label):
        return contextlib.nullcontext()

    def decide_frame() -> bool:
        sec = prof.section if prof is not None else nosec
        with sec("lock"):
            lock.acquire()
        try:
            both = set(segs) & set(dets_by)
            if not both:
                return False
            idx = max(both)
            m = segs[idx]
            dets, (h, w), t_cap = dets_by[idx]
            for d in [i for i in segs if i <= idx]:
                del segs[d]
            for d in [i for i in dets_by if i <= idx]:
                del dets_by[d]
        finally:
            lock.release()
        if prof is not None:
            prof.set_idx(idx)
        with sec("prep"):
            da = m["da"]
            ll = m["ll"] if m["ll"] is not None else np.zeros_like(da)
            sd = scale_detections(dets or [], w, h)
        with sec("step"):
            out = layer.step(da, ll, sd, t_capture=t_cap, speed_mps=tx.applied_speed_mps())
        out.frame_idx = idx
        mailbox.put(out)
        drows.append([idx, f"{t_cap:.6f}", idx - m["idx"], len(sd), out.valid,
                      f"{out.steer_deg:+.3f}", f"{out.speed_mps:.4f}", f"{out.speed_pp_mps:.4f}",
                      out.threat, out.perception_state, out.planner_state, out.safety_state,
                      f"{out.lateral_offset_m:+.3f}", f"{out.closest_distance_m:.3f}",
                      f"{out.closest_ttc_s:.3f}", f"{out.control_ms:.2f}", out.pursuit_reason])
        if tap is not None:                       # after the command is in the mailbox
            rec = tap.record(idx, t_cap, idx - m["idx"], len(sd), out)
            if dash is not None:
                dash.push(idx, da, ll, rec)
        return True

    def decision(ms=0.0, mode="sleep"):           # replaces the 7.3 ms stand-in
        if prof is None:
            decide_frame()
            return
        prof.begin()
        with prof.section("hook"):
            kept = decide_frame()
        prof.end(keep=kept)                       # skipped (superseded) frames are not profiled

    H.busy_wait_ms = decision
    t0 = time.perf_counter()
    try:
        LP.main(lp_argv)
    finally:
        tx.stop()
        link.close()
        with open(a.decision_log, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["frame_idx", "t_capture", "mask_age_frames", "n_dets", "path_valid",
                         "steer_deg_left", "speed_mps", "speed_pp_mps", "threat", "perception",
                         "planner", "safety", "overtake_offset_m", "closest_m", "closest_ttc_s", "control_ms",
                         "pursuit_reason"])
            wr.writerows(drows)
        cms = [float(r[15]) for r in drows]
        print(f"[adas] archc: {len(drows)} decisions in {time.perf_counter() - t0:.1f} s; decision cost "
              f"mean {np.mean(cms) if cms else float('nan'):.2f} ms p95 "
              f"{np.percentile(cms, 95) if cms else float('nan'):.2f} ms; TX sent {tx.n_sent}, "
              f"stop-for-stale {tx.n_stale}", flush=True)
        print(f"[adas] link: {link.summary()}", flush=True)
        if tap is not None:
            print(tap.close(), flush=True)
        if dash is not None:
            print(dash.close(), flush=True)
        if prof is not None:
            mode = "decision thread" if "--decision-thread" in lp_argv else "decision inline"
            print(prof.summary(f"archC_w2, {mode}"), flush=True)
            prof.write_csv(a.profile_decision)
            print(f"[profile] per-frame stage times: {a.profile_decision}", flush=True)


if __name__ == "__main__":
    main()
