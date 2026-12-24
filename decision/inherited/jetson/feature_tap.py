"""
feature_tap.py -- export what the decision layer computed for each frame (for the dashboard and for tracing
a decision down to the STM32), WITHOUT changing the decision code.

DecisionLayer.step() is verified bit-identical to the validated simulator, so it is not edited. Like
decision_profiler.py, the tap wraps three calls on the INSTANCE (same arguments, same return value) and keeps
a reference to their results:

    CenterlineExtractor.extract          -> centre line, lane corridor (640x384 mask-image pixels)
    HomographyPathProvider.from_centerline -> lane-centre path in the vehicle frame (metres), BEFORE the
                                            overtake shift -> lateral deviation of the vehicle from the centre
    ObstacleAssessor.assess              -> every detection with box, range, estimated TTC, corridor, threat

After step() the hook calls record(); one JSON line per decided frame goes to a background writer thread, so
the command is already in the mailbox before any of this runs.

Units and meaning (all ESTIMATES from one camera; the car has no range sensor):
    centerline.pts, boxes     640x384 pixels (the TwinLiteNet+ mask frame; x right, y down)
    path.lat_dev_m            vehicle offset from the lane centre at the nearest path point, + = vehicle is
                              RIGHT of the centre (path Y is + left). From the homography of CarConfig.
    obstacles[].dist_m / ttc_s  range from the ground-contact homography; TTC from the Kalman filter on the
                              box-height scale change (TTCEstimator). Metric values are only physically right
                              when the camera matches CarConfig (the RC car's IMX219); on road.mp4 (a car
                              dash-cam) pixel geometry and TTC trends are meaningful, metres are not.
    command                   exactly what command_mapper.to_command() makes of this decision (the bytes the
                              50 Hz sender transmits while this decision is the newest)
    stm                       the latest STATUS frame the STM32 sent back (what it is actually outputting)
"""
from __future__ import annotations

import json
import math
import queue
import threading
import time
from typing import Optional

from adas_uart_protocol import format_packet_hex, pack_adas_command
from command_mapper import to_command


def _num(v, nd=3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def _pts(seq, nd=1):
    return [[round(float(x), nd), round(float(y), nd)] for x, y in (seq or [])]


class FeatureTap:
    def __init__(self, path: Optional[str], link=None):
        """path None: build records (for the dashboard) without writing a file."""
        self.path, self.link = path, link
        self.cl = self.path_obj = self.asm = None
        self.n_written = self.n_dropped = 0
        self.q: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=512)
        self.fh = open(path, "w") if path else None
        self.th = None
        if self.fh:
            self.th = threading.Thread(target=self._writer, name="feature-tap", daemon=True)
            self.th.start()

    # ---- instrumentation (instance attributes only; the classes are untouched) ----
    def instrument(self, layer) -> "FeatureTap":
        self._wrap(layer.extractor, "extract", "cl")
        self._wrap(layer.provider, "from_centerline", "path_obj")
        self._wrap(layer.assessor, "assess", "asm")
        return self

    def _wrap(self, obj, meth: str, slot: str) -> None:
        fn = getattr(obj, meth)
        tap = self

        def captured(*args, **kw):
            res = fn(*args, **kw)
            setattr(tap, slot, res)
            return res

        setattr(obj, meth, captured)

    # ---- one record per decided frame ----
    def record(self, idx, t_cap: float, mask_age, n_dets: int, out) -> dict:
        c2d_ms = (time.perf_counter() - t_cap) * 1e3      # camera capture -> decision done (same clock)
        cl, p, asm = self.cl, self.path_obj, self.asm
        rec = {"idx": idx, "t_cap": _num(t_cap, 6), "c2d_ms": _num(c2d_ms, 2), "mask_age": mask_age,
               "n_dets": n_dets}
        if cl is not None:
            cor = cl.corridor
            rec["centerline"] = {"valid": bool(cl.is_valid), "source": cor.source if cor else None,
                                 "rows": [int(cl.valid_rows), int(cl.total_rows)], "stale": int(cl.stale_frames),
                                 "pts": _pts(cl.centerline_points),
                                 "left": _pts(cor.left_boundary) if cor else [],
                                 "right": _pts(cor.right_boundary) if cor else []}
        if p is not None and len(p):
            k = int(min(range(len(p.X)), key=lambda i: abs(p.X[i])))
            rec["path"] = {"n": len(p), "x0_m": _num(p.X[k]), "y0_m": _num(p.Y[k]), "lat_dev_m": _num(-p.Y[k]),
                           "far_m": _num(p.X[-1])}
        else:
            rec["path"] = {"n": 0}
        if asm is not None:
            rec["obstacles"] = [{"box": [int(v) for v in o.box], "conf": _num(o.confidence, 2), "cls": o.class_name,
                                 "valid": bool(o.valid), "reject": o.reject_reason, "dist_m": _num(o.distance_m),
                                 "lat_m": _num(o.lateral_offset_m), "in_corr": bool(o.in_corridor),
                                 "ttc_s": _num(o.ttc_s, 2), "confirmed": bool(o.confirmed),
                                 "threat": o.threat.name} for o in asm.obstacles]
            rec["assess_reason"] = asm.reason
        rec["decision"] = {"valid": bool(out.valid), "threat": out.threat, "perception": out.perception_state,
                           "planner": out.planner_state, "planner_reason": out.planner_reason,
                           "safety": out.safety_state, "steer_deg_left": _num(out.steer_deg),
                           "speed_mps": _num(out.speed_mps, 4), "speed_pp_mps": _num(out.speed_pp_mps, 4),
                           "sigma_perc": _num(out.speed_scale_perception), "sigma_threat": _num(out.speed_scale_threat),
                           "overtake_offset_m": _num(out.lateral_offset_m), "closest_m": _num(out.closest_distance_m),
                           "closest_ttc_s": _num(out.closest_ttc_s, 2), "pursuit": out.pursuit_reason,
                           "decision_ms": _num(out.control_ms, 2)}
        cmd = to_command(out)
        rec["command"] = {"steer_deg_right": _num(cmd.steering_angle_deg, 1), "brake": int(cmd.brake_percent),
                          "speed_kmh": _num(cmd.speed_kmh, 2), "flags": int(cmd.flags),
                          "hex": format_packet_hex(pack_adas_command(cmd))}
        st = getattr(self.link, "last_status", None)
        stats = getattr(self.link, "stats", {}) or {}
        rec["stm"] = ({"state": st.state, "servo_us": st.servo_us, "duty_l": st.duty_l, "duty_r": st.duty_r,
                       "bits": st.bits, "steer_rx_deg": st.steer_rx_deg, "rx_age_ms": st.rx_age_ms}
                      if st is not None else None)
        rec["link"] = {k: stats.get(k) for k in ("tx", "ack", "nack", "tx_fail")} if stats else None
        self.cl = self.path_obj = self.asm = None
        if self.fh:
            try:
                self.q.put_nowait(json.dumps(rec, separators=(",", ":")))
            except queue.Full:
                self.n_dropped += 1
        return rec

    def _writer(self) -> None:
        while True:
            line = self.q.get()
            if line is None:
                break
            self.fh.write(line + "\n")
            self.n_written += 1

    def close(self) -> str:
        if not self.fh:
            return "[features] no feature file (dashboard only)"
        self.q.put(None)
        self.th.join(timeout=5)
        self.fh.close()
        return f"[features] {self.n_written} frames -> {self.path} (dropped {self.n_dropped})"
