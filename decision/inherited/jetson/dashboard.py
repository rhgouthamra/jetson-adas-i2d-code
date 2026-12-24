"""
dashboard.py -- live visual output of archC_w2 + the decision thread + the STM32 link, in its OWN process.

Why a separate process: archC_w2's lanes and the decision thread share one Python interpreter (GIL); drawing
and JPEG encoding there would slow them. The renderer runs in a spawned process (own interpreter, no CUDA),
pinned to core 5 -- the core archC_w2 leaves free (lanes: 0 main+decision, 1-2 YOLO, 3-4 TwinLiteNet+).

What crosses the process boundary per decided frame (put_nowait, dropped if the renderer lags -- the
pipeline never waits): frame index, the two masks bit-packed (2 x 30 KB) and the feature_tap record (~2 KB).
The renderer decodes road.mp4 ITSELF at that frame index, so no camera image is copied.

Output: an MJPEG stream any browser can show (the Jetson is used over SSH):
    http://<jetson-ip>:8080/            live page       http://<jetson-ip>:8080/frame.jpg   one snapshot
optionally an MP4 (--dashboard-video) and a local window if a monitor is attached (--dashboard-window).

Panels: camera view with drivable area (green), lane lines (orange), ego corridor (white), centre line (cyan),
YOLO boxes coloured by threat with confidence, range and ESTIMATED TTC; telemetry (FPS, capture->decision
latency, decision time, perception / centre-line status, lateral deviation, threat, planner, command, STM32 echo,
UART counters, expected PB12/PB14 level); the two masks; the last 10 s of commanded speed and brake pin level.
"""
from __future__ import annotations

import collections
import multiprocessing as mp
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MASK_W, MASK_H = 640, 384
PANEL_W, STRIP_H, HIST_S = 380, 210, 10.0
# BGR. Status colours (always with a text label): BRAKE critical, CAUTION warning, MONITOR good, IGNORE muted.
C_THREAT = {"BRAKE": (59, 59, 208), "CAUTION": (25, 178, 250), "MONITOR": (12, 163, 12), "IGNORE": (129, 135, 137)}
C_DA, C_LL, C_CL, C_COR = (0, 180, 0), (0, 140, 255), (255, 230, 40), (235, 235, 235)
C_INK, C_INK2, C_MUTED, C_BG, C_GRID = (240, 239, 236), (183, 194, 195), (129, 135, 137), (25, 26, 26), (50, 50, 48)


# ============================================================ parent side (inside the archC_w2 process)
class DashboardSender:
    def __init__(self, video: str, host: str = "0.0.0.0", port: int = 8080, out_video: str | None = None,
                 window: bool = False, core: int | None = 5, maxsize: int = 4):
        ctx = mp.get_context("spawn")                      # never fork a process that holds a CUDA context
        self.q = ctx.Queue(maxsize=maxsize)
        self.p = ctx.Process(target=run_renderer, name="dashboard",
                             args=(self.q, video, host, port, out_video, window, core), daemon=True)
        self.p.start()
        self.sent = self.dropped = 0

    def push(self, idx: int, da: np.ndarray, ll: np.ndarray, rec: dict) -> None:
        try:
            self.q.put_nowait((idx, np.packbits(da > 0, axis=-1), np.packbits(ll > 0, axis=-1), rec))
            self.sent += 1
        except queue.Full:
            self.dropped += 1                              # renderer busy: it shows a newer frame instead

    def close(self) -> str:
        try:
            self.q.put(None, timeout=2)
        except queue.Full:
            pass
        self.p.join(timeout=15)
        return f"[dashboard] frames sent {self.sent}, skipped while the renderer was busy {self.dropped}"


# ============================================================ renderer process
class _Latest:
    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg, self.seq = None, 0

    def set(self, jpeg: bytes):
        with self.cond:
            self.jpeg, self.seq = jpeg, self.seq + 1
            self.cond.notify_all()


def _http(latest: _Latest, host: str, port: int):
    page = (b"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            b"content='width=device-width,initial-scale=1'><title>archC_w2 dashboard</title></head>"
            b"<body style='margin:0;background:#1a1a19'><img src='/stream' style='width:100%;height:auto'></body></html>")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                seen = -1
                try:
                    while True:
                        with latest.cond:
                            latest.cond.wait_for(lambda: latest.seq != seen, timeout=2.0)
                            jpg, seen = latest.jpeg, latest.seq
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            elif self.path.startswith("/frame.jpg") and latest.jpeg is not None:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(latest.jpeg)))
                self.end_headers()
                self.wfile.write(latest.jpeg)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(page)

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _f(v, fmt, none="--"):
    return none if v is None else format(v, fmt)


def _pb12_high(cmd: dict) -> bool:
    """adas_app.c: stop (H-bridge pins at brake level LOW) if brake >= 100, AEB flag, or speed after brake <= 0."""
    v = min(cmd["speed_kmh"] / 3.6, 0.30) * (100 - cmd["brake"]) / 100.0
    return not (cmd["brake"] >= 100 or (cmd["flags"] & 0x08) or v <= 0)


def _draw(cv2, img, da, ll, rec, hist, fps, render_ms):
    H, W = img.shape[:2]
    sx, sy = W / MASK_W, H / MASK_H
    cam = img.copy()
    da_f = cv2.resize(da, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    ll_f = cv2.resize(ll, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    ov = cam.copy()
    ov[da_f] = C_DA
    cv2.addWeighted(ov, 0.30, cam, 0.70, 0, cam)
    cam[ll_f] = C_LL

    P = lambda pts: np.array([[int(x * sx), int(y * sy)] for x, y in pts], np.int32).reshape(-1, 1, 2)
    cl = rec.get("centerline") or {}
    for side in ("left", "right"):
        if len(cl.get(side) or []) >= 2:
            cv2.polylines(cam, [P(cl[side])], False, C_COR, 1, cv2.LINE_AA)
    if len(cl.get("pts") or []) >= 2:
        cv2.polylines(cam, [P(cl["pts"])], False, C_CL, 3, cv2.LINE_AA)
    # lateral deviation: vehicle axis (image centre) vs the centre line's lowest point
    if cl.get("pts"):
        bx, by = max(cl["pts"], key=lambda p: p[1])
        cx = W // 2
        cv2.line(cam, (cx, H - 1), (cx, H - 28), C_INK, 2)
        cv2.arrowedLine(cam, (cx, H - 14), (int(bx * sx), H - 14), C_CL, 2, cv2.LINE_AA, tipLength=0.25)

    for o in rec.get("obstacles") or []:
        x1, y1, x2, y2 = o["box"]
        p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
        col = C_THREAT.get(o["threat"], C_MUTED) if o["valid"] else C_MUTED
        cv2.rectangle(cam, p1, p2, col, 2 if o["valid"] else 1)
        lab = f'{o["cls"]} {_f(o["conf"], ".2f")}'
        if o["valid"] and o.get("in_corr"):
            lab += f' | {_f(o["dist_m"], ".2f")} m | TTC {_f(o["ttc_s"], ".1f")} s'
        elif o["valid"]:
            lab += " | off path"                   # TTC of objects beside the path is ignored by the decision
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx = max(0, min(p1[0], W - tw - 4))        # keep the label inside the frame
        cv2.rectangle(cam, (lx, p1[1] - th - 6), (lx + tw + 4, p1[1]), col, -1)
        cv2.putText(cam, lab, (lx + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (11, 11, 11), 1, cv2.LINE_AA)

    canvas = np.full((H + STRIP_H, W + PANEL_W, 3), C_BG, np.uint8)
    canvas[:H, :W] = cam

    # ---------------- telemetry panel
    d, c, st, lk, path = rec["decision"], rec["command"], rec.get("stm"), rec.get("link"), rec.get("path") or {}
    x0, y = W + 14, 26

    def line(txt, col=C_INK2, scale=0.5, dy=21, bold=1):
        nonlocal y
        cv2.putText(canvas, txt, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, bold, cv2.LINE_AA)
        y += dy

    line("archC_w2 -> decision -> STM32", C_INK, 0.55, 26, 1)
    line(f"frame {rec['idx']}   decisions {fps:4.1f}/s")
    line(f"capture->decision {_f(rec.get('c2d_ms'), '.1f')} ms   decision {_f(d['decision_ms'], '.1f')} ms")
    line(f"perception {d['perception']}   dets {rec['n_dets']}")
    rows = cl.get("rows") or [0, 0]
    line(f"centre line {'OK' if cl.get('valid') else 'LOST'} ({cl.get('source')}) rows {rows[0]}/{rows[1]}")
    line(f"lateral deviation {_f(path.get('lat_dev_m'), '+.2f')} m (est.)", C_CL)
    y += 4
    tc = C_THREAT.get(d["threat"], C_MUTED)
    cv2.rectangle(canvas, (x0, y - 16), (x0 + 12, y - 4), tc, -1)
    x0 += 18
    line(f"threat {d['threat']}  ({d['safety']})", C_INK, 0.55)
    x0 -= 18
    line(f"closest {_f(d['closest_m'], '.2f')} m   TTC {_f(d['closest_ttc_s'], '.1f')} s (est.)")
    line(f"planner {d['planner']}")
    y += 4
    line("command sent", C_INK, 0.52)
    line(f"steer {_f(c['steer_deg_right'], '+.1f')} deg (+R)  speed {_f(c['speed_kmh'], '.2f')} km/h")
    line(f"brake {c['brake']} %  flags 0x{c['flags']:02X}")
    line(c["hex"], C_MUTED, 0.42)
    high = _pb12_high(c)
    y += 6
    cv2.rectangle(canvas, (x0, y - 18), (x0 + PANEL_W - 28, y + 10), (12, 163, 12) if high else (59, 59, 208), -1)
    cv2.putText(canvas, f"PB12 / PB14 expected {'HIGH  drive' if high else 'LOW  brake'}", (x0 + 8, y + 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    y += 34
    line("STM32 echo (STATUS)", C_INK, 0.52)
    if st:
        line(f"{st['state']}  servo {st['servo_us']} us")
        line(f"duty L {st['duty_l']} %  R {st['duty_r']} %  rx age {st['rx_age_ms']} ms")
    else:
        line("no STATUS yet", C_MUTED)
    if lk:
        line(f"UART tx {lk['tx']}  ack {lk['ack']}  nack {lk['nack']}  fail {lk['tx_fail']}")
    line(f"render {render_ms:.1f} ms (core 5)", C_MUTED, 0.42)

    # ---------------- bottom strip: masks + last 10 s
    tw_, th_ = int(STRIP_H * MASK_W / MASK_H), STRIP_H
    for k, (m, col, name) in enumerate(((da, C_DA, "drivable area"), (ll, C_LL, "lane lines"))):
        thumb = np.zeros((th_, tw_, 3), np.uint8)
        thumb[cv2.resize(m, (tw_, th_), interpolation=cv2.INTER_NEAREST).astype(bool)] = col
        xo = k * (tw_ + 4)
        canvas[H:H + th_, xo:xo + tw_] = thumb
        cv2.putText(canvas, name, (xo + 6, H + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_INK, 1, cv2.LINE_AA)
    gx0, gx1 = 2 * (tw_ + 4) + 10, W + PANEL_W - 12
    gy0, gy1 = H + 24, H + STRIP_H - 22
    cv2.putText(canvas, "last 10 s: speed command (cyan), PB12/PB14 expected (green HIGH / red LOW)",
                (gx0, H + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_INK2, 1, cv2.LINE_AA)
    for frac in (0.0, 0.5, 1.0):
        yy = int(gy1 - frac * (gy1 - gy0 - 30))
        cv2.line(canvas, (gx0, yy), (gx1, yy), C_GRID, 1)
    if hist:
        tn = hist[-1][0]
        X = lambda t: int(gx1 - (tn - t) / HIST_S * (gx1 - gx0))
        Yv = lambda v: int(gy1 - min(v / 1.08, 1.0) * (gy1 - gy0 - 30))
        pts = np.array([[X(t), Yv(v)] for t, v, _ in hist if tn - t <= HIST_S], np.int32)
        if len(pts) > 1:
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, C_CL, 2, cv2.LINE_AA)
        for (t, _, h), (t2, _, _) in zip(hist, list(hist)[1:] + [(tn, 0, 0)]):
            if tn - t <= HIST_S:
                cv2.rectangle(canvas, (X(t), gy0 + 4), (max(X(t2), X(t) + 1), gy0 + 18),
                              (12, 163, 12) if h else (59, 59, 208), -1)
        cv2.putText(canvas, "1.08 km/h", (gx0, Yv(1.08) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_MUTED, 1)
        cv2.putText(canvas, "now", (gx1 - 28, gy1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_MUTED, 1)
        cv2.putText(canvas, "-10 s", (gx0, gy1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_MUTED, 1)
    return canvas


def run_renderer(q, video, host, port, out_video, window, core):
    import cv2
    cv2.setNumThreads(1)
    if core is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {int(core)})
        except OSError as e:
            print(f"[dashboard] could not pin to core {core}: {e}", flush=True)
    latest = _Latest()
    srv = None
    if port:
        try:
            srv = _http(latest, host, port)
            print(f"[dashboard] live at http://<jetson-ip>:{port}/  (snapshot: /frame.jpg)", flush=True)
        except OSError as e:
            print(f"[dashboard] web server not started on port {port}: {e}", flush=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"[dashboard] cannot open {video}; dashboard disabled", flush=True)
    pos, img = 0, None
    writer, hist, arrivals = None, collections.deque(maxlen=2000), collections.deque(maxlen=120)
    n, t_render, stop = 0, [], False
    last_written, n_written, first_idx = None, 0, None
    while not stop:
        item = q.get()
        if item is None:
            break
        items = [item]
        while True:                                        # drain: render only the newest, log all of them
            try:
                nxt = q.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                stop = True
                break
            items.append(nxt)
        now = time.perf_counter()
        for it in items:
            c = it[3]["command"]
            hist.append((now, c["speed_kmh"], _pb12_high(c)))
            arrivals.append(now)
        idx, da_p, ll_p, rec = items[-1]
        if first_idx is None:
            first_idx = idx
        if not cap.isOpened():
            continue
        t0 = time.perf_counter()
        if idx < pos - 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            pos = idx
        while pos < idx:
            cap.grab()
            pos += 1
        ok, frame = cap.read()
        if ok:
            img, pos = frame, pos + 1
        if img is None:
            continue
        da = np.unpackbits(da_p, axis=-1)[:, :MASK_W]
        ll = np.unpackbits(ll_p, axis=-1)[:, :MASK_W]
        while arrivals and now - arrivals[0] > 1.0:
            arrivals.popleft()
        canvas = _draw(cv2, img, da, ll, rec, hist, float(len(arrivals)),
                       float(np.mean(t_render[-30:])) if t_render else 0.0)
        ok, jpg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            latest.set(jpg.tobytes())
        if out_video:
            if writer is None:
                writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                                         (canvas.shape[1], canvas.shape[0]))
            # Time-lock the file to road.mp4: one written frame per CAMERA frame. When the renderer had to skip
            # (it shows the newest decision), repeat this image for the skipped frame times, so the MP4 plays at
            # real speed and frame N of road.mp4 is at N/30 s -- alignable with the DSO and the logs.
            copies = 1 if last_written is None else max(1, min(idx - last_written, 90))
            for _ in range(copies):
                writer.write(canvas)
            n_written += copies
            last_written = idx
        if window:
            try:
                cv2.imshow("archC_w2 dashboard", canvas)
                cv2.waitKey(1)
            except cv2.error:
                print("[dashboard] no display for a window; continuing with the web stream", flush=True)
                window = False
        t_render.append((time.perf_counter() - t0) * 1e3)
        n += 1
    if writer is not None:
        writer.release()
    if t_render:
        print(f"[dashboard] rendered {n} frames, render {np.mean(t_render):.1f} ms mean / "
              f"{np.percentile(t_render, 95):.1f} ms p95"
              + (f"; video {out_video}: {n_written} frames for road.mp4 frames {first_idx}..{last_written} "
                 f"(time-locked, {n_written / 30:.1f} s)" if out_video else ""), flush=True)
    if srv is not None:
        time.sleep(2.0)                                    # let open browsers fetch the last frame
        srv.shutdown()
