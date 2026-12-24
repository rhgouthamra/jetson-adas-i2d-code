"""
dashboard_v2.py -- path_v2 dashboard: shows the values the decision thread used, with status, units and age
(25 Nov 2026; docs/AUDIT_TTC_VELOCITY.md, errors E1-E8).

NEW CODE (path_v2). Reuses inherited/jetson/dashboard.py (unmodified): same process model, HTTP stream, time-locked
MP4 and renderer loop. Only the drawing function is replaced, inside the spawned renderer process
(run_renderer_v2 sets dashboard._draw before calling dashboard.run_renderer). Everything drawn comes from the
FeatureTapV2 record of the decided frame -- nothing is recomputed here except the display age.

Changes against the inherited panel:
  - per box: track id, range (road metres, estimated, from the decision's scale-world range x lane 3.35/0.46),
    TTC with status (LIVE value / RETAINED value + age / "not closing" / "--"), closing speed only when the two
    independent estimates agree; boxes are the filtered boxes the decision consumed; the decision object is outlined.
  - panel: frame + capture time; capture->decision (decision thread; "perception replayed" on laptop runs) and
    display age (capture -> this render); the decision object and its rule; TTC status of that object;
    closing speed type and units; commanded ego speed labelled as such; BRAKING ACTIVE / INACTIVE from the command
    actually built; camera geometry and the scale-world note.
  - a bare 10.0 s is never printed.
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np

import dashboard as D  # inherited, unmodified
from dashboard import (C_BG, C_CL, C_COR, C_DA, C_GRID, C_INK, C_INK2, C_LL, C_MUTED, C_THREAT, HIST_S, MASK_H,
                       MASK_W, STRIP_H, _f, _pb12_high)

PANEL_W = 470
C_SEL = (255, 255, 255)


class DashboardSenderV2(D.DashboardSender):
    def __init__(self, video, host="0.0.0.0", port=8080, out_video=None, window=False, core=5, maxsize=4):
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=maxsize)
        self.p = ctx.Process(target=run_renderer_v2, name="dashboard",
                             args=(self.q, video, host, port, out_video, window, core), daemon=True)
        self.p.start()
        self.sent = self.dropped = 0


def run_renderer_v2(*args):
    D._draw = _draw
    D.PANEL_W = PANEL_W
    return D.run_renderer(*args)


def _ttc_txt(o, short=False):
    s = o.get("ttc_status")
    v = o.get("ttc_shown")
    if s == "LIVE":
        return ("TTC >10s" if o.get("ttc_capped") else f"TTC {v:.1f}s") + ("" if short else " LIVE")
    if s == "RETAINED" and v is not None:
        return f"TTC {v:.1f}s RET {_f(o.get('ttc_age_s'), '.1f')}s"
    if s == "NOT_CLOSING":
        return "not closing"
    return "TTC --"


def _v_txt(o):
    if o.get("v_status") == "MEASURED" and o.get("v_road_kmh") is not None:
        return f"{o['v_road_kmh']:+.0f} km/h"
    return ""


def _draw(cv2, img, da, ll, rec, hist, fps, render_ms):
    H, W = img.shape[:2]
    sx, sy = W / MASK_W, H / MASK_H
    k_road = (rec.get("lane_real_m") or 3.35) / ((rec.get("geometry") or {}).get("lane_m") or 0.46)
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
    if cl.get("pts"):
        bx, by = max(cl["pts"], key=lambda p: p[1])
        cx = W // 2
        cv2.line(cam, (cx, H - 1), (cx, H - 28), C_INK, 2)
        cv2.arrowedLine(cam, (cx, H - 14), (int(bx * sx), H - 14), C_CL, 2, cv2.LINE_AA, tipLength=0.25)

    dobj = rec.get("decision_object") or {}
    sel = tuple(dobj.get("box") or ()) or None
    sel_o = None
    for o in rec.get("obstacles") or []:
        x1, y1, x2, y2 = o["box"]
        p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
        col = C_THREAT.get(o["threat"], C_MUTED) if o["valid"] else C_MUTED
        is_sel = sel is not None and tuple(o["box"]) == sel
        if is_sel:
            sel_o = o
            cv2.rectangle(cam, (p1[0] - 3, p1[1] - 3), (p2[0] + 3, p2[1] + 3), C_SEL, 2)
        cv2.rectangle(cam, p1, p2, col, 2 if o["valid"] else 1)
        lab = f'{o["cls"]}' + (f' #{o["tid"]}' if o.get("tid") is not None else "") + f' {_f(o["conf"], ".2f")}'
        if o["valid"] and (o.get("in_corr") or is_sel):
            x = o.get("x_m")
            lab += f' | ~{x * k_road:.0f} m' if x is not None else ""
            lab += f' | {_ttc_txt(o, short=True)}'
            v = _v_txt(o)
            lab += f' | {v}' if v else ""
        elif o["valid"]:
            lab += " | off path"
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx = max(0, min(p1[0], W - tw - 4))
        cv2.rectangle(cam, (lx, p1[1] - th - 6), (lx + tw + 4, p1[1]), col, -1)
        cv2.putText(cam, lab, (lx + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (11, 11, 11), 1, cv2.LINE_AA)

    canvas = np.full((H + STRIP_H, W + PANEL_W, 3), C_BG, np.uint8)
    canvas[:H, :W] = cam
    d, c, st, lk, path = rec["decision"], rec["command"], rec.get("stm"), rec.get("link"), rec.get("path") or {}
    x0, y = W + 14, 24

    def line(txt, col=C_INK2, scale=0.47, dy=19, bold=1):
        nonlocal y
        cv2.putText(canvas, txt[:62], (x0, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, bold, cv2.LINE_AA)
        y += dy

    age_ms = (time.perf_counter() - rec["t_cap"]) * 1e3 if rec.get("t_cap") is not None else None
    line("archC_w2 -> decision -> STM32", C_INK, 0.55, 24, 1)
    line(f"frame {rec['idx']} (video {rec['idx'] / 30.0:.2f} s)   decisions {fps:4.1f}/s")
    line(f"capture->decision {_f(rec.get('c2d_ms'), '.1f')} ms" +
         ("  (perception replayed)" if rec.get("replayed") else "") + f"   step {_f(d['decision_ms'], '.1f')} ms")
    line(f"display age {_f(age_ms, '.0f')} ms (capture->this render)", C_MUTED, 0.42, 18)
    line(f"perception {d['perception']}   dets {rec['n_dets']} (filtered boxes)")
    rows = cl.get("rows") or [0, 0]
    line(f"centre line {'OK' if cl.get('valid') else 'LOST'} rows {rows[0]}/{rows[1]}   "
         f"lat. dev {_f(path.get('lat_dev_m'), '+.2f')} m (scale)", C_CL)
    y += 3
    tc = C_THREAT.get(d["threat"], C_MUTED)
    cv2.rectangle(canvas, (x0, y - 15), (x0 + 12, y - 3), tc, -1)
    x0 += 18
    line(f"threat {d['threat']}  ({d['safety']})", C_INK, 0.53)
    x0 -= 18
    if dobj:
        who = f"{dobj.get('cls') or ''}" + (f" #{sel_o['tid']}" if sel_o and sel_o.get("tid") is not None else "")
        line(f"decided by: {who} {dobj.get('rule', '')}", C_INK2, 0.42, 18)
    else:
        line("decided by: -- (clear)", C_MUTED, 0.42, 18)
    o = sel_o
    if o is not None:
        x = o.get("x_m")
        line(f"  range ~{_f(None if x is None else x * k_road, '.1f')} m road  ({_f(x, '.2f')} m scale)")
        line(f"  {_ttc_txt(o)}" + (f"  [{o.get('ttc_reason')}]" if o.get("ttc_status") not in ("LIVE",) and
                                   o.get("ttc_reason") else ""), C_INK2, 0.42, 18)
        vs = o.get("v_status")
        if vs == "MEASURED":
            line(f"  closing speed {o['v_road_kmh']:+.0f} km/h (relative, est.)")
        elif vs == "RANGE_RATE":
            line(f"  range rate {_f(o.get('v_road_kmh'), '+.0f')} km/h (relative, est.)")
        else:
            line(f"  closing speed n/a ({(vs or 'N/A').lower()})", C_MUTED, 0.42, 18)
    line(f"planner {d['planner']}")
    y += 3
    line("command sent", C_INK, 0.5)
    line(f"steer {_f(c['steer_deg_right'], '+.1f')} deg (+R)   speed cmd {_f(c['speed_kmh'], '.2f')} km/h (RC)")
    line(f"brake {c['brake']} %  flags 0x{c['flags']:02X}   {c['hex']}", C_MUTED, 0.40, 18)
    active = rec.get("braking") == "ACTIVE"
    y += 4
    cv2.rectangle(canvas, (x0, y - 17), (x0 + PANEL_W - 28, y + 9), (59, 59, 208) if active else (12, 163, 12), -1)
    cv2.putText(canvas, f"BRAKING {'ACTIVE' if active else 'INACTIVE'}   PB12/PB14 expected "
                f"{'LOW' if not _pb12_high(c) else 'HIGH'}", (x0 + 8, y + 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    y += 30
    line("STM32 echo (STATUS)", C_INK, 0.5)
    if st:
        line(f"{st['state']}  servo {st['servo_us']} us  duty L {st['duty_l']} % R {st['duty_r']} %")
    else:
        line("no STATUS (no STM32 on this run)" if rec.get("replayed") else "no STATUS yet", C_MUTED)
    if lk:
        line(f"UART tx {lk['tx']}  ack {lk['ack']}  nack {lk['nack']}  fail {lk['tx_fail']}")
    g = rec.get("geometry") or {}
    line(f"camera pitch {_f(g.get('pitch_deg'), '.2f')} deg  mount {_f(g.get('mount_m'), '.3f')} m (scale)",
         C_MUTED, 0.40, 16)
    line(f"ranges: scale world, road ~ x{k_road:.2f} (lane {rec.get('lane_real_m', 3.35)} m)   "
         f"render {render_ms:.0f} ms", C_MUTED, 0.40, 16)

    tw_, th_ = int(STRIP_H * MASK_W / MASK_H), STRIP_H
    for k, (m, col, name) in enumerate(((da, C_DA, "drivable area"), (ll, C_LL, "lane lines"))):
        thumb = np.zeros((th_, tw_, 3), np.uint8)
        thumb[cv2.resize(m, (tw_, th_), interpolation=cv2.INTER_NEAREST).astype(bool)] = col
        xo = k * (tw_ + 4)
        canvas[H:H + th_, xo:xo + tw_] = thumb
        cv2.putText(canvas, name, (xo + 6, H + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_INK, 1, cv2.LINE_AA)
    gx0, gx1 = 2 * (tw_ + 4) + 10, W + PANEL_W - 12
    gy0, gy1 = H + 24, H + STRIP_H - 22
    cv2.putText(canvas, "last 10 s: speed command (cyan, RC km/h), braking (red ACTIVE / green INACTIVE)",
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
