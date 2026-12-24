"""
dashboard_v5.py -- path_v2 dashboard v5: design B (user's choice, 25 Nov 2026; samples in runs/dash_samples).

NEW CODE (path_v2). Same process model as dashboard_v2 / the inherited dashboard.py (unmodified): the spawned
renderer, HTTP stream, time-locked MP4 and renderer loop are the inherited ones; only the drawing function is
replaced inside the renderer process. Everything shown comes from the FeatureTapV2 record of the decided frame
(the decision thread's values); only the display age is computed here (capture -> this render).

Layout (changes against v2, display only):
  - panel 560 px wide, full height on the right;
  - header "chips" (user's choice, 25 Nov): archC_w2 -> DECISION -> STM32 as rounded chips with status dots;
  - three rounded status tiles -- THREAT (+ safety rule), SPEED CMD (km/h, RC), BRAKING ACTIVE / INACTIVE (+ PB12);
  - steering gauge -30..+30 deg (the pure-pursuit limit) with the commanded value;
  - a key-value table in sections (frame & timing, perception, decision, decision object, command, STM32 echo):
    labels left-justified and always cut before their value, values right-justified in one column, units / notes
    left-justified in the next; UART counters on two rows (sent / acked, nack / failed); the UART frame hex in the
    note column; row height stretches with the video height (17-24 px);
  - under the video: the two masks at half size, stacked, and the 10 s speed / braking history across the rest.
Box labels on the video are as in v2 (id, range, TTC status).
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np

import dashboard as D  # inherited, unmodified
import dashboard_v2 as V2

PANEL_W = 560
STEER_LIM = 30.0                                   # deg, PurePursuitConfig.max_steer
BG, INK, INK2, MUTED, GRID = D.C_BG, D.C_INK, D.C_INK2, D.C_MUTED, D.C_GRID
RED, GREEN, AMBER, CYAN, TILE = (59, 59, 208), (12, 163, 12), (25, 178, 250), D.C_CL, (70, 70, 66)
WHITE = (255, 255, 255)


class DashboardSenderV5(D.DashboardSender):
    def __init__(self, video, host="0.0.0.0", port=8080, out_video=None, window=False, core=5, maxsize=4):
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=maxsize)
        self.p = ctx.Process(target=run_renderer_v5, name="dashboard",
                             args=(self.q, video, host, port, out_video, window, core), daemon=True)
        self.p.start()
        self.sent = self.dropped = 0


def run_renderer_v5(*args):
    D._draw = _draw
    D.PANEL_W = PANEL_W
    return D.run_renderer(*args)


# ------------------------------------------------------------------------------------------------ text helpers
def _tsize(cv2, s, scale, th, font):
    (w, h), _ = cv2.getTextSize(s, font, scale, th)
    return w, h


def _put(cv2, img, s, x, y_mid, scale=0.45, col=INK, th=1, align="l", font=None, maxw=None):
    """Text vertically centred on y_mid, aligned l / r / c at x, shortened with '..' to fit maxw."""
    font = cv2.FONT_HERSHEY_SIMPLEX if font is None else font
    if maxw and _tsize(cv2, s, scale, th, font)[0] > maxw:
        while s and _tsize(cv2, s + "..", scale, th, font)[0] > maxw:
            s = s[:-1]
        s += ".."
    w, h = _tsize(cv2, s, scale, th, font)
    x = x - w if align == "r" else x - w // 2 if align == "c" else x
    cv2.putText(img, s, (int(x), int(y_mid + h / 2)), font, scale, col, th, cv2.LINE_AA)
    return w


def _rrect(cv2, img, p1, p2, col, r=8):
    """Filled rounded rectangle."""
    (x1, y1), (x2, y2) = p1, p2
    r = int(max(1, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), col, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), col, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)


def _link_state(rec):
    """STM32 link indicator from the logged echo / UART counters (nothing inferred)."""
    st, lk = rec.get("stm"), rec.get("link")
    if not lk:
        return "DRY RUN", MUTED
    if st and lk.get("ack", 0) > 0 and not lk.get("nack") and not lk.get("tx_fail"):
        return "LINK OK", GREEN
    return "LINK CHECK", AMBER


# ------------------------------------------------------------------------------------------------- header
def _header(cv2, cv, x0, w, y, rec, fps):
    """Top of the panel (design "chips", user's choice 25 Nov): the pipeline as three rounded chips joined by
    arrows, each with a status dot -- perception state, threat colour, STM32 link (from the logged echo / UART
    counters). Returns the y below it."""
    FB = cv2.FONT_HERSHEY_DUPLEX
    d = rec["decision"]
    link, lcol = _link_state(rec)
    aw, ch = 30, 42
    cw = (w - 2 * aw) // 3
    chips = [("archC_w2", GREEN if d["perception"] == "NORMAL" else AMBER, "perception " + d["perception"].lower()),
             ("DECISION", D.C_THREAT.get(d["threat"], MUTED), f"{fps:.0f} per s"),
             ("STM32", lcol, link.lower())]
    for i, (name, dot, sub) in enumerate(chips):
        cx = x0 + i * (cw + aw)
        _rrect(cv2, cv, (cx, y), (cx + cw, y + ch), (46, 48, 48), 9)
        cv2.circle(cv, (cx + 14, y + 13), 5, dot, -1, cv2.LINE_AA)
        _put(cv2, cv, name, cx + 26, y + 13, 0.50, INK, 1, font=FB, maxw=cw - 32)
        _put(cv2, cv, sub, cx + 26, y + 31, 0.36, MUTED, maxw=cw - 32)
        if i < 2:
            ax = cx + cw + 5
            cv2.arrowedLine(cv, (ax, y + ch // 2), (ax + aw - 10, y + ch // 2), INK2, 2, cv2.LINE_AA, tipLength=0.45)
    return y + ch + 12


# ----------------------------------------------------------------------------------------------- table content
def _obj_ttc(o):
    s, v = o.get("ttc_status"), o.get("ttc_shown")
    if s == "LIVE":
        return (">10" if o.get("ttc_capped") else f"{v:.1f}"), "s  LIVE", GREEN
    if s == "RETAINED" and v is not None:
        return f"{v:.1f}", f"s  RETAINED, {D._f(o.get('ttc_age_s'), '.1f')} s old", AMBER
    if s == "NOT_CLOSING":
        return "--", "not closing" + (f" [{o['ttc_reason']}]" if o.get("ttc_reason") else ""), MUTED
    return "--", "no estimate" + (f" [{o['ttc_reason']}]" if o.get("ttc_reason") else ""), MUTED


def _obj_v(o):
    vs, v = o.get("v_status"), o.get("v_road_kmh")
    if v is None or vs not in ("MEASURED", "RANGE_RATE"):
        return "--", f"n/a ({(vs or 'N/A').lower()})", MUTED
    vt = "0" if abs(v) < 0.5 else f"{v:+.0f}"
    return vt, "km/h " + ("measured" if vs == "MEASURED" else "range rate") + " (relative, est.)", \
        INK if vs == "MEASURED" else INK2


def _sections(rec, fps):
    d, c, cl, path = rec["decision"], rec["command"], rec.get("centerline") or {}, rec.get("path") or {}
    st, lk = rec.get("stm"), rec.get("link")
    k_road = (rec.get("lane_real_m") or 3.35) / ((rec.get("geometry") or {}).get("lane_m") or 0.46)
    dobj = rec.get("decision_object") or {}
    sel = tuple(dobj.get("box") or ()) or None
    sel_o = next((o for o in rec.get("obstacles") or [] if sel and tuple(o["box"]) == sel), None)
    rows = cl.get("rows") or [0, 0]
    age_ms = (time.perf_counter() - rec["t_cap"]) * 1e3 if rec.get("t_cap") is not None else None
    who = "--"
    if dobj:
        who = f"{dobj.get('cls') or ''}" + (f" #{sel_o['tid']}" if sel_o and sel_o.get("tid") is not None else "")
    sec = [
        ("FRAME & TIMING", [
            ("Frame", f"{rec['idx']}", f"video {rec['idx'] / 30.0:.2f} s", INK),
            ("Decision rate", f"{fps:.1f}", "per s", INK),
            ("Capture -> decision", D._f(rec.get("c2d_ms"), ".1f"),
             "ms" + (", perception replayed" if rec.get("replayed") else ""), INK),
            ("Decision step", D._f(d.get("decision_ms"), ".1f"), "ms", INK),
            ("Display age", D._f(age_ms, ".0f"), "ms (capture -> this render)", INK),
        ]),
        ("PERCEPTION", [
            ("Perception", d["perception"], "", GREEN if d["perception"] == "NORMAL" else AMBER),
            ("Detections", f"{rec['n_dets']}", "filtered boxes", INK),
            ("Centre line", "OK" if cl.get("valid") else "LOST", f"rows {rows[0]}/{rows[1]}",
             CYAN if cl.get("valid") else AMBER),
            ("Lateral deviation", D._f(path.get("lat_dev_m"), "+.2f"), "m (scale)", INK),
        ]),
        ("DECISION", [
            ("Decided by", who, dobj.get("rule", "") if dobj else "clear", INK if dobj else MUTED),
            ("Planner", d["planner"], d.get("planner_reason", ""), INK),
        ]),
    ]
    if sel_o is not None:
        x = sel_o.get("x_m")
        tv, tu, tcol = _obj_ttc(sel_o)
        vv, vu, vcol = _obj_v(sel_o)
        sec.append(("DECISION OBJECT", [
            ("Range", D._f(None if x is None else x * k_road, ".1f"), f"m road, est.  ({D._f(x, '.2f')} m scale)", INK),
            ("TTC", tv, tu, tcol),
            ("Closing speed", vv, vu, vcol),
        ]))
    else:
        sec.append(("DECISION OBJECT", [("Object", "--", "none decided this frame", MUTED)]))
    sec.append(("COMMAND SENT", [
        ("Brake", f"{c['brake']}", f"%   flags 0x{c['flags']:02X}", RED if c["brake"] else INK),
        ("UART frame", "", c["hex"], MUTED),
    ]))
    if st:
        stm = [("State", st["state"], "", INK), ("Servo", f"{st['servo_us']}", "us", INK),
               ("Duty L / R", f"{st['duty_l']} / {st['duty_r']}", "%", INK)]
    else:
        why = "no STM32 on this run" if rec.get("replayed") else "no STATUS yet"
        stm = [("State", "--", why, MUTED), ("Servo", "--", "us", MUTED), ("Duty L / R", "--", "%", MUTED)]
    stm.append(("UART sent / acked", f"{lk['tx']} / {lk['ack']}" if lk else "--", "frames" if lk else "dry run",
                INK if lk else MUTED))
    stm.append(("UART nack / failed", f"{lk['nack']} / {lk['tx_fail']}" if lk else "--", "frames" if lk else "",
                (AMBER if (lk['nack'] or lk['tx_fail']) else INK) if lk else MUTED))
    sec.append(("STM32 ECHO", stm))
    return sec, k_road


# ------------------------------------------------------------------------------------------------------- draw
def _camera(cv2, img, da, ll, rec):
    """Camera view: masks, corridor, centre line, boxes with labels -- the same drawing as dashboard_v2."""
    H, W = img.shape[:2]
    sx, sy = W / D.MASK_W, H / D.MASK_H
    k_road = (rec.get("lane_real_m") or 3.35) / ((rec.get("geometry") or {}).get("lane_m") or 0.46)
    cam = img.copy()
    da_f = cv2.resize(da, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    ll_f = cv2.resize(ll, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    ov = cam.copy()
    ov[da_f] = D.C_DA
    cv2.addWeighted(ov, 0.30, cam, 0.70, 0, cam)
    cam[ll_f] = D.C_LL
    P = lambda pts: np.array([[int(x * sx), int(y * sy)] for x, y in pts], np.int32).reshape(-1, 1, 2)
    cl = rec.get("centerline") or {}
    for side in ("left", "right"):
        if len(cl.get(side) or []) >= 2:
            cv2.polylines(cam, [P(cl[side])], False, D.C_COR, 1, cv2.LINE_AA)
    if len(cl.get("pts") or []) >= 2:
        cv2.polylines(cam, [P(cl["pts"])], False, CYAN, 3, cv2.LINE_AA)
    if cl.get("pts"):
        bx, by = max(cl["pts"], key=lambda p: p[1])
        cx = W // 2
        cv2.line(cam, (cx, H - 1), (cx, H - 28), INK, 2)
        cv2.arrowedLine(cam, (cx, H - 14), (int(bx * sx), H - 14), CYAN, 2, cv2.LINE_AA, tipLength=0.25)
    sel = tuple((rec.get("decision_object") or {}).get("box") or ()) or None
    for o in rec.get("obstacles") or []:
        x1, y1, x2, y2 = o["box"]
        p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
        col = D.C_THREAT.get(o["threat"], MUTED) if o["valid"] else MUTED
        is_sel = sel is not None and tuple(o["box"]) == sel
        if is_sel:
            cv2.rectangle(cam, (p1[0] - 3, p1[1] - 3), (p2[0] + 3, p2[1] + 3), WHITE, 2)
        cv2.rectangle(cam, p1, p2, col, 2 if o["valid"] else 1)
        lab = f'{o["cls"]}' + (f' #{o["tid"]}' if o.get("tid") is not None else "") + f' {D._f(o["conf"], ".2f")}'
        if o["valid"] and (o.get("in_corr") or is_sel):
            x = o.get("x_m")
            lab += f' | ~{x * k_road:.0f} m' if x is not None else ""
            lab += f' | {V2._ttc_txt(o, short=True)}'
            v = V2._v_txt(o)
            lab += f' | {v}' if v else ""
        elif o["valid"]:
            lab += " | off path"
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx = max(0, min(p1[0], W - tw - 4))
        cv2.rectangle(cam, (lx, p1[1] - th - 6), (lx + tw + 4, p1[1]), col, -1)
        cv2.putText(cam, lab, (lx + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (11, 11, 11), 1, cv2.LINE_AA)
    return cam


def _draw(cv2, img, da, ll, rec, hist, fps, render_ms):
    H, W = img.shape[:2]
    FB = cv2.FONT_HERSHEY_DUPLEX
    HT = H + D.STRIP_H
    cv = np.full((HT, W + PANEL_W, 3), BG, np.uint8)
    cv[:H, :W] = _camera(cv2, img, da, ll, rec)
    cv2.line(cv, (W, 0), (W, HT), GRID, 1)

    # ---- strip under the video: masks stacked at half size, 10 s history to the right
    th_ = D.STRIP_H // 2 - 2
    tw_ = int(th_ * D.MASK_W / D.MASK_H)
    for k, (m, col, name) in enumerate(((da, D.C_DA, "drivable area"), (ll, D.C_LL, "lane lines"))):
        thumb = np.zeros((th_, tw_, 3), np.uint8)
        thumb[cv2.resize(m, (tw_, th_), interpolation=cv2.INTER_NEAREST).astype(bool)] = col
        yo = H + k * (th_ + 4)
        cv[yo:yo + th_, 0:tw_] = thumb
        _put(cv2, cv, name, 6, yo + 11, 0.40, INK)
    gx0, gx1, gy0, gy1 = tw_ + 18, W - 12, H + 26, HT - 22
    _put(cv2, cv, "last 10 s: speed command (cyan, RC km/h); braking (red ACTIVE / green INACTIVE)", gx0, H + 12,
         0.40, INK2, maxw=gx1 - gx0)
    for frac in (0.0, 0.5, 1.0):
        yy = int(gy1 - frac * (gy1 - gy0 - 30))
        cv2.line(cv, (gx0, yy), (gx1, yy), GRID, 1)
    if hist:
        tn = hist[-1][0]
        X = lambda t: int(gx1 - (tn - t) / D.HIST_S * (gx1 - gx0))
        Yv = lambda v: int(gy1 - min(v / 1.08, 1.0) * (gy1 - gy0 - 30))
        pts = np.array([[X(t), Yv(v)] for t, v, _ in hist if tn - t <= D.HIST_S], np.int32)
        if len(pts) > 1:
            cv2.polylines(cv, [pts.reshape(-1, 1, 2)], False, CYAN, 2, cv2.LINE_AA)
        for (t, _, h), (t2, _, _) in zip(hist, list(hist)[1:] + [(tn, 0, 0)]):
            if tn - t <= D.HIST_S:
                cv2.rectangle(cv, (X(t), gy0 + 4), (max(X(t2), X(t) + 1), gy0 + 18), GREEN if h else RED, -1)
        _put(cv2, cv, "1.08 km/h", gx0, Yv(1.08) - 8, 0.38, MUTED)
        _put(cv2, cv, "now", gx1, gy1 + 12, 0.38, MUTED, align="r")
        _put(cv2, cv, "-10 s", gx0, gy1 + 12, 0.38, MUTED)

    # ---- panel
    d, c = rec["decision"], rec["command"]
    braking = rec.get("braking") == "ACTIVE"
    x0, w, y = W + 12, PANEL_W - 24, 10
    y = _header(cv2, cv, x0, w, y, rec, fps)
    gap = 10
    tw3, th3 = (w - 2 * gap) // 3, 66
    tiles = [("THREAT", d["threat"], d["safety"], D.C_THREAT.get(d["threat"], MUTED)),
             ("SPEED CMD", D._f(c["speed_kmh"], ".2f"), "km/h (RC, commanded)", TILE),
             ("BRAKING", "ACTIVE" if braking else "INACTIVE",
              f"PB12/PB14 expected {'HIGH' if D._pb12_high(c) else 'LOW'}", RED if braking else GREEN)]
    for i, (lab, val, sub, col) in enumerate(tiles):
        tx = x0 + i * (tw3 + gap)
        _rrect(cv2, cv, (tx, y), (tx + tw3, y + th3), col, 9)
        _put(cv2, cv, lab, tx + tw3 / 2, y + 12, 0.38, WHITE, 1, "c")
        _put(cv2, cv, val, tx + tw3 / 2, y + 34, 0.70, WHITE, 1, "c", font=FB, maxw=tw3 - 10)
        _put(cv2, cv, sub, tx + tw3 / 2, y + 54, 0.35, WHITE, 1, "c", maxw=tw3 - 10)
    y += th3 + 16
    sv = c["steer_deg_right"] or 0.0
    gx0, gx1, gy = x0 + 70, x0 + w - 108, y + 6
    _put(cv2, cv, "STEER", x0, gy, 0.40, INK2)
    cv2.line(cv, (gx0, gy), (gx1, gy), GRID, 6)
    mid = (gx0 + gx1) // 2
    for t in (-20, -10, 10, 20):
        tx = int(mid + t / STEER_LIM * (gx1 - mid))
        cv2.line(cv, (tx, gy - 5), (tx, gy + 5), MUTED, 1)
    cv2.line(cv, (mid, gy - 9), (mid, gy + 9), INK2, 1)
    px = int(mid + max(-1.0, min(1.0, sv / STEER_LIM)) * (gx1 - mid))
    cv2.line(cv, (mid, gy), (px, gy), CYAN, 6)
    cv2.circle(cv, (px, gy), 6, CYAN, -1)
    _put(cv2, cv, f"{sv:+.1f} deg", x0 + w, gy, 0.42, INK, align="r")
    _put(cv2, cv, "L", gx0 - 12, gy, 0.36, MUTED, align="c")
    _put(cv2, cv, "R", gx1 + 14, gy, 0.36, MUTED, align="c")
    y += 22

    sec, k_road = _sections(rec, fps)
    g = rec.get("geometry") or {}
    foot = (f"camera pitch {D._f(g.get('pitch_deg'), '.2f')} deg, mount {D._f(g.get('mount_m'), '.3f')} m (scale)   "
            f"road ~ x{k_road:.2f}   render {render_ms:.0f} ms")
    n_rows = sum(len(r) for _, r in sec)
    head_h = 22
    rh = int(max(17, min(24, (HT - y - len(sec) * head_h - 22) / max(n_rows, 1))))
    lx, vx, ux = x0 + 4, x0 + 236, x0 + 246         # label left edge, value RIGHT edge, unit left edge
    for title, rows in sec:
        _put(cv2, cv, title, lx, y + 8, 0.40, CYAN, font=FB)
        cv2.line(cv, (lx, y + 16), (x0 + w, y + 16), GRID, 1)
        y += head_h - 2
        for k, v, u, col in rows:
            vw = _put(cv2, cv, v, vx, y + rh / 2, 0.45, col, 1, "r", maxw=150)
            _put(cv2, cv, k, lx + 8, y + rh / 2, 0.42, INK2, maxw=vx - vw - 14 - (lx + 8))   # never under the value
            _put(cv2, cv, u, ux, y + rh / 2, 0.38, MUTED, maxw=x0 + w - ux)
            y += rh
        y += 2
    _put(cv2, cv, foot, x0, min(y + 8, HT - 10), 0.38, MUTED, maxw=w)
    return cv
