#!/usr/bin/env python3
"""GPU-GPU overlap of the two model streams, from Nsight Systems SQLite exports (runs on the Jetson or laptop).

    python3 cpu_lanes/nsys_gpu_overlap.py nsysov_20261014             # every nsys_<arm>.sqlite in the folder
    python3 cpu_lanes/nsys_gpu_overlap.py nsysov_20261014 --plot      # + B&W kernel timeline PNG per arm
    python3 cpu_lanes/nsys_gpu_overlap.py dvsr_experiment/dvsr_core_20261006   # old par_orig / dvsr / dec traces

Definitions (CUPTI activity records, ns, restricted to the captured window):
  model streams    the two streams with the most kernels; named TwinLiteNet+ / YOLOv8n by kernels per inference
                   (larger = TwinLiteNet+; Orin INT8 engines ~307 vs ~155)
  inference        H2D copy .. last D2H copy before the next H2D on that stream (one per processed frame)
  GPU-GPU overlap  time in which a kernel of one stream and a kernel of the other execute at the same time
                   (intersection of the two kernel-busy unions)  <- the main number
  span overlap     time in which both streams have an inference open. Span overlap with ~0 GPU-GPU overlap means
                   the GPU interleaves the two streams' kernels but never runs them together
  co-pending       launch call start .. kernel end on both streams at once (as analysis/nsys_overlap_check.py)
  inflation        duration of a layer's kernel (k-th kernel of the inference) when it overlaps the other stream /
                   that layer's median when it runs alone = cost of sharing the 8 SMs
  launch threads   OS threads that issued each stream's launches and the CPU cores they ran on (SCHED_EVENTS):
                   checks that each model's work really comes from its own lane
Profiled timings carry tracer overhead: use them for structure (does overlap happen, how much), not for latency.
"""
import argparse
import bisect
import glob
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict

import numpy as np

H2D, D2H = 1, 2                                   # CUPTI copyKind
CPU_RANGES = ("seg", "det", "wait_next", "after_output", "decision")


# ------------------------------------------------------------------ interval helpers (lists of [start, end])
def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def total(u):
    return float(sum(e - s for s, e in u))


def inter(a, b):
    """Intersection of two unions -> union."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            out.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def clip_len(u, starts, s, e):
    """Length of union u (with precomputed starts) inside [s, e]."""
    k = max(bisect.bisect_right(starts, s) - 1, 0)
    tot = 0
    while k < len(u) and u[k][0] < e:
        a, b = max(u[k][0], s), min(u[k][1], e)
        if b > a:
            tot += b - a
        k += 1
    return tot


def hits(u, starts, s, e):
    """Does [s, e] intersect union u?"""
    k = bisect.bisect_left(starts, e) - 1
    return k >= 0 and u[k][1] > s


def pct(x, y):
    return 100.0 * x / y if y else float("nan")


def tid_of(gtid):
    return int(gtid) & 0xFFFFFF


# ------------------------------------------------------------------ one trace
def q(c, sql, *args):
    try:
        return c.execute(sql, args).fetchall()
    except sqlite3.Error:
        return []


def inference_spans(copies, kernels, gap=1e6):
    """[(start, end)] per inference: H2D .. last D2H before the next H2D. Fallback: kernels separated by > gap."""
    h2d = sorted(s for s, e, k in copies if k == H2D)
    d2h = sorted((s, e) for s, e, k in copies if k == D2H)
    if h2d and d2h:
        out = []
        ds = [s for s, _ in d2h]
        for i, s0 in enumerate(h2d):
            nxt = h2d[i + 1] if i + 1 < len(h2d) else float("inf")
            lo, hi = bisect.bisect_left(ds, s0), bisect.bisect_left(ds, nxt)
            if hi > lo:
                out.append((s0, max(e for _, e in d2h[lo:hi])))
        return out, "H2D..D2H"
    out = []
    for s, e in kernels:
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out], "kernel gap > 1 ms"


def analyse(path, plot_dir=None, plot_ms=100.0):
    arm = os.path.basename(path)
    arm = arm[5:-7] if arm.startswith("nsys_") and arm.endswith(".sqlite") else os.path.splitext(arm)[0]
    c = sqlite3.connect("file:" + os.path.abspath(path).replace("\\", "/") + "?mode=ro", uri=True)
    K = q(c, """select k.start, k.end, k.streamId, coalesce(s.value, ''), r.start, r.globalTid
                from CUPTI_ACTIVITY_KIND_KERNEL k
                left join StringIds s on s.id = k.shortName
                left join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId""")
    if not K:
        return {"arm": arm, "error": "no kernels in the trace (capture window missed the run?)"}
    by = defaultdict(list)
    for row in K:
        by[row[2]].append(row)
    streams = sorted(by, key=lambda s: -len(by[s]))[:2]
    if len(streams) < 2:
        return {"arm": arm, "error": f"only one stream with kernels ({streams})"}
    copies = defaultdict(list)
    for s, e, st, kind in q(c, "select start, end, streamId, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"):
        copies[st].append((s, e, kind))

    S = {}
    for st in streams:
        ks = sorted(by[st])
        kern = [(r[0], r[1]) for r in ks]
        sp, how = inference_spans(copies.get(st, []), kern)
        kst = [s for s, _ in kern]
        per = [bisect.bisect_left(kst, e) - bisect.bisect_left(kst, s) for s, e in sp]
        S[st] = {"rows": ks, "kern": kern, "busy": union([list(x) for x in kern]), "spans": sp, "span_rule": how,
                 "k_per_inf": float(np.median(per)) if per else float(len(kern))}
    tw, yo = sorted(streams, key=lambda s: -S[s]["k_per_inf"])
    names = {tw: "TwinLiteNet+", yo: "YOLOv8n"}
    T, Y = S[tw], S[yo]
    t0 = min(T["kern"][0][0], Y["kern"][0][0])
    t1 = max(max(e for _, e in T["kern"]), max(e for _, e in Y["kern"]))
    win = t1 - t0
    prio = {r[0]: r[1] for r in q(c, "select streamId, priority from TARGET_INFO_CUDA_STREAM")}

    # GPU-GPU overlap
    O = inter(T["busy"], Y["busy"])
    o = total(O)
    bT, bY = total(T["busy"]), total(Y["busy"])
    gpu_any = total(union(T["busy"] + Y["busy"]))
    # overlapping kernel pairs
    ys = [s for s, _ in Y["kern"]]
    pairs = 0
    for s, e in T["kern"]:
        k = bisect.bisect_left(ys, e) - 1
        while k >= 0 and Y["kern"][k][1] > s:
            pairs += 1
            k -= 1

    # span overlap and per-inference overlap
    spT = union([list(x) for x in T["spans"]])
    spY = union([list(x) for x in Y["spans"]])
    span_ov = total(inter(spT, spY))
    Ost = [s for s, _ in O]
    per_y = [clip_len(O, Ost, s, e) for s, e in Y["spans"]]
    per_t = [clip_len(O, Ost, s, e) for s, e in T["spans"]]
    y_len = np.array([e - s for s, e in Y["spans"]], float)
    t_len = np.array([e - s for s, e in T["spans"]], float)
    py, pt = np.array(per_y, float), np.array(per_t, float)

    def med(x):
        return float(np.median(x)) / 1e6 if len(x) else float("nan")

    # co-pending (launch -> kernel end)
    pend = {}
    for st in (tw, yo):
        pend[st] = union([[r[4], r[1]] for r in S[st]["rows"] if r[4] is not None])
    co_pend = total(inter(pend[tw], pend[yo]))

    # kernel inflation when overlapping the other stream, matched by LAYER: the k-th kernel of every complete
    # inference is the same layer, so its overlapped durations are compared with its own non-overlapped ones.
    # (Matching by kernel name mixes different layers that share a name, e.g. generatedNativePointwise.)
    infl = {}
    for st, other in ((tw, yo), (yo, tw)):
        ob = S[other]["busy"]
        obs = [s for s, _ in ob]
        kern = S[st]["kern"]
        kst = [s for s, _ in kern]
        per_inf = [kern[bisect.bisect_left(kst, s):bisect.bisect_left(kst, e)] for s, e in S[st]["spans"]]
        n_k = int(round(S[st]["k_per_inf"]))
        solo, conc = defaultdict(list), defaultdict(list)
        for inf in per_inf:
            if len(inf) != n_k:
                continue
            for k, (s, e) in enumerate(inf):
                (conc if hits(ob, obs, s, e) else solo)[k].append(e - s)
        num = den = 0.0
        n_conc = 0
        for k, v in conc.items():
            if len(solo.get(k, [])) >= 3:
                num += sum(v)
                den += len(v) * float(np.median(solo[k]))
                n_conc += len(v)
        infl[st] = {"ratio": (num / den) if den else None, "kernels_overlapping": sum(len(v) for v in conc.values()),
                    "kernels_matched": n_conc}

    # launch -> start delay
    delay = {}
    for st in (tw, yo):
        d = np.array([(r[0] - r[4]) / 1e3 for r in S[st]["rows"] if r[4] is not None], float)
        delay[st] = (float(np.percentile(d, 50)), float(np.percentile(d, 95))) if len(d) else (None, None)

    # launching threads and their CPU cores
    threads = {}
    tnames = {g: n for g, n in q(c, "select t.globalTid, s.value from ThreadNames t join StringIds s on s.id = t.nameId")}
    sched = defaultdict(Counter)
    for g, cpu in q(c, "select globalTid, cpu from SCHED_EVENTS where isSchedIn = 1 and start between ? and ?", t0, t1):
        sched[g][cpu] += 1
    for st in (tw, yo):
        cnt = Counter(r[5] for r in S[st]["rows"] if r[5] is not None)
        threads[st] = []
        for g, n in cnt.most_common(3):
            cores = sched.get(g)
            tot_sw = sum(cores.values()) if cores else 0
            threads[st].append({"tid": tid_of(g), "name": tnames.get(g), "launches": n,
                                "cores": {int(k): round(100.0 * v / tot_sw, 1) for k, v in sorted(cores.items())}
                                if cores else None})

    # CPU side: NVTX ranges of the pipelines (seg / det lanes running at the same time)
    nv = defaultdict(list)
    for s, e, text, g in q(c, """select n.start, n.end, coalesce(n.text, s.value), n.globalTid from NVTX_EVENTS n
                                 left join StringIds s on s.id = n.textId
                                 where n.end is not null and n.start between ? and ?""", t0, t1):
        if text in CPU_RANGES:
            nv[text].append((s, e, g))
    cpu = {}
    if nv.get("seg") and nv.get("det"):
        us = union([[s, e] for s, e, _ in nv["seg"]])
        ud = union([[s, e] for s, e, _ in nv["det"]])
        cpu = {"seg_ms": total(us) / 1e6, "det_ms": total(ud) / 1e6, "both_open_ms": total(inter(us, ud)) / 1e6,
               "seg_tids": sorted({tid_of(g) for *_, g in nv["seg"]}),
               "det_tids": sorted({tid_of(g) for *_, g in nv["det"]})}

    # copies of one stream during kernels of the other (copy engine || SMs)
    cp_ov = 0.0
    for st, other in ((tw, yo), (yo, tw)):
        cu = union([[s, e] for s, e, _ in copies.get(st, [])])
        cp_ov += total(inter(cu, S[other]["busy"]))

    res = {
        "arm": arm, "file": path, "window_ms": win / 1e6,
        "streams": {names[st]: {"streamId": st, "priority": prio.get(st), "kernels": len(S[st]["kern"]),
                                "inferences": len(S[st]["spans"]), "kernels_per_inference": S[st]["k_per_inf"],
                                "span_rule": S[st]["span_rule"], "kernel_busy_ms": total(S[st]["busy"]) / 1e6,
                                "launch_to_start_us_p50_p95": delay[st],
                                "kernel_inflation_when_overlapped": infl[st]["ratio"],
                                "kernels_overlapping_other": infl[st]["kernels_overlapping"],
                                "launch_threads": threads[st]} for st in (tw, yo)},
        "gpu_gpu_overlap_ms": o / 1e6, "gpu_gpu_overlap_pct_window": pct(o, win),
        "gpu_gpu_overlap_pct_of_yolo_busy": pct(o, bY), "gpu_gpu_overlap_pct_of_twin_busy": pct(o, bT),
        "overlapping_kernel_pairs": pairs,
        "gpu_gpu_overlap_ms_per_yolo_inference": (o / 1e6 / len(Y["spans"])) if Y["spans"] else float("nan"),
        "gpu_busy_any_pct_window": pct(gpu_any, win),
        "span_overlap_ms": span_ov / 1e6, "span_overlap_pct_window": pct(span_ov, win),
        "kernel_overlap_within_open_spans_pct": pct(o, span_ov),
        "yolo_inferences_with_overlap_pct": pct(int((py > 0).sum()), len(py)),
        "twin_inferences_with_overlap_pct": pct(int((pt > 0).sum()), len(pt)),
        "yolo_overlap_per_inference_ms_median": med(py),
        "yolo_span_ms_median_overlapped": med(y_len[py > 0]), "yolo_span_ms_median_alone": med(y_len[py == 0]),
        "twin_span_ms_median_overlapped": med(t_len[pt > 0]), "twin_span_ms_median_alone": med(t_len[pt == 0]),
        "span_counts_overlapped_alone": {"yolo": [int((py > 0).sum()), int((py == 0).sum())],
                                         "twin": [int((pt > 0).sum()), int((pt == 0).sum())]},
        "co_pending_ms": co_pend / 1e6, "co_pending_pct_window": pct(co_pend, win),
        "copy_vs_other_kernels_ms": cp_ov / 1e6,
        "cpu_nvtx": cpu,
    }
    if plot_dir:
        res["plot"] = timeline(plot_dir, arm, T, Y, O, t0, win, plot_ms)
    return res


def timeline(plot_dir, arm, T, Y, O, t0, win, ms):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                   # pragma: no cover
        return f"no plot ({e.__class__.__name__}: matplotlib missing)"
    a = t0 + win / 2 - ms * 5e5                              # window in the middle of the capture (not cherry-picked)
    b = a + ms * 1e6

    def bars(iv):
        return [((s - a) / 1e6, (e - s) / 1e6) for s, e in iv if e > a and s < b]
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.broken_barh(bars(T["kern"]), (2.1, 0.8), facecolors="black")
    ax.broken_barh(bars(Y["kern"]), (1.1, 0.8), facecolors="0.55")
    ax.broken_barh(bars(O), (0.1, 0.8), facecolors="white", edgecolor="black", hatch="////", linewidth=0.4)
    for row, sp in ((2.0, T["spans"]), (1.0, Y["spans"])):
        for s, w in bars(sp):
            ax.plot([s, s + w], [row + 0.95] * 2, color="black", lw=0.6)
    ax.set_yticks([0.5, 1.5, 2.5])
    ax.set_yticklabels(["both running", "YOLOv8n", "TwinLiteNet+"], fontsize=8)
    ax.set_xlim(0, ms)
    ax.set_ylim(0, 3.1)
    ax.set_xlabel(f"time (ms), {ms:g} ms window in the middle of the capture", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(f"{arm}: GPU kernels per stream (lines = inference spans)", fontsize=8)
    fig.tight_layout()
    out = os.path.join(plot_dir, f"nsys_{arm}_gpu_timeline.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ report
def show(r):
    print("=" * 100)
    if "error" in r:
        print(f"{r['arm']}: {r['error']}")
        return
    print(f"{r['arm']}: capture window {r['window_ms']:.0f} ms")
    for n, s in r["streams"].items():
        thr = "; ".join(f"tid {t['tid']}{' ' + t['name'] if t['name'] else ''} ({t['launches']} launches"
                        f"{', cores ' + str(t['cores']) if t['cores'] else ''})" for t in s["launch_threads"])
        infl = s["kernel_inflation_when_overlapped"]
        print(f"  {n:13s} stream {s['streamId']} prio {s['priority']}: {s['kernels']} kernels, {s['inferences']} "
              f"inferences ({s['kernels_per_inference']:.0f} kernels each, {s['span_rule']}), busy "
              f"{s['kernel_busy_ms']:.0f} ms; launch->start p50/p95 {s['launch_to_start_us_p50_p95'][0]:.0f}/"
              f"{s['launch_to_start_us_p50_p95'][1]:.0f} us; inflation when overlapped "
              f"{'-' if infl is None else f'x{infl:.2f}'}")
        print(f"  {'':13s} launched by: {thr}")
    print(f"  GPU-GPU overlap (kernels of both streams executing together): {r['gpu_gpu_overlap_ms']:.1f} ms = "
          f"{r['gpu_gpu_overlap_pct_window']:.1f} % of the window, {r['gpu_gpu_overlap_pct_of_yolo_busy']:.1f} % of "
          f"YOLOv8n kernel time, {r['gpu_gpu_overlap_pct_of_twin_busy']:.1f} % of TwinLiteNet+ kernel time; "
          f"{r['overlapping_kernel_pairs']} overlapping kernel pairs")
    print(f"  inferences open together: {r['span_overlap_ms']:.0f} ms ({r['span_overlap_pct_window']:.1f} %); of that "
          f"time kernels really ran together {r['kernel_overlap_within_open_spans_pct']:.1f} %")
    n = r["span_counts_overlapped_alone"]
    print(f"  YOLOv8n inferences with overlap {r['yolo_inferences_with_overlap_pct']:.0f} % (median "
          f"{r['yolo_overlap_per_inference_ms_median']:.2f} ms each); span median overlapped "
          f"{r['yolo_span_ms_median_overlapped']:.2f} ms (n={n['yolo'][0]}) vs alone "
          f"{r['yolo_span_ms_median_alone']:.2f} ms (n={n['yolo'][1]})")
    print(f"  TwinLiteNet+ inferences with overlap {r['twin_inferences_with_overlap_pct']:.0f} %; span median "
          f"overlapped {r['twin_span_ms_median_overlapped']:.2f} ms (n={n['twin'][0]}) vs alone "
          f"{r['twin_span_ms_median_alone']:.2f} ms (n={n['twin'][1]})")
    print(f"  co-pending {r['co_pending_ms']:.0f} ms ({r['co_pending_pct_window']:.1f} %); GPU busy (either stream) "
          f"{r['gpu_busy_any_pct_window']:.1f} %; copies of one stream during the other's kernels "
          f"{r['copy_vs_other_kernels_ms']:.1f} ms")
    if r["cpu_nvtx"]:
        u = r["cpu_nvtx"]
        print(f"  CPU (NVTX): seg {u['seg_ms']:.0f} ms on tids {u['seg_tids']}, det {u['det_ms']:.0f} ms on tids "
              f"{u['det_tids']}, both open {u['both_open_ms']:.0f} ms")
    if r.get("plot"):
        print(f"  timeline: {r['plot']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="folders with nsys_<arm>.sqlite, or .sqlite files")
    ap.add_argument("--plot", action="store_true", help="B&W kernel timeline PNG per arm (needs matplotlib)")
    ap.add_argument("--plot-ms", type=float, default=100.0)
    ap.add_argument("--out-dir", default=None,
                    help="where nsys_gpu_overlap.json and the PNGs go (default: the folder of the first path)")
    a = ap.parse_args()
    out_dir = a.out_dir or (a.paths[0] if os.path.isdir(a.paths[0]) else os.path.dirname(a.paths[0]) or ".")
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for p in a.paths:
        files += sorted(glob.glob(os.path.join(p, "nsys_*.sqlite"))) if os.path.isdir(p) else [p]
    if not files:
        sys.exit("no nsys_*.sqlite found")
    res = []
    for f in files:
        r = analyse(f, out_dir if a.plot else None, a.plot_ms)
        show(r)
        res.append(r)
    ok = [r for r in res if "error" not in r]
    print("=" * 100)
    print(f"{'arm':22s} {'GPU-GPU ov ms':>13s} {'ms/frame':>8s} {'% window':>9s} {'% YOLO':>7s} {'pairs':>7s} "
          f"{'Y inf ov%':>9s} {'co-pend%':>8s} {'xT':>5s} {'xY':>5s} {'launch tids':>12s}")
    for r in ok:
        s = list(r["streams"].values())
        tids = len({t["tid"] for x in s for t in x["launch_threads"]})
        f = [x["kernel_inflation_when_overlapped"] for x in s]
        print(f"{r['arm']:22s} {r['gpu_gpu_overlap_ms']:13.1f} {r['gpu_gpu_overlap_ms_per_yolo_inference']:8.2f} "
              f"{r['gpu_gpu_overlap_pct_window']:9.1f} "
              f"{r['gpu_gpu_overlap_pct_of_yolo_busy']:7.1f} {r['overlapping_kernel_pairs']:7d} "
              f"{r['yolo_inferences_with_overlap_pct']:9.0f} {r['co_pending_pct_window']:8.1f} "
              f"{'-' if f[0] is None else f'{f[0]:.2f}':>5s} {'-' if f[1] is None else f'{f[1]:.2f}':>5s} {tids:12d}")
    print("ms/frame = GPU-GPU overlap per YOLOv8n inference. xT / xY = kernel duration when overlapping the other "
          "stream / alone (same layer).\nlaunch tids = OS threads issuing the two streams' launches (1 = one CPU "
          "thread drives both). Reference (Orin, gated, no profiler): at most ~1.25 ms/frame of GPU time can be saved.")
    out = os.path.join(out_dir, "nsys_gpu_overlap.json")
    try:
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
        print(f"json: {out}")
    except OSError as e:
        print(f"json not written ({e})")


if __name__ == "__main__":
    main()
