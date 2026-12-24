"""
decision_profiler.py -- per-stage timing of DecisionLayer.step() WITHOUT changing the decision code.

DecisionLayer.step() is verified bit-identical to the validated simulator, so it is not edited. Instead the
seven calls it makes are wrapped on the INSTANCE (same arguments, same return value, same order):

    perception  PerceptionMonitor.update        centerline  CenterlineExtractor.extract
    path        HomographyPathProvider.from_centerline       ttc  TTCEstimator.update
    assess      ObstacleAssessor.assess          overtake    DecisionLayer._overtake (planner + lane checks)
    pursuit     PurePursuitController.compute
    other       the rest of step(): path shift/taper, crossing check, output record

For every stage two clocks are read:
    wall  time.perf_counter()  -- what the frame actually waited
    cpu   time.thread_time()   -- CPU time of THIS thread only
    wait = wall - cpu          -- time the thread was runnable-but-not-running or blocked: waiting for the
                                  Python GIL (the model lanes run Python pre/post-processing concurrently)
                                  or for core 0. Large wait = contention; large cpu = the stage's own work.

Caller-side sections (run_adas_lanes.py): lock (frame hand-off lock), prep (mask/box preparation),
step (whole DecisionLayer.step), hook (everything the decision hook did for the frame).

Overhead: two clock reads per stage, ~1-2 us per frame.
"""
from __future__ import annotations

import contextlib
import csv
import time
from typing import Dict, List, Optional

import numpy as np

STAGES = [  # label, attribute of DecisionLayer holding the object (None = the layer itself), method
    ("perception", "perception", "update"),
    ("centerline", "extractor", "extract"),
    ("path", "provider", "from_centerline"),
    ("ttc", "ttc", "update"),
    ("assess", "assessor", "assess"),
    ("overtake", None, "_overtake"),
    ("pursuit", "pursuit", "compute"),
]
STAGE_LABELS = [s[0] for s in STAGES]
CALLER_LABELS = ["lock", "prep", "step", "hook"]


class DecisionProfiler:
    def __init__(self):
        self.rows: List[Dict] = []
        self._cur: Optional[Dict] = None

    # ---- instrumentation -------------------------------------------------------------------
    def instrument(self, layer) -> "DecisionProfiler":
        for label, attr, meth in STAGES:
            obj = layer if attr is None else getattr(layer, attr)
            self._wrap(obj, meth, label)
        return self

    def _wrap(self, obj, meth: str, label: str) -> None:
        fn = getattr(obj, meth)
        prof = self

        def timed(*args, **kw):
            w0, c0 = time.perf_counter(), time.thread_time()
            try:
                return fn(*args, **kw)
            finally:
                cur = prof._cur
                if cur is not None:
                    cur[label] = ((time.perf_counter() - w0) * 1e3, (time.thread_time() - c0) * 1e3)

        setattr(obj, meth, timed)          # instance attribute: shadows the class method for this object only

    # ---- per-frame bookkeeping (called by the decision hook) --------------------------------
    def begin(self) -> None:
        self._cur = {"idx": None}

    def set_idx(self, idx) -> None:
        if self._cur is not None:
            self._cur["idx"] = idx

    @contextlib.contextmanager
    def section(self, label: str):
        w0, c0 = time.perf_counter(), time.thread_time()
        try:
            yield
        finally:
            if self._cur is not None:
                self._cur[label] = ((time.perf_counter() - w0) * 1e3, (time.thread_time() - c0) * 1e3)

    def end(self, keep: bool = True) -> None:
        cur, self._cur = self._cur, None
        if not keep or cur is None or "step" not in cur:
            return
        sw, sc = cur["step"]
        inner_w = sum(cur[s][0] for s in STAGE_LABELS if s in cur)
        inner_c = sum(cur[s][1] for s in STAGE_LABELS if s in cur)
        cur["other"] = (max(sw - inner_w, 0.0), max(sc - inner_c, 0.0))
        self.rows.append(cur)

    # ---- output ----------------------------------------------------------------------------
    def labels(self) -> List[str]:
        return ["lock", "prep"] + STAGE_LABELS + ["other", "step", "hook"]

    def write_csv(self, path: str) -> None:
        labs = self.labels()
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["frame_idx"] + [f"{l}_{k}_ms" for l in labs for k in ("wall", "cpu")])
            for r in self.rows:
                wr.writerow([r["idx"]] + [f"{r[l][i]:.3f}" if l in r else "" for l in labs for i in (0, 1)])

    def summary(self, title: str = "decision profile") -> str:
        if not self.rows:
            return f"[profile] {title}: no frames"
        step_mean = float(np.mean([r["step"][0] for r in self.rows]))
        out = [f"[profile] {title}: {len(self.rows)} frames  (ms; wait = wall - thread CPU)",
               f"  {'stage':<11}{'wall mean':>10}{'p50':>8}{'p95':>8}{'max':>8}{'cpu mean':>10}"
               f"{'wait mean':>10}{'% of step':>10}"]
        for l in self.labels():
            vals = [r[l] for r in self.rows if l in r]
            if not vals:
                continue
            w = np.array([v[0] for v in vals]); c = np.array([v[1] for v in vals])
            share = f"{100 * w.mean() / step_mean:9.1f}%" if l in STAGE_LABELS + ["other"] else ""
            sep = "  " + "-" * 73 + "\n" if l == "step" else ""
            out.append(f"{sep}  {l:<11}{w.mean():10.2f}{np.percentile(w, 50):8.2f}{np.percentile(w, 95):8.2f}"
                       f"{w.max():8.2f}{c.mean():10.2f}{(w - c).mean():10.2f}{share:>10}")
        return "\n".join(out)
