#!/usr/bin/env python3
"""Power-rail sampler for the Jetson Orin Nano: voltage, current and power of every INA3221 channel (VDD_IN,
VDD_CPU_GPU_CV, VDD_SOC on the Orin Nano dev kit) -- the same sysfs values jtop shows -- with the warn / crit current
limits. Timestamps are time.perf_counter() = CLOCK_MONOTONIC on Linux, the same clock the pipeline and probe.py use,
so analyze_run.py can cut the samples to the run's exact steady-state window.

    python3 bench_all/rail_monitor.py --selftest                 # list the rails found and one reading, then exit
    python3 bench_all/rail_monitor.py --out TAG_rails.csv        # sample until SIGTERM / Ctrl-C (run_bench --rails)

Writes TAG_rails.csv (t_perf_s, <rail>_V, <rail>_A, <rail>_W ...) and TAG_rails.json (rails, sysfs paths, warn / crit
limits, sampling period, achieved sample count). The sampler pins itself to --core (default 5, the core the pipelines
leave idle) so it does not take time from the pipeline's lanes.
"""
import argparse
import glob
import json
import os
import signal
import sys
import time

ROOTS = ["/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*", "/sys/bus/i2c/drivers/ina3221x/*/iio:device*"]


def rd(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def discover():
    rails = []
    for root in ROOTS:
        for d in sorted(glob.glob(root)):
            for lab in sorted(glob.glob(os.path.join(d, "in*_label"))):
                n = os.path.basename(lab)[2:-6]                       # in1_label -> "1"
                name = rd(lab)
                if not name or name.upper() in ("NC", "SUM OF SHUNT CURRENTS"):
                    continue
                v, i = os.path.join(d, f"in{n}_input"), os.path.join(d, f"curr{n}_input")
                if not (os.path.exists(v) and os.path.exists(i)):
                    continue
                to_a = lambda x: (int(x) / 1000.0) if x not in (None, "") else None   # noqa: E731  mA -> A
                rails.append({"name": name, "dir": d, "volt": v, "curr": i,
                              "warn_A": to_a(rd(os.path.join(d, f"curr{n}_max"))),
                              "crit_A": to_a(rd(os.path.join(d, f"curr{n}_crit")))})
        if rails:
            break
    return rails


def sample(rails):
    row = []
    for r in rails:
        v, i = rd(r["volt"]), rd(r["curr"])
        V = int(v) / 1000.0 if v not in (None, "") else None                 # mV -> V
        A = int(i) / 1000.0 if i not in (None, "") else None                 # mA -> A
        row += [V, A, (V * A) if V is not None and A is not None else None]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="TAG_rails.csv")
    ap.add_argument("--period", type=float, default=0.02, help="seconds between samples (default 20 ms)")
    ap.add_argument("--core", type=int, default=5, help="pin the sampler to this core (-1 = no pinning)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    rails = discover()
    if not rails:
        print("no INA3221 rails found under " + " or ".join(ROOTS), file=sys.stderr)
        return 2
    if a.selftest:
        vals = sample(rails)
        for k, r in enumerate(rails):
            V, A, W = vals[3 * k: 3 * k + 3]
            print(f"{r['name']:16s} {V} V  {A} A  {W if W is None else round(W, 3)} W  warn {r['warn_A']} A  "
                  f"crit {r['crit_A']} A   ({r['dir']})")
        return 0
    if not a.out:
        ap.error("--out is required unless --selftest")
    if a.core >= 0:
        try:
            os.sched_setaffinity(0, {a.core})
        except (AttributeError, OSError):
            pass
    stop = {"flag": False}
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.__setitem__("flag", True))
    head = ["t_perf_s"] + [f"{r['name']}_{u}" for r in rails for u in ("V", "A", "W")]
    n = 0
    t_first = None
    with open(a.out, "w", buffering=1 << 16) as fh:
        fh.write(",".join(head) + "\n")
        nxt = time.perf_counter()
        while not stop["flag"]:
            t = time.perf_counter()
            vals = sample(rails)
            t_first = t if t_first is None else t_first
            fh.write(f"{t:.6f}," + ",".join("" if x is None else f"{x:.4f}" for x in vals) + "\n")
            n += 1
            nxt += a.period
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()
    t_last = time.perf_counter()
    meta = {"rails": [{k: r[k] for k in ("name", "dir", "warn_A", "crit_A")} for r in rails],
            "period_s": a.period, "samples": n,
            "achieved_period_ms": 1000.0 * (t_last - t_first) / max(1, n - 1) if t_first else None,
            "clock": "time.perf_counter (CLOCK_MONOTONIC)", "core": a.core,
            "units": "V = bus voltage, A = shunt current, W = V x A (instantaneous)"}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
