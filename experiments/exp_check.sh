#!/bin/bash
# exp_check.sh : make the experiment scripts executable, then check that every flag the variants use exists in the
# code ON THE BOARD (cpu_lanes_dec may differ from the laptop copy). Any "MISSING" line = do not run that variant.
cd ~ && sed -i 's/\r$//' exp_run.sh exp_section.sh thermal_log.sh exp_check.sh && chmod +x exp_run.sh exp_section.sh thermal_log.sh
for f in exp_run.sh exp_section.sh thermal_log.sh; do bash -n $f && echo "ok       syntax $f" || echo "BROKEN   syntax $f"; done
for p in ~/jrun.sh ~/path_v2/src/run_adas_lanes_v3.py ~/sequential_pipeline/cpu_lanes_dec/lanes_pipeline.py \
         ~/sequential_pipeline/road.mp4; do
  [ -e "$p" ] && echo "ok       $p" || echo "MISSING  $p"
done
cd ~/sequential_pipeline
LH=$(~/jrun.sh python3 cpu_lanes_dec/lanes_pipeline.py --help 2>&1)
for f in --no-pin --seg-cores --det-cores --decision-thread --decision-ms --serial-noroi --archc-workers; do
  echo "$LH" | grep -q -- "$f" && echo "ok       lanes_pipeline $f" || echo "MISSING  lanes_pipeline $f"
done
# run_adas_lanes_v3 has no argparse help: it strips its own options and hands the rest to v2 and the inherited
# run_adas_lanes.py, so look for each flag in the SOURCE of the whole chain.
RA=$(find ~/path_v2 ~/sequential_pipeline -maxdepth 4 -name 'run_adas_lanes*.py' 2>/dev/null)
for f in --decision-process --port --decision-log --control-log --lanes-dir; do
  grep -q -- "$f" $RA && echo "ok       run_adas chain $f" || echo "MISSING  run_adas chain $f"
done
echo "--- without --decision-process (variant w2_decin) the same layer runs inside the perception process:"
grep -n -E '^PROC =|^if PROC:|^elif FAST' ~/path_v2/src/run_adas_lanes_v3.py
command -v stress-ng > /dev/null && echo "ok       stress-ng (B3 load)" || echo "note     no stress-ng: B3 uses 2x 'yes' instead"
# v2: power logging (exp_run.sh starts both around every run)
if [ -f bench_all/rail_monitor.py ]; then
  ~/jrun.sh python3 bench_all/rail_monitor.py --selftest > /tmp/rails_selftest.txt 2>&1 \
    && echo "ok       rail_monitor.py (rails: $(grep -o -E 'VDD_[A-Z_]+' /tmp/rails_selftest.txt | sort -u | tr '\n' ' '))" \
    || { echo "BROKEN   rail_monitor.py --selftest:"; tail -3 /tmp/rails_selftest.txt; }
else echo "MISSING  ~/sequential_pipeline/bench_all/rail_monitor.py (runs still work, but no power data)"; fi
command -v tegrastats > /dev/null && echo "ok       tegrastats" || echo "MISSING  tegrastats (runs still work, no per-core load log)"
echo "thermal zones: $(cat /sys/class/thermal/thermal_zone*/type 2>/dev/null | tr '\n' ' ')"
echo "videos in ~/sequential_pipeline: $(ls *.mp4 2>/dev/null | tr '\n' ' ')"
echo "power mode:"; nvpmodel -q 2>/dev/null | head -2
echo "free disk in home:"; df -h ~ | tail -1
