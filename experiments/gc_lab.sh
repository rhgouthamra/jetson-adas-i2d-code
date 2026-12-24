#!/bin/bash
# gc_lab.sh (10 Dec 2026): is the ~135 ms stall near frame ~9740 (same place in every W2/W2-GS run) a CPython
# garbage collection? Decode timing on the Jetson already ruled out the video decoder.
#   I: W2 @30 FPS, full video, every GC collection timed (--gc-log)      (~8 min)
#   J: W2 @30 FPS, full video, GC disabled (--gc-off --gc-log)            (~8 min)
# Same flags as gs_lab.sh / B2 (real DecisionLayerV6 in its own process); lanes from cpu_lanes_gc (= cpu_lanes_dec
# + the two opt-in flags). Output in gslab/, then gs_lab_gc.tgz.
cd $HOME/sequential_pipeline
O=gslab; mkdir -p $O; P=$O/progress.txt; NF=12396
log() { echo "=== $(date +%H:%M:%S) $* ===" | tee -a $P; }
ARGS() {  # ARGS TAG EXTRA
  echo "$HOME/path_v2/src/run_adas_lanes_v3.py --path-layer obstacle --traffic-side right --centerline-geometry 0.31,0.512 --lanes-dir cpu_lanes_gc --port none --camera-profile road_mp4 --pitch -9.11 --mount-height 0.291 --lane-width 0.46 --v-max 0.30 --decision-process --decision-log $O/${1}_decisions.csv --control-log $O/${1}_control.csv -- --arch archc --archc-workers 2 $2 --decision-thread --camera-fps 30 --max-frames $NF --baseline-dir . --harness-dir ./dvsr_experiment --twin-engine ./twinlite_384x640_int8.engine --yolo-engine ./yolov8n_int8_old.engine --video ./road.mp4 --out $O --tag $1 --quiet"
}
RUN() {  # RUN TAG EXTRA
  if [ -f $O/${1}_summary.json ]; then log "skip $1 (done)"; return; fi
  log "$1"
  $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $O/${1}_rails.csv > /dev/null 2>&1 & RM=$!
  tegrastats --interval 100 --logfile $O/${1}_tegrastats.txt > /dev/null 2>&1 & TG=$!
  echo "$(ARGS $1 "$2")" > $O/${1}_cmd.txt
  $HOME/jrun.sh python3 $(ARGS $1 "$2") > $O/${1}_console.txt 2>&1
  kill $RM $TG 2>/dev/null; wait $RM $TG 2>/dev/null; tegrastats --stop 2>/dev/null
  grep -E "cpu_lanes_gc|decisions in|Traceback|Error" $O/${1}_console.txt | tail -4 | tee -a $P
  [ -f $O/${1}_summary.json ] && log "ok $1" || log "!! FAILED $1"
  sleep 15
}
md5sum cpu_lanes_gc/lanes_pipeline.py >> $O/env_gc.txt
log "GC LAB: I (gc-log) then J (gc-off)"
RUN gs_archc_w2_gclog_f30_r1 "--gc-log"
RUN gs_archc_w2_gcoff_f30_r1 "--gc-off --gc-log"
log "GC LAB DONE"
tar czf gs_lab_gc.tgz $O/gs_archc_w2_gc* && log "packed gs_lab_gc.tgz"
