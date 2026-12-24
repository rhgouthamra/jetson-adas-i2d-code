#!/bin/bash
# v9e_lab2.sh = v9e_lab.sh + timeout 1500 s per run (10 Dec 2026, afternoon): Block A runs for paper v9e.
# Same runner, flags and decision process as gpu_lab.sh / gs_lab.sh (real DecisionLayerV6 in its own
# process, --decision-thread, INT8 TwinLiteNet+, full road.mp4, rails 20 ms + tegrastats 100 ms).
#   A  third round @30: W2-GPU r3, S-GPU r3                                        (~16 min)
#   B  FPS sweep 45 and 60: W2-GPU, S-GPU                                          (~20 min)
#   F  YOLOv8n FP16 + GPU pre/post: 600-frame verify gate, then W2-GPU-FP16, S-GPU-FP16 @30  (~18 min)
#   G  W2-GS-GPU (threads + GPU lock + GPU pre/post) @30               [needs cpu_lanes_gpu2]  (~8 min)
#   Z  gc.freeze: W2-GPU @30 with --gc-freeze + RSS log               [needs cpu_lanes_gpu2]  (~8 min)
#   L  FPS sweep 15: W2-GPU, S-GPU                                                  (~29 min)
# Finished runs are skipped (resume). Output: ~/sequential_pipeline/v9elab, packed to v9e_lab.tgz.
PARTS=${1:-GZL}
cd $HOME/sequential_pipeline
O=v9elab; mkdir -p $O; P=$O/progress.txt; NF=12396
log() { echo "=== $(date +%H:%M:%S) $* ===" | tee -a $P; }
ARGS() {  # ARGS DESIGN TAG FRAMES FPS YOLO_ENGINE EXTRA
  local lanes=cpu_lanes_gpu
  case $1 in seq_gpu)      a="--arch serial --serial-noroi --gpu-prepost";;
             archc_w2_gpu) a="--arch archc --archc-workers 2 --gpu-prepost";;
             archc_w2_gs_gpu) a="--arch archc --archc-workers 2 --gpu-prepost --gpu-serial"; lanes=cpu_lanes_gpu2;;
             archc_w2_gpu_gcf) a="--arch archc --archc-workers 2 --gpu-prepost --gc-freeze --rss-log"; lanes=cpu_lanes_gpu2;;
  esac
  echo "$HOME/path_v2/src/run_adas_lanes_v3.py --path-layer obstacle --traffic-side right --centerline-geometry 0.31,0.512 --lanes-dir $lanes --port none --camera-profile road_mp4 --pitch -9.11 --mount-height 0.291 --lane-width 0.46 --v-max 0.30 --decision-process --decision-log $O/${2}_decisions.csv --control-log $O/${2}_control.csv -- $a $6 --decision-thread --camera-fps $4 --max-frames $3 --baseline-dir . --harness-dir ./dvsr_experiment --twin-engine ./twinlite_384x640_int8.engine --yolo-engine $5 --video ./road.mp4 --out $O --tag $2 --quiet"
}
RUN() {  # RUN DESIGN TAG FRAMES FPS [YOLO_ENGINE] [EXTRA]
  local y=${5:-./yolov8n_int8_old.engine}
  if [ -f $O/${2}_summary.json ]; then log "skip $2 (done)"; return 0; fi
  log "$2  ($3 frames @ $4 FPS, $y)"
  $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $O/${2}_rails.csv > /dev/null 2>&1 & RM=$!
  tegrastats --interval 100 --logfile $O/${2}_tegrastats.txt > /dev/null 2>&1 & TG=$!
  echo "$(ARGS $1 $2 $3 $4 $y "$6")" > $O/${2}_cmd.txt
  timeout 1500 $HOME/jrun.sh python3 $(ARGS $1 $2 $3 $4 $y "$6") > $O/${2}_console.txt 2>&1
  kill $RM $TG 2>/dev/null; wait $RM $TG 2>/dev/null; tegrastats --stop 2>/dev/null
  grep -E "cpu_lanes_gpu|GPU serial|gc|decisions in|Traceback|Error" $O/${2}_console.txt | tail -4 | tee -a $P
  [ -f $O/${2}_summary.json ] && log "ok $2" || { log "!! FAILED $2"; return 1; }
  sleep 15
}
GATE() {  # GATE TAG -> writes TAG_log.json.gate PASS/FAIL (same criteria as gpu_lab.sh)
  $HOME/jrun.sh python3 - $O/${1}_log.json <<'EOF' | tee -a $P
import json, sys
d = [f["stages"] for f in json.load(open(sys.argv[1])) if "v_da" in f.get("stages", {})]
da = sum(s["v_da"] for s in d) / len(d); ll = sum(s["v_ll"] for s in d) / len(d)
ref = sum(s["v_det_ref"] for s in d); m = sum(s["v_det_match"] for s in d); g = sum(s["v_det_gpu"] for s in d)
ok = da >= 0.999 and ll >= 0.999 and ref and m / ref >= 0.99
print(f"VERIFY {len(d)} frames: DA agree {da*100:.3f}%  LL agree {ll*100:.3f}%  boxes CPU {ref} GPU {g} "
      f"matched {m} ({100*m/max(ref,1):.2f}%)  -> {'PASS' if ok else 'FAIL'}")
open(sys.argv[1] + ".gate", "w").write("PASS" if ok else "FAIL")
EOF
}
{ date; nvpmodel -q 2>&1 | head -2; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq;
  md5sum cpu_lanes_gpu/lanes_pipeline.py cpu_lanes_gpu2/lanes_pipeline.py $HOME/path_v2/src/run_adas_lanes_v3.py \
         $HOME/path_v2/src/decision_process.py yolov8n_fp16.engine 2>&1; echo "PARTS $PARTS"; } > $O/env_$(date +%H%M).txt
FP16=./yolov8n_fp16.engine
for part in $(echo $PARTS | grep -o .); do case $part in
  A) log "PART A: third round @30"
     RUN archc_w2_gpu gs_archc_w2_gpu_f30_r3 $NF 30; RUN seq_gpu gs_seq_gpu_f30_r3 $NF 30;;
  B) log "PART B: sweep 45/60"
     for f in 45 60; do RUN archc_w2_gpu gs_archc_w2_gpu_f${f}_r1 $NF $f; RUN seq_gpu gs_seq_gpu_f${f}_r1 $NF $f; done;;
  F) log "PART F: YOLO FP16 + GPU pre/post"
     VT=gs_seq_gpu_fp16_verify
     RUN seq_gpu $VT 600 30 $FP16 "--gpu-verify 600" && GATE $VT
     if [ "$(cat $O/${VT}_log.json.gate 2>/dev/null)" == PASS ]; then
       RUN archc_w2_gpu gs_archc_w2_gpu_fp16_f30_r1 $NF 30 $FP16; RUN seq_gpu gs_seq_gpu_fp16_f30_r1 $NF 30 $FP16
     else log "!! FP16 verify gate failed: FP16 timed runs skipped"; fi;;
  G) log "PART G: W2-GS-GPU @30"; RUN archc_w2_gs_gpu gs_archc_w2_gs_gpu_f30_r1 $NF 30;;
  Z) log "PART Z: gc.freeze W2-GPU @30"; RUN archc_w2_gpu_gcf gs_archc_w2_gpu_gcf_f30_r1 $NF 30;;
  L) log "PART L: sweep 15"
     RUN archc_w2_gpu gs_archc_w2_gpu_f15_r1 $NF 15; RUN seq_gpu gs_seq_gpu_f15_r1 $NF 15;;
esac; done
log "V9E LAB DONE ($PARTS)"
tar czf v9e_lab_$(date +%H%M).tgz $O && log "packed"
