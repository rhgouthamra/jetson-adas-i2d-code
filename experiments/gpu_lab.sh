#!/bin/bash
# gpu_lab.sh (10 Dec 2026): S-GPU and W2-GPU = S / W2 with CUDA pre/post-processing (cpu_lanes_gpu --gpu-prepost).
# Same flags as gs_lab.sh / B2 (real DecisionLayerV6 in its own process, --decision-thread, INT8 engines, full video).
#   V  S-GPU, 600 frames, --gpu-verify 600: GPU vs CPU path on the same frames (gate)   (~1 min)
#   W  W2-GPU @30 FPS, full video                                                      (~7.5 min)
#   S  S-GPU  @30 FPS, full video                                                      (~7.5 min)
#   X  second round of W and S                                                         (~15 min)
PARTS=${1:-VWSX}
cd $HOME/sequential_pipeline
O=gslab; mkdir -p $O; P=$O/progress.txt; NF=12396
log() { echo "=== $(date +%H:%M:%S) $* ===" | tee -a $P; }
ARGS() {  # ARGS DESIGN TAG FRAMES EXTRA
  case $1 in seq_gpu) a="--arch serial --serial-noroi --gpu-prepost";;
             archc_w2_gpu) a="--arch archc --archc-workers 2 --gpu-prepost";; esac
  echo "$HOME/path_v2/src/run_adas_lanes_v3.py --path-layer obstacle --traffic-side right --centerline-geometry 0.31,0.512 --lanes-dir cpu_lanes_gpu --port none --camera-profile road_mp4 --pitch -9.11 --mount-height 0.291 --lane-width 0.46 --v-max 0.30 --decision-process --decision-log $O/${2}_decisions.csv --control-log $O/${2}_control.csv -- $a $4 --decision-thread --camera-fps 30 --max-frames $3 --baseline-dir . --harness-dir ./dvsr_experiment --twin-engine ./twinlite_384x640_int8.engine --yolo-engine ./yolov8n_int8_old.engine --video ./road.mp4 --out $O --tag $2 --quiet"
}
RUN() {  # RUN DESIGN TAG FRAMES [EXTRA]
  if [ -f $O/${2}_summary.json ]; then log "skip $2 (done)"; return 0; fi
  log "$2  ($3 frames)"
  $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $O/${2}_rails.csv > /dev/null 2>&1 & RM=$!
  tegrastats --interval 100 --logfile $O/${2}_tegrastats.txt > /dev/null 2>&1 & TG=$!
  echo "$(ARGS $1 $2 $3 "$4")" > $O/${2}_cmd.txt
  $HOME/jrun.sh python3 $(ARGS $1 $2 $3 "$4") > $O/${2}_console.txt 2>&1
  kill $RM $TG 2>/dev/null; wait $RM $TG 2>/dev/null; tegrastats --stop 2>/dev/null
  grep -E "cpu_lanes_gpu|decisions in|Traceback|Error" $O/${2}_console.txt | tail -4 | tee -a $P
  [ -f $O/${2}_summary.json ] && log "ok $2" || { log "!! FAILED $2"; return 1; }
  sleep 15
}
md5sum cpu_lanes_gpu/lanes_pipeline.py >> $O/env_gpu.txt
VT=gs_seq_gpu_verify2   # v2 kernel: bit-exact OpenCV fixed-point resize (v1 float resize failed the gate)
if [[ $PARTS == *V* || $PARTS == *X* ]]; then
  RUN seq_gpu $VT 600 "--gpu-verify 600" || exit 1
  $HOME/jrun.sh python3 - $O/${VT}_log.json <<'EOF' | tee -a $P
import json, sys
d = [f["stages"] for f in json.load(open(sys.argv[1])) if "v_da" in f.get("stages", {})]
da = sum(s["v_da"] for s in d) / len(d); ll = sum(s["v_ll"] for s in d) / len(d)
ref = sum(s["v_det_ref"] for s in d); m = sum(s["v_det_match"] for s in d); g = sum(s["v_det_gpu"] for s in d)
ok = da >= 0.999 and ll >= 0.999 and ref and m / ref >= 0.99
print(f"VERIFY {len(d)} frames: DA agree {da*100:.3f}%  LL agree {ll*100:.3f}%  boxes CPU {ref} GPU {g} "
      f"matched {m} ({100*m/max(ref,1):.2f}%)  -> {'PASS' if ok else 'FAIL'}")
open(sys.argv[1] + ".gate", "w").write("PASS" if ok else "FAIL")
EOF
  if [ "$(cat $O/${VT}_log.json.gate 2>/dev/null)" != PASS ]; then log "!! GPU verify FAILED: timed runs skipped"; exit 1; fi
fi
[[ $PARTS == *W* ]] && RUN archc_w2_gpu gs_archc_w2_gpu_f30_r1 $NF
[[ $PARTS == *S* ]] && RUN seq_gpu gs_seq_gpu_f30_r1 $NF
if [[ $PARTS == *X* ]]; then
  RUN archc_w2_gpu gs_archc_w2_gpu_f30_r1 $NF; RUN seq_gpu gs_seq_gpu_f30_r1 $NF
  RUN archc_w2_gpu gs_archc_w2_gpu_f30_r2 $NF; RUN seq_gpu gs_seq_gpu_f30_r2 $NF
fi
log "GPU LAB DONE ($PARTS)"
tar czf gs_lab_gpu.tgz $O/gs_*gpu* && log "packed gs_lab_gpu.tgz"
