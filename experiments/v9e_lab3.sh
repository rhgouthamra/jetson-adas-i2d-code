#!/bin/bash
# v9e_lab3.sh (10 Dec 2026, 14:50): replaces v9e_lab2.sh. Runs after v9e_lab.sh (parts A, B; its part F is skipped).
#  1. L  = rest of A2: FPS sweep 15 for W2-GPU and S-GPU (always run, no deadline check)        (~30 min)
#  2. then the items in v9e_order.txt, re-read before every item, highest priority first, each only if it
#     can finish before DEADLINE:
#       STM32  W2-GPU @30 with the NUCLEO on /dev/ttyACM0, 3600 frames (ACK RTT); only once STM32_GO exists  (~4)
#       A3     power protocol: 60 s idle, then 3 rounds x {S-GPU, W2-GPU} x 1800 frames, rails 20 ms       (~14)
#       A4     Nsight 10 s window, W2-GPU and S-GPU (1500 frames each) + overlap script                    (~7)
#       A5     gc.freeze + RSS: W2-GPU @30 full video                                                     (~8)
#       A6     YOLO FP16: 600-frame verify gate, then W2-GPU-FP16 @30 full                                 (~11)
#       A6S    S-GPU-FP16 @30 full                                                                         (~8)
#       A7     W2-GS-GPU @30 full                                                                          (~8)
cd $HOME/sequential_pipeline
O=v9elab; mkdir -p $O; P=$O/progress.txt; NF=12396
DEADLINE=$(date -d "${DEADLINE_HM:-16:20}" +%s)
log() { echo "=== $(date +%H:%M:%S) $* ===" | tee -a $P; }
ARGS() {  # ARGS DESIGN TAG FRAMES FPS YOLO_ENGINE OUTDIR EXTRA
  local lanes=cpu_lanes_gpu port=none
  case $1 in seq_gpu)          a="--arch serial --serial-noroi --gpu-prepost";;
             archc_w2_gpu)     a="--arch archc --archc-workers 2 --gpu-prepost";;
             archc_w2_gpu_stm32) a="--arch archc --archc-workers 2 --gpu-prepost"; port=/dev/ttyACM0;;
             archc_w2_gs_gpu)  a="--arch archc --archc-workers 2 --gpu-prepost --gpu-serial"; lanes=cpu_lanes_gpu2;;
             archc_w2_gpu_gcf) a="--arch archc --archc-workers 2 --gpu-prepost --gc-freeze --rss-log"; lanes=cpu_lanes_gpu2;;
  esac
  echo "$HOME/path_v2/src/run_adas_lanes_v3.py --path-layer obstacle --traffic-side right --centerline-geometry 0.31,0.512 --lanes-dir $lanes --port $port --camera-profile road_mp4 --pitch -9.11 --mount-height 0.291 --lane-width 0.46 --v-max 0.30 --decision-process --decision-log $6/${2}_decisions.csv --control-log $6/${2}_control.csv -- $a $7 --decision-thread --camera-fps $4 --max-frames $3 --baseline-dir . --harness-dir ./dvsr_experiment --twin-engine ./twinlite_384x640_int8.engine --yolo-engine $5 --video ./road.mp4 --out $6 --tag $2 --quiet"
}
RUN() {  # RUN DESIGN TAG FRAMES FPS [YOLO_ENGINE] [EXTRA]
  local y=${5:-./yolov8n_int8_old.engine}
  if [ -f $O/${2}_summary.json ]; then log "skip $2 (done)"; return 0; fi
  log "$2  ($3 frames @ $4 FPS, $y)"
  $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $O/${2}_rails.csv > /dev/null 2>&1 & RM=$!
  tegrastats --interval 100 --logfile $O/${2}_tegrastats.txt > /dev/null 2>&1 & TG=$!
  echo "$(ARGS $1 $2 $3 $4 $y $O "$6")" > $O/${2}_cmd.txt
  timeout 1500 $HOME/jrun.sh python3 $(ARGS $1 $2 $3 $4 $y $O "$6") > $O/${2}_console.txt 2>&1
  kill $RM $TG 2>/dev/null; wait $RM $TG 2>/dev/null; tegrastats --stop 2>/dev/null
  grep -E "cpu_lanes_gpu|GPU serial|gc|RSS|link:|decisions in|Traceback|Error" $O/${2}_console.txt | tail -5 | tee -a $P
  [ -f $O/${2}_summary.json ] && log "ok $2" || { log "!! FAILED $2"; return 1; }
  sleep 15
}
GATE() {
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
EST() { case $1 in STM32) echo 4;; A3) echo 14;; A4) echo 7;; A5) echo 8;; A6) echo 11;; A6S) echo 8;; A7) echo 8;; *) echo 99;; esac; }
FP16=./yolov8n_fp16.engine
DO() { case $1 in
  STM32) if [ -e /dev/ttyACM0 ]; then RUN archc_w2_gpu_stm32 gs_archc_w2_gpu_stm32_f30_r1 3600 30
         else log "!! STM32_GO but /dev/ttyACM0 missing: waiting for it"; rm -f STM32_GO; return 2; fi;;
  A3) PW=$O/power; mkdir -p $PW; log "A3 power: idle 60 s"; sleep 20
      $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $PW/idle_rails.csv > /dev/null 2>&1 & RM=$!; sleep 60; kill $RM; wait $RM
      for r in 1 2 3; do
        case $r in 2) order="archc_w2_gpu seq_gpu";; *) order="seq_gpu archc_w2_gpu";; esac
        for c in $order; do T=pw_${c}_r$r; log "A3 power round $r $c"
          $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $PW/${T}_rails.csv > /dev/null 2>&1 & RM=$!
          timeout 600 $HOME/jrun.sh python3 $(ARGS $c $T 1800 30 ./yolov8n_int8_old.engine $PW) > $PW/${T}_console.txt 2>&1
          kill $RM; wait $RM; grep -E "decisions in|Traceback" $PW/${T}_console.txt | tee -a $P; sleep 20
        done
      done;;
  A4) N=$O/nsys; mkdir -p $N
      for c in archc_w2_gpu seq_gpu; do T=nsys_$c; log "A4 nsys $c"
        timeout 400 nsys profile -t cuda,nvtx,osrt --delay 25 --duration 10 --kill none -o $N/$T --force-overwrite true \
          $HOME/jrun.sh python3 $(ARGS $c $T 1500 30 ./yolov8n_int8_old.engine $N) > $N/${T}_console.txt 2>&1
        while pgrep -f -- "--tag $T " > /dev/null; do sleep 1; done
        rm -f $N/$T.sqlite; nsys export --type sqlite --output $N/$T.sqlite $N/$T.nsys-rep >> $N/${T}_console.txt 2>&1
        [ -s $N/$T.sqlite ] && log "ok $T.sqlite" || log "!! no trace $T"; sleep 15
      done
      $HOME/jrun.sh python3 cpu_lanes/nsys_gpu_overlap.py $N > $N/nsys_gpu_overlap.txt 2>&1; tail -5 $N/nsys_gpu_overlap.txt | tee -a $P;;
  A5) RUN archc_w2_gpu_gcf gs_archc_w2_gpu_gcf_f30_r1 $NF 30;;
  A6) VT=gs_seq_gpu_fp16_verify
      RUN seq_gpu $VT 600 30 $FP16 "--gpu-verify 600" && GATE $VT
      if [ "$(cat $O/${VT}_log.json.gate 2>/dev/null)" == PASS ]; then RUN archc_w2_gpu gs_archc_w2_gpu_fp16_f30_r1 $NF 30 $FP16
      else log "!! FP16 verify gate failed: FP16 timed runs skipped"; touch $O/done_A6S; fi;;
  A6S) RUN seq_gpu gs_seq_gpu_fp16_f30_r1 $NF 30 $FP16;;
  A7) RUN archc_w2_gs_gpu gs_archc_w2_gs_gpu_f30_r1 $NF 30;;
esac; }

# undo the part-F skip marker used to stop v9e_lab.sh before its FP16 part
rm -f $O/gs_seq_gpu_fp16_verify_summary.json $O/gs_seq_gpu_fp16_verify_log.json.gate
{ date; md5sum v9e_lab3.sh cpu_lanes_gpu/lanes_pipeline.py cpu_lanes_gpu2/lanes_pipeline.py; cat v9e_order.txt; } > $O/env_lab3_$(date +%H%M).txt
log "LAB3 start (deadline $(date -d @$DEADLINE +%H:%M)); L = rest of A2 first"
RUN archc_w2_gpu gs_archc_w2_gpu_f15_r1 $NF 15; RUN seq_gpu gs_seq_gpu_f15_r1 $NF 15
while true; do
  next=""
  for it in $(cat v9e_order.txt 2>/dev/null); do
    [ -f $O/done_$it ] && continue
    [ $it == STM32 ] && [ ! -f STM32_GO ] && continue
    (( $(date +%s) + $(EST $it) * 60 > DEADLINE )) && continue
    next=$it; break
  done
  if [ -z "$next" ]; then
    if [ ! -f $O/done_STM32 ] && (( $(date +%s) + 4 * 60 <= DEADLINE )); then sleep 20; continue; fi
    break
  fi
  log ">> item $next (est $(EST $next) min)"
  DO $next; rc=$?; [ $rc -ne 2 ] && touch $O/done_$next
done
for it in $(cat v9e_order.txt); do [ -f $O/done_$it ] || log "not run: $it (no time / not ready)"; done
log "V9E LAB3 DONE"
tar czf v9e_lab_final.tgz $O && log "packed v9e_lab_final.tgz"
