#!/bin/bash
# v9f_lab.sh (11 Dec 2026): strengthening runs for paper v9f. Same runner, flags, decision process, rails (20 ms) and
# tegrastats (100 ms) as v9e_lab3.sh. Output ~/sequential_pipeline/v9flab, packed to v9f_lab_final.tgz.
# Items run in the order of v9f_order.txt (re-read before every item), each only if it can finish before DEADLINE.
# Block 1 (MAXN SUPER) items run only while P15W_GO does NOT exist; block 2 (15 W) items only once it exists
# (P15W_GO is created after the power mode has been switched with sudo from the laptop).
#   I0   60 s idle rails (MAXN SUPER)                                  I1   60 s idle rails + clocks (15 W)
#   G2/G3  W2-GS-GPU @30 r2/r3          F2/F3  W2-GPU-FP16 @30 r2/r3   Z2/Z3  W2-GPU gc.freeze+RSS @30 r2/r3
#   M1   W2-GPU @30 with --rss-log only (memory baseline, no freeze)
#   CG   trtexec on both INT8 engines with and without --useCudaGraph
#   FS2/FS3  S-GPU-FP16 @30 r2/r3
#   P1..P4  S, W2, S-GPU, W2-GPU @30 at 15 W (tag suffix _p15w)
cd $HOME/sequential_pipeline
O=v9flab; mkdir -p $O; P=$O/progress.txt; NF=12396
DEADLINE=$(date -d "${DEADLINE_HM:-13:05}" +%s)
log() { echo "=== $(date +%H:%M:%S) $* ===" | tee -a $P; }
ARGS() {  # ARGS DESIGN TAG FRAMES FPS YOLO_ENGINE OUTDIR EXTRA
  local lanes=cpu_lanes_gpu port=none
  case ${1%_p15w} in
    seq_noroi)        a="--arch serial --serial-noroi"; lanes=cpu_lanes_dec;;
    archc_w2)         a="--arch archc --archc-workers 2"; lanes=cpu_lanes_dec;;
    seq_gpu)          a="--arch serial --serial-noroi --gpu-prepost";;
    archc_w2_gpu)     a="--arch archc --archc-workers 2 --gpu-prepost";;
    archc_w2_gs_gpu)  a="--arch archc --archc-workers 2 --gpu-prepost --gpu-serial"; lanes=cpu_lanes_gpu2;;
    archc_w2_gpu_gcf) a="--arch archc --archc-workers 2 --gpu-prepost --gc-freeze --rss-log"; lanes=cpu_lanes_gpu2;;
    archc_w2_gpu_rss) a="--arch archc --archc-workers 2 --gpu-prepost --rss-log"; lanes=cpu_lanes_gpu2;;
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
  grep -E "cpu_lanes_gpu|GPU serial|gc|RSS|decisions in|Traceback|Error" $O/${2}_console.txt | tail -5 | tee -a $P
  [ -f $O/${2}_summary.json ] && log "ok $2" || { log "!! FAILED $2"; return 1; }
  sleep 15
}
CLOCKS() {  # power mode and clocks into $O/env_<name>.txt
  { date; nvpmodel -q 2>&1 | head -3
    for c in 0 5; do echo "cpu$c cur $(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq) max $(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_max_freq)"; done
    for f in /sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/{cur_freq,max_freq}; do echo "$f $(cat $f 2>/dev/null)"; done
    cat /sys/devices/system/cpu/online; } > $O/env_$1.txt 2>&1
  tail -6 $O/env_$1.txt | tee -a $P
}
IDLE() {  # IDLE NAME: 20 s settle, 60 s rails
  log "idle $1"; sleep 20; CLOCKS $1
  $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $O/idle_$1_rails.csv > /dev/null 2>&1 & RM=$!
  sleep 60; kill $RM; wait $RM 2>/dev/null
  $HOME/jrun.sh python3 -c "import numpy as n; a=n.genfromtxt('$O/idle_$1_rails.csv',delimiter=',',names=True); print('idle $1 VDD_IN %.2f W, %.3f V, %.3f A (n=%d)'%(a['VDD_IN_W'].mean(),a['VDD_IN_V'].mean(),a['VDD_IN_A'].mean(),len(a)))" | tee -a $P
}
CUDAGRAPH() {
  local TRT=/usr/src/tensorrt/bin/trtexec
  for e in twinlite_384x640_int8 yolov8n_int8_old; do
    for g in nograph graph; do
      log "trtexec $e $g"
      $HOME/jrun.sh $TRT --loadEngine=./$e.engine --warmUp=500 --iterations=1000 --duration=0 \
        $([ $g == graph ] && echo --useCudaGraph) > $O/trtexec_${e}_${g}.txt 2>&1
      grep -E "Enqueue Time|GPU Compute Time|Throughput" $O/trtexec_${e}_${g}.txt | head -3 | tee -a $P
      sleep 5
    done
  done
}
EST() { case $1 in I0|I1) echo 2;; CG) echo 6;; *) echo 8;; esac; }
BLOCK2() { case $1 in I1|P1|P2|P3|P4) return 0;; *) return 1;; esac; }
FP16=./yolov8n_fp16.engine
DO() { case $1 in
  I0) IDLE maxn;;
  I1) IDLE p15w;;
  G2) RUN archc_w2_gs_gpu gs_archc_w2_gs_gpu_f30_r2 $NF 30;;
  G3) RUN archc_w2_gs_gpu gs_archc_w2_gs_gpu_f30_r3 $NF 30;;
  F2) RUN archc_w2_gpu gs_archc_w2_gpu_fp16_f30_r2 $NF 30 $FP16;;
  F3) RUN archc_w2_gpu gs_archc_w2_gpu_fp16_f30_r3 $NF 30 $FP16;;
  Z2) RUN archc_w2_gpu_gcf gs_archc_w2_gpu_gcf_f30_r2 $NF 30;;
  Z3) RUN archc_w2_gpu_gcf gs_archc_w2_gpu_gcf_f30_r3 $NF 30;;
  M1) RUN archc_w2_gpu_rss gs_archc_w2_gpu_rss_f30_r1 $NF 30;;
  CG) CUDAGRAPH;;
  FS2) RUN seq_gpu gs_seq_gpu_fp16_f30_r2 $NF 30 $FP16;;
  FS3) RUN seq_gpu gs_seq_gpu_fp16_f30_r3 $NF 30 $FP16;;
  P1) RUN seq_noroi_p15w gs_seq_noroi_p15w_f30_r1 $NF 30;;
  P2) RUN archc_w2_p15w gs_archc_w2_p15w_f30_r1 $NF 30;;
  P3) RUN seq_gpu_p15w gs_seq_gpu_p15w_f30_r1 $NF 30;;
  P4) RUN archc_w2_gpu_p15w gs_archc_w2_gpu_p15w_f30_r1 $NF 30;;
esac; }

{ date; md5sum v9f_lab.sh cpu_lanes_dec/lanes_pipeline.py cpu_lanes_gpu/lanes_pipeline.py cpu_lanes_gpu2/lanes_pipeline.py \
  $HOME/path_v2/src/run_adas_lanes_v3.py $HOME/path_v2/src/decision_process.py *.engine; cat v9f_order.txt; } > $O/env_start_$(date +%H%M).txt 2>&1
log "V9F LAB start (deadline $(date -d @$DEADLINE +%H:%M))"
while true; do
  next=""
  for it in $(cat v9f_order.txt 2>/dev/null); do
    [ -f $O/done_$it ] && continue
    if BLOCK2 $it; then [ -f P15W_GO ] || continue; else [ -f P15W_GO ] && continue; fi
    (( $(date +%s) + $(EST $it) * 60 > DEADLINE )) && continue
    next=$it; break
  done
  if [ -z "$next" ]; then          # nothing runnable now: wait for the 15 W switch while block 2 can still finish
    if [ ! -f P15W_GO ] && [ ! -f $O/done_P1 ] && (( $(date +%s) + 34 * 60 <= DEADLINE )); then sleep 20; continue; fi
    break
  fi
  log ">> item $next (est $(EST $next) min)"
  DO $next; touch $O/done_$next
done
for it in $(cat v9f_order.txt); do [ -f $O/done_$it ] || log "not run: $it"; done
log "V9F LAB DONE"
tar czf v9f_lab_final.tgz $O && log "packed v9f_lab_final.tgz"
