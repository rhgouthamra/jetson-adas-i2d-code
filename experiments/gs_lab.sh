#!/bin/bash
# gs_lab.sh (10 Dec 2026): W2-GS (CPU-parallel, GPU-serial) + supporting runs for the ENCODE paper.
# Same flags as sweep4dec.sh / B2: REAL DecisionLayerV6 in its own process, --decision-thread, --port none,
# INT8 engines, full road.mp4; every run logs power rails (20 ms) + tegrastats (100 ms).
# W2-GS = W2 + --gpu-serial from cpu_lanes_gs/lanes_pipeline.py (copy of cpu_lanes_dec + a GPU lock).
#
#   bash gs_lab.sh A     W2-GS @30 FPS x 3 rounds, full video               (~24 min)  Table III column
#   bash gs_lab.sh B     W2-GS @15/45/60 FPS x 1, full video                (~24 min)  Fig. 4 line
#   bash gs_lab.sh C     W2 @30 FPS x 1, full video (same-day control vs B2)  (~8 min)
#   bash gs_lab.sh D     Nsight 10 s window of W2-GS (no GPU overlap check)  (~3 min)
#   bash gs_lab.sh E     build YOLOv8n FP16 engine + W2 @30 with it         (~15 min)  optional
#   bash gs_lab.sh F     W2 @30 with the STM32 on PORT (default /dev/ttyACM0) (~8 min)  needs NUCLEO + firmware
#   bash gs_lab.sh G     decode timing of road.mp4 alone                     (~2 min)
#   bash gs_lab.sh H     S and W1 @30 FPS x 1 with rails + tegrastats        (~16 min)  optional
#   bash gs_lab.sh ACGF  several parts in that order.   Default: ACG
# Finished runs are skipped (resume). At the end: ~/sequential_pipeline/gs_lab.tgz
PARTS=${1:-ACG}
cd $HOME/sequential_pipeline
O=gslab; mkdir -p $O
P=$O/progress.txt
NF=12396
log() { echo "=== $(date +%H:%M:%S) $* ===" | tee -a $P; }

ARGS() {  # ARGS DESIGN TAG FRAMES FPS OUTDIR [YOLO_ENGINE] [PORT]
  local lanes=cpu_lanes_dec extra="" yolo=${6:-./yolov8n_int8_old.engine} port=${7:-none}
  case $1 in
    seq_noroi)   a="--arch serial --serial-noroi";;
    archc_w1)    a="--arch archc --archc-workers 1";;
    archc_w2)    a="--arch archc --archc-workers 2";;
    archc_w2_gs) a="--arch archc --archc-workers 2 --gpu-serial"; lanes=cpu_lanes_gs;;
  esac
  echo "$HOME/path_v2/src/run_adas_lanes_v3.py --path-layer obstacle --traffic-side right --centerline-geometry 0.31,0.512 --lanes-dir $lanes --port $port --camera-profile road_mp4 --pitch -9.11 --mount-height 0.291 --lane-width 0.46 --v-max 0.30 --decision-process --decision-log $5/${2}_decisions.csv --control-log $5/${2}_control.csv -- $a --decision-thread --camera-fps $4 --max-frames $3 --baseline-dir . --harness-dir ./dvsr_experiment --twin-engine ./twinlite_384x640_int8.engine --yolo-engine $yolo --video ./road.mp4 --out $5 --tag $2 --quiet"
}

RUN() {  # RUN DESIGN TAG FRAMES FPS [YOLO_ENGINE] [PORT]
  if [ -f $O/${2}_summary.json ]; then log "skip $2 (done)"; return; fi
  log "$2  ($3 frames @ $4 FPS)"
  $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $O/${2}_rails.csv > /dev/null 2>&1 & RM=$!
  tegrastats --interval 100 --logfile $O/${2}_tegrastats.txt > /dev/null 2>&1 & TG=$!
  echo "$(ARGS $1 $2 $3 $4 $O $5 $6)" > $O/${2}_cmd.txt
  $HOME/jrun.sh python3 $(ARGS $1 $2 $3 $4 $O $5 $6) > $O/${2}_console.txt 2>&1
  kill $RM $TG 2>/dev/null; wait $RM $TG 2>/dev/null; tegrastats --stop 2>/dev/null
  grep -E "GPU serial|decisions in|ACK|tx=|Traceback|Error" $O/${2}_console.txt | tail -4 | tee -a $P
  [ -f $O/${2}_summary.json ] && log "ok $2" || log "!! FAILED $2 (see $O/${2}_console.txt)"
  sleep 15
}

# environment snapshot (power mode, clocks, code versions)
{ date; sudo -n nvpmodel -q 2>&1; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq;
  cat /sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/cur_freq 2>/dev/null;
  md5sum cpu_lanes_dec/lanes_pipeline.py cpu_lanes_gs/lanes_pipeline.py $HOME/path_v2/src/run_adas_lanes_v3.py \
         $HOME/path_v2/src/decision_process.py bench_all/rail_monitor.py; echo "PARTS $PARTS"; } > $O/env_$(date +%H%M).txt 2>&1
cat $O/env_*.txt | grep -E "lanes_pipeline|NV Power|MAXN" | tail -4

if [[ $PARTS == *A* ]]; then
  log "PART A: W2-GS @30 FPS x 3, full video"
  for r in 1 2 3; do RUN archc_w2_gs gs_archc_w2_gs_f30_r$r $NF 30; done
fi
if [[ $PARTS == *B* ]]; then
  log "PART B: W2-GS @15/45/60 FPS, full video"
  for f in 45 60 15; do RUN archc_w2_gs gs_archc_w2_gs_f${f}_r1 $NF $f; done
fi
if [[ $PARTS == *C* ]]; then
  log "PART C: W2 control @30 FPS, full video"
  RUN archc_w2 gs_archc_w2_f30_r1 $NF 30
fi
if [[ $PARTS == *D* ]]; then
  log "PART D: Nsight W2-GS (10 s window)"
  N=$O/nsys; mkdir -p $N; T=nsys_archc_w2_gs
  nsys profile -t cuda,nvtx,osrt --delay 25 --duration 10 --kill none -o $N/$T --force-overwrite true \
    $HOME/jrun.sh python3 $(ARGS archc_w2_gs $T 1500 30 $N) > $N/${T}_console.txt 2>&1
  while pgrep -f -- "--tag $T " > /dev/null; do sleep 1; done
  rm -f $N/$T.sqlite
  nsys export --type sqlite --output $N/$T.sqlite $N/$T.nsys-rep >> $N/${T}_console.txt 2>&1
  [ -s $N/$T.sqlite ] && log "ok $T.sqlite" || log "!! no trace $T"
  $HOME/jrun.sh python3 cpu_lanes/nsys_gpu_overlap.py $N > $N/nsys_gpu_overlap.txt 2>&1; tail -5 $N/nsys_gpu_overlap.txt
  sleep 15
fi
if [[ $PARTS == *E* ]]; then
  log "PART E: YOLOv8n FP16 engine + W2 @30"
  if [ ! -f yolov8n_fp16.engine ]; then
    /usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --fp16 --saveEngine=yolov8n_fp16.engine > $O/trtexec_fp16.txt 2>&1 \
      && log "built yolov8n_fp16.engine" || log "!! trtexec failed (see $O/trtexec_fp16.txt)"
  fi
  [ -f yolov8n_fp16.engine ] && RUN archc_w2 gs_archc_w2_yolofp16_f30_r1 $NF 30 ./yolov8n_fp16.engine
fi
if [[ $PARTS == *F* ]]; then
  PORT=${PORT:-/dev/ttyACM0}
  log "PART F: W2 @30 with the STM32 on $PORT"
  if [ -e $PORT ]; then RUN archc_w2 gs_archc_w2_stm32_f30_r1 $NF 30 ./yolov8n_int8_old.engine $PORT
  else log "!! $PORT not found: STM32 run skipped"; fi
fi
if [[ $PARTS == *H* ]]; then
  log "PART H: S and W1 @30 FPS x 1, full video (same-session power + per-core load for all four designs)"
  RUN seq_noroi gs_seq_noroi_f30_r1 $NF 30
  RUN archc_w1 gs_archc_w1_f30_r1 $NF 30
fi
if [[ $PARTS == *G* ]]; then
  log "PART G: decode timing of road.mp4"
  $HOME/jrun.sh python3 decode_timing.py ./road.mp4 $O/decode_timing.csv | tee -a $P
fi
log "ALL DONE ($PARTS)"
tar czf gs_lab.tgz $O && log "packed ~/sequential_pipeline/gs_lab.tgz ($(du -h gs_lab.tgz | cut -f1))"
