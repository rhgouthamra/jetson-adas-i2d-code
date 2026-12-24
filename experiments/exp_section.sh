#!/bin/bash
# exp_section.sh EXP [ROUNDS] [FRAMES] [FPS]
#   EXP    B2 ablation ladder | B3 CPU interference | B4 long run + temperature | B5 integration ladder | B6 videos
#   ROUNDS default 3 (B4: back-to-back full-video runs, default 4 = about 28 min)
#   FRAMES full (default: every frame of the video) or a number
#   FPS    camera rate, default 30
# Optional environment: VARIANTS="w2 w2_nopin" (override the list), PORT=/dev/ttyACM0 (B5 adds the w2_stm32 rung),
#   VIDEOS="road.mp4 night.mp4" (B6; files in ~/sequential_pipeline).
# Results: ~/sequential_pipeline/exp/EXP/  (EXP_VARIANT_rN_* ; B6: B6_w2_VIDEOSTEM_rN_*), then the file DONE.
# The variant order is rotated every round (as in pwns.sh) so no variant always runs first or on a hot board.
# v2 (4 Dec evening): 60 s idle power baseline at the start of every section (exp/EXP/idle_rails.csv; RAILS=0 skips
# it); every run logs rails + tegrastats (see exp_run.sh); B3 adds w2_nopin_bgcpu (W2 unpinned under the same load).
E=$1; R=${2:-3}; FR=${3:-full}; F=${4:-30}
case $E in
  B2) VARS=${VARIANTS:-"seq w1 w2_nopin w2_shared w2_decin w2"};;
  B3) VARS=${VARIANTS:-"w2 w2_bgcpu w2_nopin_bgcpu"};;
  B4) VARS="w2"; R=${2:-4};;
  B5) VARS=${VARIANTS:-"w2_standin w2"}; [ -n "$PORT" ] && VARS="$VARS w2_stm32";;
  B6) VARS="w2";;
  *) echo "unknown experiment $E (B2..B6)"; exit 2;;
esac
VIDEOS=${VIDEOS:-road.mp4}; [ $E != B6 ] && VIDEOS=road.mp4
OUT=exp/$E; W=$HOME/sequential_pipeline/$OUT; mkdir -p $W; rm -f $W/DONE
cd $HOME/sequential_pipeline
nframes() {  # frames of a video (FRAMES=full) or FRAMES
  if [ "$FR" = full ]; then $HOME/jrun.sh python3 -c "import cv2,sys;print(int(cv2.VideoCapture(sys.argv[1]).get(7)))" "$1"
  else echo $FR; fi
}
bg_start() {  # two busy CPU processes, not pinned (stands for other software on the board)
  if command -v stress-ng > /dev/null; then stress-ng --cpu 2 --timeout 0 > /dev/null 2>&1 & BG="$!"; BGT=stress-ng
  else yes > /dev/null & B1=$!; yes > /dev/null & BG="$B1 $!"; BGT="2x yes"; fi
  echo "background load: $BGT (pids $BG)"
}
bg_stop() { kill $BG 2> /dev/null; pkill -f "stress-ng --cpu 2" 2> /dev/null; wait 2> /dev/null; }
{ date; nvpmodel -q 2>/dev/null | head -2; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq
  md5sum cpu_lanes_dec/lanes_pipeline.py $HOME/path_v2/src/run_adas_lanes_v3.py $HOME/path_v2/src/decision_process.py \
         bench_all/rail_monitor.py
  echo "EXP $E ROUNDS $R FRAMES $FR FPS $F VARIANTS [$VARS] VIDEOS [$VIDEOS] PORT [$PORT]"; } > $W/env.txt 2>&1
echo "start $(date)  $E  rounds $R  frames $FR  camera $F FPS  variants [$VARS]"
[ $E = B4 ] && { setsid $HOME/thermal_log.sh $W/thermal.csv > /dev/null 2>&1 & TL=$!; }
if [ "${RAILS:-1}" = 1 ] && [ -f bench_all/rail_monitor.py ]; then   # idle power, nothing else running
  echo "$(date +%T) idle power baseline, 60 s"
  $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 --out $OUT/idle_rails.csv > /dev/null 2>&1 & RM=$!
  sleep 60; kill $RM 2> /dev/null; wait $RM 2> /dev/null
fi
set -- $VARS; NV=$#
for r in $(seq 1 $R); do
  k=$(( (r - 1) % NV )); order="$(echo $VARS | tr ' ' '\n' | tail -n +$((k + 1)) | tr '\n' ' ')$(echo $VARS | tr ' ' '\n' | head -n $k | tr '\n' ' ')"
  for vid in $VIDEOS; do
    n=$(nframes ./$vid); stem=${vid%.*}
    for v in $order; do
      if [ $E = B6 ]; then tag=${E}_${v}_${stem}_r${r}; else tag=${E}_${v}_r${r}; fi
      if [ -f $W/${tag}_summary.json ]; then echo "$(date +%T) skip $tag (already done)"; continue; fi   # resume
      echo "$(date +%T) round $r/$R  $tag  ($n frames)"
      case $v in *_bgcpu) bg_start; sleep 5;; esac
      $HOME/exp_run.sh $v $tag $n $F $OUT ./$vid
      case $v in *_bgcpu) bg_stop;; esac
      if [ -f $W/${tag}_summary.json ]; then echo "$(date +%T) ok"; else echo "$(date +%T) FAILED"; fi
      grep -E "decisions in|Traceback|Error" $W/${tag}_console.txt | tail -2
      [ $E != B4 ] && sleep 20          # cool-down between runs (B4 runs back to back on purpose)
    done
  done
done
[ -n "$TL" ] && kill $TL 2> /dev/null && pkill -f thermal_log.sh 2> /dev/null
echo "$(date +%T) section done"
touch $W/DONE
