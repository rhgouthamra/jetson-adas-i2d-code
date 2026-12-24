#!/bin/bash
# exp_run.sh VARIANT TAG FRAMES FPS OUTDIR [VIDEO]
# One run of one VARIANT. The base is exactly realdec_fps.sh / lab27 realdec.sh (real DecisionLayerV6 in its own
# process, --decision-thread, same engines, same flags); each variant changes ONE thing:
#   seq        S  : --arch serial --serial-noroi                         (reference)
#   w1         W1 : --arch archc --archc-workers 1                        (same frame, one thread)
#   w2_nopin   W2 with --no-pin                                           (two lanes, OS places the threads)
#   w2_shared  W2 with both lanes pinned to the SAME cores 1,2            (two lanes, no core of their own)
#   w2_decin   W2 without --decision-process                             (decision inside the perception process)
#   w2         W2 : --arch archc --archc-workers 2                        (ours, as in lab27)
#   w2_bgcpu   W2 (exp_section.sh starts 2 busy CPU processes around it)  (interference)
#   w2_nopin_bgcpu  W2 with --no-pin, same 2 busy CPU processes            (does pinning help under load?)
#   w2_standin W2 run by lanes_pipeline.py alone, 7.3 ms decision stand-in (13 Oct protocol, no decision layer)
#   w2_stm32   W2 with --port $PORT instead of --port none               (real serial link to the STM32)
# v2 (4 Dec evening): every run also logs the power rails (bench_all/rail_monitor.py, 20 ms, unpinned as in lab27
# pwns.sh -> TAG_rails.csv/.json) and tegrastats (500 ms -> TAG_tegrastats.txt). RAILS=0 turns both off.
# On 27 Nov the rail monitor changed W2 latency by < 0.2 ms (power27 vs realdec), so runs stay comparable with B2.
V=$1; TAG=$2; N=$3; FPS=$4; OUT=$5; VIDEO=${6:-./road.mp4}
cd $HOME/sequential_pipeline && mkdir -p $OUT
W2="--arch archc --archc-workers 2"
DECPROC="--decision-process"; PORT_ARG="--port none"; LANES_ONLY=0
case $V in
  seq)        arch="--arch serial --serial-noroi";;
  w1)         arch="--arch archc --archc-workers 1";;
  w2|w2_bgcpu) arch="$W2";;
  w2_nopin|w2_nopin_bgcpu) arch="$W2 --no-pin";;
  w2_shared)  arch="$W2 --seg-cores 1,2 --det-cores 1,2";;
  w2_decin)   arch="$W2"; DECPROC="";;
  w2_standin) arch="$W2"; LANES_ONLY=1;;
  w2_stm32)   arch="$W2"; [ -z "$PORT" ] && { echo "w2_stm32 needs PORT=/dev/ttyXXX"; exit 2; }; PORT_ARG="--port $PORT";;
  *) echo "unknown variant $V"; exit 2;;
esac
COMMON="--decision-thread --camera-fps $FPS --max-frames $N --baseline-dir . --harness-dir ./dvsr_experiment \
--twin-engine ./twinlite_384x640_int8.engine --yolo-engine ./yolov8n_int8_old.engine --video $VIDEO \
--out $OUT --tag $TAG --quiet"
if [ $LANES_ONLY = 1 ]; then
  CMD="python3 cpu_lanes_dec/lanes_pipeline.py $arch $COMMON"
else
  CMD="python3 $HOME/path_v2/src/run_adas_lanes_v3.py --path-layer obstacle --traffic-side right \
--centerline-geometry 0.31,0.512 --lanes-dir cpu_lanes_dec $PORT_ARG --camera-profile road_mp4 --pitch -9.11 \
--mount-height 0.291 --lane-width 0.46 --v-max 0.30 $DECPROC --decision-log $OUT/${TAG}_decisions.csv \
--control-log $OUT/${TAG}_control.csv -- $arch $COMMON"
fi
echo "$CMD" > $OUT/${TAG}_cmd.txt
RM=""; TG=""
if [ "${RAILS:-1}" = 1 ]; then          # power logging: started before the run, stopped after it
  [ -f bench_all/rail_monitor.py ] && { $HOME/jrun.sh python3 bench_all/rail_monitor.py --core -1 \
      --out $OUT/${TAG}_rails.csv > /dev/null 2>&1 & RM=$!; }
  command -v tegrastats > /dev/null && { tegrastats --interval 500 --logfile $OUT/${TAG}_tegrastats.txt \
      > /dev/null 2>&1 & TG=$!; }
  sleep 1
fi
date +%s.%N > $OUT/${TAG}_t_start.txt
$HOME/jrun.sh $CMD > $OUT/${TAG}_console.txt 2>&1
RC=$?
date +%s.%N > $OUT/${TAG}_t_end.txt
[ -n "$RM$TG" ] && { kill $RM $TG 2> /dev/null; wait $RM $TG 2> /dev/null; }
exit $RC                                 # the run's own exit code, not the stopped loggers'
