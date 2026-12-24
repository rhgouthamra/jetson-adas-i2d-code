#!/bin/bash
# thermal_log.sh OUT.csv : every second, epoch time + every thermal zone (degC) + GPU and CPU0 clock (MHz).
# Plain sysfs reads, no root needed. Stopped by exp_section.sh (kill).
OUT=$1
Z=$(ls -d /sys/class/thermal/thermal_zone* 2>/dev/null)
GF=$(ls /sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/cur_freq 2>/dev/null | head -1)
CF=/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq
h="epoch"; for z in $Z; do h="$h,$(cat $z/type)"; done; echo "$h,gpu_mhz,cpu0_mhz" > $OUT
while true; do
  l="$(date +%s.%N)"
  for z in $Z; do l="$l,$(awk '{printf "%.1f", $1/1000}' $z/temp 2>/dev/null)"; done
  g=""; [ -n "$GF" ] && g=$(awk '{printf "%.0f", $1/1e6}' $GF)
  echo "$l,$g,$(awk '{printf "%.0f", $1/1e3}' $CF)" >> $OUT
  sleep 1
done
