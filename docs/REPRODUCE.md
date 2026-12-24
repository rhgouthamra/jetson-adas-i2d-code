# Repeating the experiments

1. Board: Jetson Orin Nano developer kit, 8 GB, with the software of `configs/platform.json`. Set the power mode with `nvpmodel` and fix the clocks with `jetson_clocks`.
2. Get the weights (`docs/MODELS.md`), export them to ONNX and build INT8 engines with `trtexec` (inputs 1x3x384x640 and 1x3x640x640).
3. Folders on the board, as the scripts in `experiments/` expect them: `~/sequential_pipeline/` with the content of `pipeline/`, the engines and the video; `~/path_v2/` with `src/` and `inherited/` from `decision/`.
4. Video: record or choose your own street video. The video of the article is third-party material; its address and the frame numbers are in the data repository.
5. One run, for example W2-GPU, from `~/sequential_pipeline/`:

```
python3 ~/path_v2/src/run_adas_lanes_v3.py --path-layer obstacle --traffic-side right --centerline-geometry 0.31,0.512 \
  --lanes-dir cpu_lanes_gpu --port none --camera-profile road_mp4 --pitch -9.11 --mount-height 0.291 --lane-width 0.46 --v-max 0.30 \
  --decision-process --decision-log out/run_decisions.csv --control-log out/run_control.csv -- \
  --arch archc --archc-workers 2 --gpu-prepost --decision-thread --camera-fps 30 --max-frames 12396 --baseline-dir . --harness-dir ./dvsr_experiment \
  --twin-engine ./twinlite_384x640_int8.engine --yolo-engine ./yolov8n_int8_old.engine --video ./road.mp4 --out out --tag run --quiet
```

The other designs: `configs/designs.json`. With a controller, `--port none` becomes the serial device. Power: start `tools/rail_monitor.py` before the run.

6. Put the logs into the folder structure of the data repository and run its `analysis/i2d_analysis.py`.

Firmware: create a project for the NUCLEO-F446RE in STM32CubeMX with the settings in `firmware/reference/cubemx_equivalent_init.c` (USART2 with DMA, TIM1, TIM2, FreeRTOS), add `Core/Inc/adas_app.h`, `Core/Src/adas_app.c` and `Core/Src/adas_rtos.c`, and flash it.
