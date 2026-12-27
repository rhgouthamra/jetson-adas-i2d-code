# Networks and engines

| File | Bytes | SHA-256 | MD5 |
|---|---|---|---|
| `twinlite_384x640_int8.engine` (used) | 2,634,380 | `8068982993b42f87234cb4a59d7884f813b3f5d922072665f4f83a938e06d6d0` | `374e98b0a6bc99ec1eefe6dda61d43a6` |
| `yolov8n_int8_old.engine` (used) | 5,328,308 | `eab46f852e8e4d7a7d6d3478271b3ab0c2043b540518cb172ef4dda7e4f685c1` | `a4e068066b0ad8aaab5c06bfbf6d8914` |
| `medium.pth`, TwinLiteNet+ Medium checkpoint | 2,054,463 | `04a7959946f687482256d1a499ee4e0ab5d523e9c1760be41e7e797dc65066ff` | |
| `twinlite_medium_384x640.onnx` | | `96991f0c9d96b5d80c4c531c45f686d0e18cdf3bf2af26c87d140d368c957300` | |
| `yolov8n.pt`, Ultralytics YOLOv8n checkpoint | 6,549,796 | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` | |
| `yolov8n.onnx` | 12,721,115 | `3ae39ee436ec0bdadd18c483afd25ebc865bec51259afc5ca0febdd15163d2b6` | |
| `yolov8n.cache`, INT8 calibration cache | 13,668 | `48e3e952ab2045fbd1551dca2b8c74817e514a93ef00ee2e6002728453f886d8` | |

* The MD5 of both engines was logged on the board during the runs (11 December 2026) and equals the values above. All designs use the same two files.
* The weights and engines are not redistributed. TwinLiteNet+ comes from its authors; YOLOv8n comes from Ultralytics (AGPL-3.0).
* **Origin of the engines.** Both INT8 engines were built natively on the Jetson Orin Nano 8 GB with TensorRT 10.3.0 before the benchmarks (files from 4 and 5 August 2026). The device data stored in the two files (8 SMs, 164 KiB shared memory per SM, 128-bit memory bus, 1,020 MHz) are those of the board (`raw/trtexec` in the data repository). TensorRT nevertheless prints its warning about plan files "across different models of devices" once per INT8 engine; an engine built on the board on 10 December does not cause it. The reason was not identified. Rebuilt engines can have slightly different inference times.
* **Build logs and calibration.** TwinLiteNet+ was calibrated on BDD100K training images and YOLOv8n on COCO validation images. The build logs of the two INT8 engines were not kept, and lists of the calibration images are not included.
* The accuracy of the INT8 engines was not measured against ground truth.
