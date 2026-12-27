# Two-network driver-assistance pipeline on the Jetson Orin Nano: code

Code of the article *An Empirical Study of CPU–GPU Work Partitioning for Low-Latency Dual-Network ADAS on the Jetson Orin Nano* (Rohith Pranay P, Hemathri Goutham Raj R, Ravi Sankar C and Ramanathan R). The logs and the analysis are in [jetson-adas-i2d-data](https://github.com/rhgouthamra/jetson-adas-i2d-data).

TwinLiteNet+ (drivable area, lane lines) and YOLOv8n (objects) run as INT8 TensorRT engines and feed one rule-based decision layer, whose commands go to an STM32F446 over a serial link. Seven designs differ only in CPU threads, GPU overlap and the place of pre- and post-processing.

| Folder | Content |
|---|---|
| `pipeline/` | The perception pipeline. Each `cpu_lanes_*` folder is the exact version that a set of runs used (see `configs/designs.json`); the CUDA kernels (PyCUDA) are in `cpu_lanes_gpu/lanes_pipeline.py` |
| `decision/` | Decision layer, serial protocol and sender; `src/run_adas_lanes_v3.py` is the entry point of every run |
| `firmware/` | Application code of the STM32F446 and the protocol; a host simulation in `hostsim/` |
| `experiments/` | Shell scripts that started the runs on the board |
| `tools/` | Power monitor (INA3221), kernel overlap from Nsight Systems, link probe |
| `configs/` | Designs, decision-layer parameters, platform |
| `docs/` | How the pipeline works, models, reproduction |
| `MANIFEST.csv` | Size, SHA-256 and MD5 of every code file, and whether its MD5 was logged on the board during the runs |

Start with `docs/REPRODUCE.md`. The code files are unchanged copies of the files that ran (only one comment in `experiments/v9f_lab.sh` was reworded), including older options and comments that the article does not use. "Camera" in the code means the replayed video, and `c2d` (capture to decision) is the quantity that the article calls input-arrival-to-decision latency (I2D).

**Not included:** network weights and engines (`docs/MODELS.md`), the test video (third-party material, see the data repository), and the ST and Arm libraries of the firmware project, which STM32CubeMX generates under their own licences.

Licence: MIT (`LICENSE`). Release 1.0.1 is the version that the article cites; the changes since 1.0.0 are in `CHANGELOG.md`.
