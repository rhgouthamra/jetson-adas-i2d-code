# How the pipeline works

**Replay and frame slot.** A reader thread decodes the video in advance. Frame k is due at t0 + k/F, where F is the input rate. The thread sleeps until then and writes the frame into a slot that holds one frame. The pipeline takes the newest frame. If a newer frame is written before the old one was taken, the old frame is lost and counts as dropped. All latencies start at the scheduled time, so a late wake-up counts as latency.

**Newest result wins.** The perception stage hands its result to the decision stage and goes on with the next frame without waiting. If several results arrive while the decision layer is busy, it takes the newest one; the others count as skipped.

**Four steps per network.** Pre-processing, launch (input copy, engine and output copies are queued on the CUDA stream of the network), wait (the thread blocks until the stream has finished) and post-processing.

**Threads and cores.** `sched_setaffinity` pins every thread (`configs/platform.json`). In the designs with one thread, one worker serves both networks. In the W2 designs each network has its own worker, and the main thread hands the same frame to both. The decision layer is a separate process on core 5.

**GPU lock.** In W2-GS and W2-GS-GPU a lock around the GPU work lets only one network use the GPU at a time.

**GPU pre- and post-processing.** Three CUDA kernels: resize, letterbox and colour conversion with the fixed-point coefficients of OpenCV; argmax of the two masks; selection of the box candidates above the confidence threshold. NMS stays on the CPU. `--gpu-verify N` compares the first N frames with the CPU path.

**Commands.** A sender thread sends the latest command 50 times per second. If its input frame is older than 0.25 s, it sends a stop command instead. The controller stops the motors after 500 ms without a valid command (`firmware/PROTOCOL.md`).
