"""
RC-scale closed-loop simulator for the vehicle control stack.

Pure Python + NumPy + OpenCV. No GPU, no Jetson, no TensorRT, no MetaDrive.

The point of this package is to close the loop: recorded video can show that the
controller produces sensible commands, but only a simulator can show that the
loop is *stable*, because in replay the steering output never changes what the
camera sees next.

Two design commitments make the results meaningful rather than self-referential:

  * Scale. Every parameter is the RC car's, not a full-size vehicle's, so gains
    tuned here have a chance of transferring.
  * Interface. ``perception_sim`` emits ``da_mask``, ``ll_mask`` and detections
    in exactly the format ``control_replay.py`` already consumes, so the same
    control code runs unmodified against the simulator and against the 12,396
    recorded real frames.

The virtual camera also supplies its own exact ground-plane homography, which
is what allows Pure Pursuit to be developed before the physical camera has been
calibrated.
"""

__all__ = ["track", "vehicle", "camera"]
