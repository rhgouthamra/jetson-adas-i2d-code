"""
control_tx.py -- fixed-rate command transmission, decoupled from perception (Phase 10 timing).

    perception thread (one decision per frame) --put()--> Mailbox --latest--> ControlTx (tx_hz)
                                                                                 |
                                         age = now - t_capture of that decision   v
                                         age <= max_age : send mapped command    AdasLink
                                         age >  max_age : send STOP (speed 0, brake 100)

* The TX loop never waits for perception or for an ACK, so an inference stall cannot stop the
  command stream -- and the command stream cannot hide an inference stall either: a decision older
  than ``max_age_s`` (default 0.25 s, below the STM32's 0.5 s timeout) is replaced by a stop. This
  closes the "heartbeat keeps a frozen pipeline alive" failure found in the Phase 1-5 review.
* ``applied_speed_mps()`` is the speed of the last command actually sent; DecisionLayer uses it as
  its speed estimate until the STM32 reports encoder speed.
"""
from __future__ import annotations

import csv
import threading
import time
from typing import List, Optional

from adas_uart_protocol import format_packet_hex, pack_adas_command
from command_mapper import stop_command, to_command


class Mailbox:
    def __init__(self):
        self._lock = threading.Lock()
        self._item = None

    def put(self, out) -> None:
        with self._lock:
            self._item = out

    def get(self):
        with self._lock:
            return self._item


class ControlTx(threading.Thread):
    def __init__(self, link, mailbox: Mailbox, tx_hz: float = 50.0, max_age_s: float = 0.25,
                 status_every_s: float = 0.5, log_path: Optional[str] = None):
        super().__init__(name="adas-control-tx", daemon=True)
        self.link, self.mailbox = link, mailbox
        self.period, self.max_age_s, self.status_every_s = 1.0 / tx_hz, max_age_s, status_every_s
        self.log_path = log_path
        self.rows: List[list] = []
        self._run = threading.Event()
        self._applied_speed = 0.0
        self.n_stale = 0
        self.n_sent = 0
        self.jitter_ms: List[float] = []

    def applied_speed_mps(self) -> float:
        return self._applied_speed

    def run(self) -> None:
        self._run.set()
        t_next = time.perf_counter()
        t_status = t_next
        while self._run.is_set():
            now = time.perf_counter()
            self.jitter_ms.append((now - t_next) * 1e3)
            out = self.mailbox.get()
            age = (now - out.t_capture) if out is not None else float("inf")
            if out is None or age > self.max_age_s:
                cmd, src = stop_command(), "STALE" if out is not None else "NO_DECISION"
                self.n_stale += 1
                speed_mps = 0.0
            else:
                cmd, src = to_command(out), "DECISION"
                speed_mps = cmd.speed_kmh / 3.6
            pkt = pack_adas_command(cmd)
            ok = self.link.send_packet(pkt)
            if ok:
                self._applied_speed = speed_mps
                self.n_sent += 1
            self.rows.append([f"{now:.6f}", src, f"{age * 1e3:.1f}" if age != float("inf") else "",
                              getattr(out, "frame_idx", "") if out is not None else "",
                              f"{cmd.steering_angle_deg:+.2f}", cmd.brake_percent,
                              f"{cmd.speed_kmh:.3f}", int(cmd.flags), format_packet_hex(pkt), int(ok)])
            if now - t_status >= self.status_every_s:
                self.link.request_status()
                t_status = now
            t_next += self.period
            delay = t_next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = time.perf_counter()        # overran: do not try to catch up in a burst

    def stop(self, stop_for_s: float = 0.3) -> None:
        """Leave the car stopped (not e-stopped: no latch) and end the thread."""
        self._run.clear()
        self.join(timeout=1.0)
        t_end = time.perf_counter() + stop_for_s
        pkt = pack_adas_command(stop_command())
        while time.perf_counter() < t_end:
            self.link.send_packet(pkt)
            time.sleep(self.period)
        if self.log_path:
            with open(self.log_path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t_perf_s", "source", "decision_age_ms", "frame_idx", "steer_deg_right",
                            "brake_pct", "speed_kmh", "flags", "packet_hex", "sent"])
                w.writerows(self.rows)
