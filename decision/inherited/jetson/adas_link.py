"""
adas_link.py -- robust serial link to the STM32 (Phase 8: sender, ACK parser, health, reconnect).

Design goals (from the Phase 1-5 report and its gap review):
  * A USB disconnect must not crash the ADAS process: the link reopens by itself (seen in Phase 5).
  * Never block the control loop waiting for an ACK: a reader thread parses everything the STM32
    sends (ACK/NACK, STATUS, and -- until it is removed from the firmware -- the legacy 0xD0 frame).
  * Stable port naming: prefer /dev/serial/by-id/*STLink*/*STM32* so re-enumeration as ttyACM1 is
    harmless; fall back to /dev/ttyACM0. On Windows pass --port COMx.
  * Health counters and ACK round-trip times for the verification record.

The 9-byte frame, CRC and ACK format come from adas_uart_protocol.py (unchanged, CRC ref ...C2).
"""
from __future__ import annotations

import glob
import os
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import serial

from adas_uart_protocol import ACK_LEN, START_BYTE, crc8

STATUS_START = 0xAB
STATUS_LEN = 16
LEGACY_D0 = 0xD0          # temporary Phase-7 diagnostic frame, 9 bytes, CRC over 1..7
LEGACY_D0_LEN = 9
CMD_REQUEST_STATUS = 0x13
STATE_NAMES = {0: "BOOT_SAFE", 1: "ACTIVE", 2: "COMMS_FAILSAFE", 3: "ESTOP_LATCHED"}


@dataclass
class StmStatus:
    t_rx: float
    state: str
    steer_rx_deg: float
    brake_rx: int
    speed_rx_kmh: float
    flags_rx: int
    servo_us: int
    duty_l: int
    duty_r: int
    bits: int
    crc_errors: int
    rx_age_ms: int

    @property
    def motor_brake(self) -> bool:
        return bool(self.bits & 0x01)

    @property
    def aeb_override(self) -> bool:
        return bool(self.bits & 0x02)

    @property
    def config_fault(self) -> bool:
        """BITS.5: the STM32 found a clock/timer set-up it was not written for and refused to start PWM."""
        return bool(self.bits & 0x20)


def parse_status(b: bytes, t_rx: float) -> StmStatus:
    steer, = struct.unpack(">h", b[2:4])
    speed, = struct.unpack(">H", b[5:7])
    servo, = struct.unpack(">H", b[8:10])
    return StmStatus(t_rx, STATE_NAMES.get(b[1], f"?{b[1]}"), steer / 10.0, b[4], speed / 100.0,
                     b[7], servo, b[10], b[11], b[12], b[13], b[14] * 10)


def find_port() -> Optional[str]:
    """Prefer the persistent by-id name of the ST-LINK VCP."""
    for pat in ("/dev/serial/by-id/*STLink*", "/dev/serial/by-id/*STM32*", "/dev/serial/by-id/*ST-LINK*"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    for p in ("/dev/ttyACM0", "/dev/ttyACM1"):
        if os.path.exists(p):
            return p
    return None


class AdasLink:
    """Thread-safe link. send() never waits for an ACK; the reader thread accounts for replies."""

    def __init__(self, port: str = "auto", baud: int = 115200, on_status: Optional[Callable] = None,
                 reopen_s: float = 0.5, verbose: bool = True):
        self.port_arg, self.baud, self.reopen_s = port, baud, reopen_s
        self.on_status, self.verbose = on_status, verbose
        self.ser: Optional[serial.Serial] = None
        self.port: Optional[str] = None
        self._lock = threading.Lock()
        self._run = False
        self._thread: Optional[threading.Thread] = None
        self._buf = bytearray()
        self._last_send: Dict[int, float] = {}
        self.stats = {"tx": 0, "tx_fail": 0, "ack": 0, "nack": 0, "status": 0, "legacy_d0": 0,
                      "junk_bytes": 0, "opens": 0, "disconnects": 0}
        self.rtt_ms: List[float] = []
        self.nack_log: List[tuple] = []
        self.last_status: Optional[StmStatus] = None

    # -- connection management ---------------------------------------------------------------
    @property
    def connected(self) -> bool:
        s = self.ser
        return s is not None and s.is_open

    def _open(self) -> bool:
        port = find_port() if self.port_arg == "auto" else self.port_arg
        if not port:
            return False
        try:
            s = serial.Serial(port, self.baud, bytesize=8, parity="N", stopbits=1, timeout=0.02,
                              write_timeout=0.05, xonxoff=False, rtscts=False, dsrdtr=False)
            time.sleep(0.05)
            s.reset_input_buffer()
        except (serial.SerialException, OSError):
            return False
        with self._lock:
            self.ser, self.port = s, port
            self._buf.clear()
        self.stats["opens"] += 1
        if self.verbose:
            print(f"[link] opened {port} @ {self.baud}", flush=True)
        return True

    def _drop(self, why: str) -> None:
        with self._lock:
            s, self.ser = self.ser, None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
            self.stats["disconnects"] += 1
            if self.verbose:
                print(f"[link] disconnected ({why}); will retry", flush=True)

    def start(self) -> "AdasLink":
        self._run = True
        self._thread = threading.Thread(target=self._reader, name="adas-link-rx", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._run = False
        if self._thread:
            self._thread.join(timeout=1.0)
        self._drop("closed")

    def wait_connected(self, timeout_s: float) -> bool:
        t_end = time.perf_counter() + timeout_s
        while time.perf_counter() < t_end:
            if self.connected:
                return True
            time.sleep(0.02)
        return self.connected

    # -- TX ----------------------------------------------------------------------------------
    def send_packet(self, pkt: bytes) -> bool:
        s = self.ser
        if s is None:
            self.stats["tx_fail"] += 1
            return False
        try:
            s.write(pkt)
        except (serial.SerialException, serial.SerialTimeoutException, OSError) as e:
            self.stats["tx_fail"] += 1
            self._drop(f"write: {e.__class__.__name__}")
            return False
        self._last_send[pkt[1]] = time.perf_counter()
        self.stats["tx"] += 1
        return True

    def request_status(self) -> bool:
        payload = bytes([CMD_REQUEST_STATUS, 0, 0, 0, 0, 0, 0])
        return self.send_packet(bytes([START_BYTE]) + payload + bytes([crc8(payload)]))

    # -- RX ----------------------------------------------------------------------------------
    def _reader(self) -> None:
        while self._run:
            s = self.ser
            if s is None:
                if not self._open():
                    time.sleep(self.reopen_s)
                continue
            try:
                chunk = s.read(64)
            except (serial.SerialException, OSError) as e:
                self._drop(f"read: {e.__class__.__name__}")
                continue
            if chunk:
                self._buf += chunk
                self._parse(time.perf_counter())

    def _parse(self, now: float) -> None:
        b = self._buf
        while b:
            h = b[0]
            if h == START_BYTE:
                if len(b) < ACK_LEN:
                    return
                if crc8(bytes(b[1:3])) == b[3] and b[1] in (0x06, 0x15):
                    cmd = b[2]
                    if b[1] == 0x06:
                        self.stats["ack"] += 1
                        t = self._last_send.get(cmd)
                        if t is not None:
                            self.rtt_ms.append((now - t) * 1e3)
                            if len(self.rtt_ms) > 200000:
                                del self.rtt_ms[:100000]
                    else:
                        self.stats["nack"] += 1
                        self.nack_log.append((now, cmd))
                    del b[:ACK_LEN]
                    continue
            elif h == STATUS_START:
                if len(b) < STATUS_LEN:
                    return
                if crc8(bytes(b[1:15])) == b[15]:
                    st = parse_status(bytes(b[:STATUS_LEN]), now)
                    self.last_status = st
                    self.stats["status"] += 1
                    if self.on_status:
                        self.on_status(st)
                    del b[:STATUS_LEN]
                    continue
            elif h == LEGACY_D0:
                if len(b) < LEGACY_D0_LEN:
                    return
                if crc8(bytes(b[1:8])) == b[8]:
                    self.stats["legacy_d0"] += 1
                    del b[:LEGACY_D0_LEN]
                    continue
            del b[0]                     # not a valid frame start: resynchronise byte by byte
            self.stats["junk_bytes"] += 1

    # -- reporting ---------------------------------------------------------------------------
    def summary(self) -> str:
        r = sorted(self.rtt_ms)

        def q(p):
            return r[min(len(r) - 1, int(p * (len(r) - 1)))] if r else float("nan")
        s = self.stats
        return (f"tx={s['tx']} tx_fail={s['tx_fail']} ack={s['ack']} nack={s['nack']} "
                f"status={s['status']} legacy_d0={s['legacy_d0']} junk={s['junk_bytes']} "
                f"opens={s['opens']} disconnects={s['disconnects']} | ACK RTT ms "
                f"p50={q(0.5):.2f} p95={q(0.95):.2f} p99={q(0.99):.2f} max={r[-1] if r else float('nan'):.2f}")
