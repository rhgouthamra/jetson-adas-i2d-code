"""
adas_uart_protocol.py
─────────────────────
Binary protocol for transmitting ADAS control commands
from Jetson Orin Nano to STM32F446RE over UART.

Packet Format (10 bytes, fixed-length):
┌───────┬──────┬─────────┬─────────┬───────┬─────────┬─────────┬───────┬──────┐
│ START │ CMD  │ STEER_H │ STEER_L │ BRAKE │ SPEED_H │ SPEED_L │ FLAGS │ CRC8 │
│ 0xAA  │ 0x10 │  int16  │  int16  │ uint8 │ uint16  │ uint16  │ uint8 │ uint8│
└───────┴──────┴─────────┴─────────┴───────┴─────────┴─────────┴───────┴──────┘
 Byte 0   B1      B2        B3       B4       B5        B6       B7      B8

Fields:
  START   = 0xAA (frame sync)
  CMD     = Command type:
              0x10 = ADAS control update
              0x11 = Emergency stop
              0x12 = Heartbeat / ping
              0x13 = Request status
  STEER   = Steering angle in 0.1° units, signed int16
              Range: -450 to +450 → -45.0° to +45.0°
              Negative = left, Positive = right
  BRAKE   = Brake intensity, uint8
              Range: 0 (no brake) to 100 (full brake)
  SPEED   = Target speed in 0.01 km/h units, uint16
              Range: 0 to 10000 → 0.00 to 100.00 km/h
              OR: 0 to 10000 as 0.00% to 100.00% throttle
  FLAGS   = Bitfield:
              bit 0: Autonomous mode active
              bit 1: TTC warning (collision imminent)
              bit 2: Lane departure warning
              bit 3: AEB (Automatic Emergency Braking) active
              bit 4-7: Reserved
  CRC8    = CRC-8 Dallas/Maxim (poly 0x31) over bytes 1–7

ACK Response from STM32 (4 bytes):
┌───────┬────────┬────────┬──────┐
│ START │ STATUS │  SEQ   │ CRC8 │
│ 0xAA  │ 0x06/  │ echo   │      │
│       │ 0x15   │ CMD    │      │
└───────┴────────┴────────┴──────┘
  STATUS: 0x06 = ACK (accepted), 0x15 = NACK (CRC fail or invalid)
  SEQ:    Echoes back the CMD byte for matching
"""

import struct
import time
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import Optional, Tuple

# ── Constants ──────────────────────────────────────────────────

START_BYTE    = 0xAA
PKT_LEN       = 9      # Total packet length (START + 7 payload + CRC)
ACK_LEN       = 4      # ACK response length

class Command(IntEnum):
    ADAS_CONTROL  = 0x10
    EMERGENCY_STOP = 0x11
    HEARTBEAT     = 0x12
    REQUEST_STATUS = 0x13

class Status(IntEnum):
    ACK  = 0x06
    NACK = 0x15

class ControlFlags(IntFlag):
    AUTONOMOUS_MODE = 0x01
    TTC_WARNING     = 0x02
    LANE_DEPARTURE  = 0x04
    AEB_ACTIVE      = 0x08


# ── CRC-8 ──────────────────────────────────────────────────────

def crc8(data: bytes) -> int:
    """CRC-8 Dallas/Maxim, polynomial 0x31."""
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = (crc << 1) ^ 0x31
            else:
                crc <<= 1
            crc &= 0xFF
    return crc


# ── Data Structures ────────────────────────────────────────────

@dataclass
class AdasCommand:
    """Represents a single ADAS control command."""
    steering_angle_deg: float   # -45.0 to +45.0 degrees
    brake_percent: int          # 0 to 100
    speed_kmh: float            # 0.0 to 100.0 km/h (or % throttle)
    flags: int = 0x01           # Default: autonomous mode ON

    def __post_init__(self):
        # Clamp values to valid ranges
        self.steering_angle_deg = max(-45.0, min(45.0, self.steering_angle_deg))
        self.brake_percent = max(0, min(100, int(self.brake_percent)))
        self.speed_kmh = max(0.0, min(100.0, self.speed_kmh))


@dataclass
class AdasAck:
    """Parsed ACK/NACK from STM32."""
    accepted: bool
    echo_cmd: int


# ── Packing ────────────────────────────────────────────────────

def pack_adas_command(cmd: AdasCommand) -> bytes:
    """
    Pack an AdasCommand into a 9-byte binary packet.

    Returns:
        bytes: 9-byte packet ready to write to UART.

    Encoding:
        steering → int16 in 0.1° units (big-endian)
        brake    → uint8 (0–100)
        speed    → uint16 in 0.01 km/h units (big-endian)
        flags    → uint8 bitfield
    """
    steer_raw = int(round(cmd.steering_angle_deg * 10))   # 0.1° resolution
    speed_raw = int(round(cmd.speed_kmh * 100))           # 0.01 km/h resolution

    # Pack payload: CMD + STEER(i16) + BRAKE(u8) + SPEED(u16) + FLAGS(u8)
    payload = struct.pack('>BhBHB',
        Command.ADAS_CONTROL,
        steer_raw,
        cmd.brake_percent,
        speed_raw,
        cmd.flags & 0xFF
    )
    # payload is 7 bytes: [CMD, STEER_H, STEER_L, BRAKE, SPEED_H, SPEED_L, FLAGS]

    checksum = crc8(payload)
    return bytes([START_BYTE]) + payload + bytes([checksum])


def pack_emergency_stop() -> bytes:
    """Pack an emergency stop command (zeroes all actuators)."""
    payload = struct.pack('>BhBHB',
        Command.EMERGENCY_STOP,
        0,      # steering center
        100,    # full brake
        0,      # zero speed
        ControlFlags.AEB_ACTIVE | ControlFlags.AUTONOMOUS_MODE
    )
    return bytes([START_BYTE]) + payload + bytes([crc8(payload)])


def pack_heartbeat() -> bytes:
    """Pack a heartbeat/ping packet."""
    payload = struct.pack('>BhBHB',
        Command.HEARTBEAT, 0, 0, 0, 0
    )
    return bytes([START_BYTE]) + payload + bytes([crc8(payload)])


# ── Unpacking (for debug / loopback testing) ───────────────────

def unpack_adas_command(packet: bytes) -> Optional[AdasCommand]:
    """
    Unpack a 9-byte packet into an AdasCommand.

    Returns:
        AdasCommand if valid, None if CRC fails or format invalid.
    """
    if len(packet) != PKT_LEN:
        return None
    if packet[0] != START_BYTE:
        return None

    payload = packet[1:8]   # bytes 1–7
    received_crc = packet[8]

    if crc8(payload) != received_crc:
        return None

    cmd_byte, steer_raw, brake, speed_raw, flags = struct.unpack('>BhBHB', payload)

    return AdasCommand(
        steering_angle_deg = steer_raw / 10.0,
        brake_percent = brake,
        speed_kmh = speed_raw / 100.0,
        flags = flags
    )


def unpack_ack(data: bytes) -> Optional[AdasAck]:
    """
    Parse a 4-byte ACK response from STM32.

    Returns:
        AdasAck if valid, None otherwise.
    """
    if len(data) < ACK_LEN:
        return None
    if data[0] != START_BYTE:
        return None

    status = data[1]
    echo_cmd = data[2]
    received_crc = data[3]

    if crc8(data[1:3]) != received_crc:
        return None

    return AdasAck(
        accepted = (status == Status.ACK),
        echo_cmd = echo_cmd
    )


# ── Pretty Print ───────────────────────────────────────────────

def format_command(cmd: AdasCommand) -> str:
    """Human-readable string for a command."""
    flags_str = []
    if cmd.flags & ControlFlags.AUTONOMOUS_MODE: flags_str.append("AUTO")
    if cmd.flags & ControlFlags.TTC_WARNING:     flags_str.append("TTC!")
    if cmd.flags & ControlFlags.LANE_DEPARTURE:  flags_str.append("LDW!")
    if cmd.flags & ControlFlags.AEB_ACTIVE:      flags_str.append("AEB!")
    return (
        f"Steer={cmd.steering_angle_deg:+6.1f}° | "
        f"Brake={cmd.brake_percent:3d}% | "
        f"Speed={cmd.speed_kmh:6.2f}km/h | "
        f"Flags=[{','.join(flags_str) or 'NONE'}]"
    )


def format_packet_hex(packet: bytes) -> str:
    """Hex dump of a packet for debugging."""
    return ' '.join(f'{b:02X}' for b in packet)
