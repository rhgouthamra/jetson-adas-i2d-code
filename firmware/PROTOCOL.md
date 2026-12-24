# ADAS UART protocol — frozen specification (v1.1, 19 Nov 2026)

Transport: ST-LINK/V2-1 virtual COM port ↔ STM32 USART2 (PA2/PA3), 115200 8-N-1, no flow control.

## CRC

The CRC is CRC-8 with polynomial `0x31`. It is computed MSB-first, starts at `0x00`, and is neither bit-reflected nor final-XORed. It is not the reflected "Dallas/Maxim" variant. The implementations in `adas_uart_protocol.py::crc8` and `adas_app.c::crc8` must match.

**Reference vector (validated):** the payload `10 00 00 00 17 70 01` gives a CRC of `C2`. The full frame is `AA 10 00 00 00 17 70 01 C2`.

The `2F` value and the 10-byte example frame in the older guide are wrong and must not be used.

## Jetson → STM32: command frame (9 bytes, unchanged since Phase 6)

| Byte | Field | Type | Meaning |
|---|---|---|---|
| 0 | START | u8 | `0xAA` |
| 1 | CMD | u8 | `0x10` ADAS_CONTROL, `0x11` EMERGENCY_STOP, `0x12` HEARTBEAT, `0x13` REQUEST_STATUS |
| 2–3 | STEER | i16 BE | 0.1° units, **positive = right**, protocol range ±450 |
| 4 | BRAKE | u8 | 0–100 % |
| 5–6 | SPEED | u16 BE | 0.01 km/h units, protocol range 0–10000 |
| 7 | FLAGS | u8 | bit0 AUTONOMOUS, bit1 TTC_WARNING, bit2 LANE_DEPARTURE, bit3 AEB_ACTIVE, bits 4–7 reserved (send 0) |
| 8 | CRC8 | u8 | CRC over bytes 1–7 |

## STM32 → Jetson

### ACK/NACK (4 bytes, unchanged)

The frame is `AA STATUS ECHO_CMD CRC8`. STATUS is `0x06` for ACK or `0x15` for NACK, and the CRC covers bytes 1–2.

A NACK is sent in any of these cases:
- the CRC fails;
- the command is unknown;
- a field is outside its protocol range.

When a NACK is sent, nothing is applied.

### STATUS (16 bytes, NEW — the reply to `REQUEST_STATUS`; it replaces the temporary `0xD0` debug frame)

| Byte | Field | Meaning |
|---|---|---|
| 0 | START | `0xAB` |
| 1 | STATE | 0 BOOT_SAFE (no valid control yet), 1 ACTIVE, 2 COMMS_FAILSAFE, 3 ESTOP_LATCHED |
| 2–3 | STEER_RX | last decoded steering, i16 BE, 0.1° (as received, before clamping) |
| 4 | BRAKE_RX | last decoded brake % |
| 5–6 | SPEED_RX | last decoded speed, u16 BE, 0.01 km/h |
| 7 | FLAGS_RX | last decoded flags |
| 8–9 | SERVO_US | servo pulse currently output, µs, u16 BE |
| 10 | DUTY_L | left motor duty currently output, % |
| 11 | DUTY_R | right motor duty currently output, % |
| 12 | BITS | bit0 motor brake engaged, bit1 AEB override, bit2 UART error recovered since boot, bit3 last reset was by the watchdog, bit4 last command clamped to the vehicle limits, bit5 CONFIG FAULT: at start-up the clocks or the TIM1/TIM2 prescaler and period did not match `adas_app.h`, so the PWM was never started and the state is latched as ESTOP_LATCHED until a reset |
| 13 | CRC_ERR | count of CRC failures (saturates at 255) |
| 14 | RX_AGE | time since the last valid ADAS_CONTROL, in units of 10 ms (saturates at 255) |
| 15 | CRC8 | CRC over bytes 1–14 |

## Semantics enforced by the STM32 (`adas_app.c`)

| Rule | Behaviour |
|---|---|
| Boot | The servo is centred, the motors run at duty 0 with the H-bridge in brake, and the state is BOOT_SAFE until the first valid ADAS_CONTROL. |
| Control refresh | **Only** a valid ADAS_CONTROL refreshes the 500 ms communication timer. HEARTBEAT and REQUEST_STATUS are ACKed but never keep the car moving. |
| Comms failsafe | If no valid ADAS_CONTROL arrives for more than 500 ms, the state becomes COMMS_FAILSAFE: the servo is centred, the motors stop and brake. The next valid ADAS_CONTROL resumes. |
| AEB_ACTIVE flag | The motors stop and brake while the flag is set, whatever SPEED says. Steering still follows the command. |
| BRAKE = 100 | The motors stop and brake. If BRAKE is between 1 and 99, the speed is scaled by (100 − BRAKE)/100. |
| EMERGENCY_STOP | The state becomes **ESTOP_LATCHED**: the servo is centred and the motors stop and brake. Further commands are NACKed, except REQUEST_STATUS. The latch clears only on an STM32 reset. |
| Vehicle limits | Steering is clamped to ±30.0° and speed to `SPEED_LIMIT_MPS`; clamping sets BITS.4. |
| UART errors | After an overrun, noise or framing error, the DMA receive is restarted and the parser re-synchronises one byte at a time. |
| Watchdog | The independent watchdog is set to about 250 ms. It is frozen while the debugger halts the core. |
