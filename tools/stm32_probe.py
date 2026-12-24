# stm32_probe.py: link check only (HEARTBEAT + REQUEST_STATUS; never drives the motors)
import sys, time, struct
sys.path.insert(0, "/home/orin-ael-12/adas_integration/jetson")
import serial
from adas_uart_protocol import crc8, pack_heartbeat, START_BYTE
def req_status():
    p = struct.pack('>BhBHB', 0x13, 0, 0, 0, 0)
    return bytes([START_BYTE]) + p + bytes([crc8(p)])
s = serial.Serial("/dev/ttyACM0", 115200, timeout=0.05)
time.sleep(0.3); s.reset_input_buffer()
rtts, raw = [], b""
for i in range(20):
    pkt = pack_heartbeat() if i % 4 else req_status()
    t = time.perf_counter(); s.write(pkt); s.flush()
    buf = b""
    while time.perf_counter() - t < 0.1:
        buf += s.read(64)
        if b"\xaa\x06\x12" in buf or (b"\xab" in buf and len(buf) >= 20):
            break
    if b"\xaa\x06" in buf: rtts.append((time.perf_counter() - t) * 1e3)
    raw += buf
    time.sleep(0.02)
print("bytes received:", len(raw)); print("first bytes:", raw[:48].hex(" "))
print("ACK (aa 06):", raw.count(b"\xaa\x06"), " NACK (aa 15):", raw.count(b"\xaa\x15"), " STATUS (ab):", raw.count(b"\xab"))
if rtts: print("heartbeat ACK RTT ms: min %.2f median %.2f max %.2f (n=%d)" % (min(rtts), sorted(rtts)[len(rtts)//2], max(rtts), len(rtts)))
