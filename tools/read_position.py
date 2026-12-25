#!/usr/bin/env python3
"""Read DrEmpower output-shaft position property; never sends control commands."""
import argparse
import math
import os
import struct
import time

import serial


def read_position(port, node, timeout):
    can_id = (node << 5) | 0x1E
    # New DrEmpower integrated-joint protocol (2024-06-27+):
    # dr.output_shaft.angle is float32 at address 38001.
    payload = struct.pack('<HHI', 38001, 0, 0)
    request = bytes.fromhex('aa0000080000') + can_id.to_bytes(2, 'big') + payload
    port.reset_input_buffer()
    port.write(request)
    port.flush()
    deadline = time.monotonic() + timeout
    buffer = bytearray()
    rejected = []
    while time.monotonic() < deadline:
        buffer.extend(port.read(port.in_waiting or 1))
        while len(buffer) >= 16:
            if buffer[0] != 0xAA or buffer[3] != 8:
                del buffer[0]
                continue
            frame = bytes(buffer[:16])
            del buffer[:16]
            reply_id = int.from_bytes(frame[6:8], 'big')
            address, datatype = struct.unpack('<HH', frame[8:12])
            # The official frame echoes address/type.  The user's adapter and
            # current motor firmware instead return four zero header bytes
            # followed by the requested property's value.  Accept that
            # compact reply only for the requested node; never accept TX echo.
            if reply_id != can_id or not (
                    (address == 38001 and datatype == 0)
                    or (address == 0 and datatype == 0)):
                rejected.append(frame.hex(' '))
                continue
            angle = struct.unpack('<f', frame[12:16])[0]
            if math.isfinite(angle):
                return angle, frame.hex(' ')
    return None, '; '.join(rejected) or '没有收到完整回复'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=os.environ.get(
        'GRAVITY_PORT', '/dev/serial/by-id/usb-Dr-Tech_DR-USB_CAN_87949F8F174B-if00'))
    parser.add_argument('--id', type=int, default=1)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--timeout', type=float, default=0.3)
    args = parser.parse_args()
    if not 1 <= args.id <= 63 or args.count < 1 or args.timeout <= 0:
        parser.error('标准 CAN 协议要求 ID 为 1～63，count 和 timeout 必须大于 0')
    try:
        with serial.Serial(args.port, 115200, timeout=0.01,
                           write_timeout=1, exclusive=True) as port:
            for _ in range(args.count):
                angle, raw = read_position(port, args.id, args.timeout)
                if angle is None:
                    print(f'ID {args.id}: 无有效位置回复；RAW: {raw}', flush=True)
                else:
                    print(f'ID {args.id}: {angle:.6f} deg | RAW: {raw}', flush=True)
                time.sleep(0.1)
    except serial.SerialException as exc:
        parser.exit(1, f'串口错误：{exc}\n请关闭上位机串口和 dr_mirror.py 后重试。\n')
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
