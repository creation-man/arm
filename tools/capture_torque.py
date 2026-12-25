#!/usr/bin/env python3
"""只读采集关节角度与输出力矩（上电位置保持 / 待机模式下使用）。

只发属性查询帧(0x1E)，不发任何控制 / 使能 / 模式切换 / 力矩帧。
  - 角度: dr.output_shaft.angle  = 38001 (float32 deg)
  - 力矩: dr.output_shaft.torque = 38003 (float32 Nm)

原理：上电后电机处于位置保持，会输出力矩抵抗重力。在某一姿态静止后读到的
保持力矩 ≈ 该姿态重力矩 + 摩擦。多姿态 + 双向取平均可以消掉摩擦死区。

用法（每个姿态运行一次，读 avg 次取平均）：
  python capture_torque.py --id 5 --avg 50 --interval 0.05 --settle 1.0

力矩反馈 38003 是电机由电流估计的值，同一静止姿态也有 ±0.02 Nm 量级噪声。
脚本同时输出 std / median / min-max，便于判断这次读数是否可信。
"""
import argparse
import math
import struct
import time

import serial

import os
PORT = os.environ.get('GRAVITY_PORT', '/dev/serial/by-id/usb-Dr-Tech_DR-USB_CAN_87949F8F174B-if00')
ADDR_ANGLE = 38001
ADDR_TORQUE = 38003


def read_property(port, node, address, timeout):
    can_id = (node << 5) | 0x1E
    payload = struct.pack('<HHI', address, 0, 0)
    request = bytes.fromhex('aa0000080000') + can_id.to_bytes(2, 'big') + payload
    port.reset_input_buffer()
    port.write(request)
    port.flush()
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while time.monotonic() < deadline:
        buf.extend(port.read(port.in_waiting or 1))
        while len(buf) >= 16:
            if buf[0] != 0xAA or buf[3] != 8:
                del buf[0]
                continue
            frame = bytes(buf[:16])
            del buf[:16]
            reply_id = int.from_bytes(frame[6:8], 'big')
            addr, dtype = struct.unpack('<HH', frame[8:12])
            # 官方回显 address；用户的适配器可能返回 4 个零头字节，两种都接受。
            if reply_id != can_id or addr not in (address, 0):
                continue
            val = struct.unpack('<f', frame[12:16])[0]
            if math.isfinite(val):
                return val, frame.hex(' ')
    return None, '无有效回复'


def sample(port, node, addr, timeout, avg, interval):
    vals = []
    last = ''
    for _ in range(avg):
        v, raw = read_property(port, node, addr, timeout)
        if v is None:
            return None, raw
        vals.append(v)
        last = raw
        time.sleep(interval)
    mean = sum(vals) / len(vals)
    std = (math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
           if len(vals) > 1 else 0.0)
    ordered = sorted(vals)
    mid = len(ordered) // 2
    median = (ordered[mid] if len(ordered) % 2
              else (ordered[mid - 1] + ordered[mid]) / 2)
    # 同一次采样内部的线性漂移：用来区分白噪声和"还没稳住"
    drift = corr = tstat = 0.0
    if len(vals) > 3:
        xs = list(range(len(vals)))
        mx = (len(vals) - 1) / 2
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((v - mean) ** 2 for v in vals)
        sxy = sum((x - mx) * (v - mean) for x, v in zip(xs, vals))
        if sxx and syy:
            slope = sxy / sxx
            drift = slope * (len(vals) - 1)  # 首末估计变化量
            corr = sxy / (sxx * syy) ** 0.5
            # drift 本身有噪声；用 t 统计量判断趋势是否显著，避免误报
            se = std * math.sqrt(12 * (len(vals) - 1) /
                                 (len(vals) * (len(vals) + 1)))
            tstat = drift / se if se else 0.0
    return {'mean': mean, 'std': std, 'median': median,
            'min': ordered[0], 'max': ordered[-1],
            'drift': drift, 'corr': corr, 'tstat': tstat}, last


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', default=PORT)
    ap.add_argument('--id', type=int, default=5, help='电机节点 ID（j5=5）')
    ap.add_argument('--avg', type=int, default=10, help='每点连续读取次数取平均')
    ap.add_argument('--interval', type=float, default=0.02,
                    help='每次采样间隔秒（默认 0.02）')
    ap.add_argument('--settle', type=float, default=0.0,
                    help='采样前静置秒数，等位置环稳定')
    ap.add_argument('--timeout', type=float, default=0.15)
    ap.add_argument('--csv', default=None,
                    help='可选：把 q,tau,tau_std 追加到该 CSV')
    args = ap.parse_args()

    with serial.Serial(args.port, 115200, timeout=0.01,
                       write_timeout=1, exclusive=True) as port:
        if args.settle > 0:
            time.sleep(args.settle)
        angle, ra = sample(port, args.id, ADDR_ANGLE, args.timeout,
                           args.avg, args.interval)
        torque, rt = sample(port, args.id, ADDR_TORQUE, args.timeout,
                            args.avg, args.interval)
        if angle is None or torque is None:
            print(f'读取失败: angle={angle} ({ra}) torque={torque} ({rt})', flush=True)
            print('检查 CAN/USB/电源；确认没有其他脚本独占串口。', flush=True)
            return
        print(f'ID{args.id}: q={angle["mean"]:+9.4f} deg '
              f'(std={angle["std"]:.4f})   '
              f'tau={torque["mean"]:+8.4f} Nm  '
              f'std={torque["std"]:.4f}  '
              f'median={torque["median"]:+.4f}  '
              f'[{torque["min"]:+.4f}, {torque["max"]:+.4f}]  '
              f'(各 {args.avg} 次, 间隔 {args.interval}s)', flush=True)
        print(f'          采样内漂移={torque["drift"]:+.4f} Nm '
              f'(r={torque["corr"]:+.2f}, t={torque["tstat"]:+.2f})', flush=True)
        if abs(torque['tstat']) > 2.5 and abs(torque['drift']) > 0.02:
            print('          警告：力矩在本次采样内显著变化，姿态未稳，此点不要用。',
                  flush=True)
        print('本脚本只读，不改模式 / 不发力矩。手扶固定好姿态后再采下一点。', flush=True)
        if args.csv:
            import os
            new = not os.path.exists(args.csv)
            with open(args.csv, 'a', encoding='utf-8') as f:
                if new:
                    f.write('# q_deg,tau_Nm,tau_std_Nm\n')
                f.write(f'{angle["mean"]:.4f},{torque["mean"]:.4f},'
                        f'{torque["std"]:.4f}\n')
            print(f'已追加到 {args.csv}', flush=True)


if __name__ == '__main__':
    main()
