#!/usr/bin/env python3
"""只读串口诊断：逐个节点探测 38001 角度帧，判断是全局链路故障还是个别节点故障。

不发任何控制帧 / 模式切换 / 力矩命令，只发 0x1E 属性查询。

用法:
  python diagnose_serial.py              # 逐节点探测
  python diagnose_serial.py --raw --id 2 # 对指定节点发一次查询，打印原始回包字节
"""
import argparse
import struct
import sys
import time

import yaml

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT + '/tools')
import serial
from read_position import read_position


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', action='store_true', help='原始回包字节模式')
    ap.add_argument('--id', type=int, default=2, help='--raw 模式探测的节点 ID (1~7)')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT + '/config/joint_mapping.yaml'))['dr_mirror']
    port_name = cfg['port']
    try:
        port = serial.Serial(port_name, int(cfg.get('baudrate', 115200)),
                             timeout=0.01, write_timeout=1, exclusive=True)
    except Exception as e:
        print('串口打开失败:', repr(e))
        print('→ 设备节点不存在或被其他脚本独占。检查 USB 线、/dev/serial/by-id/、是否有脚本还在跑。')
        return

    try:
        if args.raw:
            node = args.id
            if not 1 <= node <= 7:
                print('ID 必须在 1~7')
                return
            can_id = (node << 5) | 0x1E
            request = bytes.fromhex('aa0000080000') + can_id.to_bytes(2, 'big') + struct.pack('<HHI', 38001, 0, 0)
            print(f'--raw 模式: 向 ID{node} 发查询帧 {request.hex(" ")}')
            port.reset_input_buffer()
            port.write(request)
            port.flush()
            deadline = time.monotonic() + 1.0
            got = bytearray()
            while time.monotonic() < deadline:
                n = port.in_waiting
                if n:
                    chunk = port.read(n)
                    got.extend(chunk)
                    print(f'  收到 {len(chunk)} 字节: {chunk.hex(" ")}')
                else:
                    time.sleep(0.01)
            if not got:
                print('  1 秒内 0 字节 → 物理层没有回复：检查电源/急停/CAN 线/适配器供电。')
            else:
                print(f'  共 {len(got)} 字节（{len(got)//16} 帧）→ 有回复，需核对帧格式/CAN ID。')
            return

        print('端口:', port_name, '| 每个节点探测 3 次 | 只读 0x1E 查询，不发控制帧')
        names = {1: 'j1', 2: 'j2', 3: 'j3', 4: 'j4', 5: 'j5', 6: 'j6', 7: '夹爪'}
        fail_all = True
        for i in range(1, 8):
            ok = []
            samples = []
            for _ in range(3):
                v, raw = read_position(port, i, 0.3)
                samples.append(raw)
                if v is not None:
                    ok.append(v)
            if ok:
                fail_all = False
                print(f'  ID{i} {names[i]}: 成功 {len(ok)}/3  角度 '
                      + ', '.join(f'{x:+.3f}' for x in ok))
            else:
                print(f'  ID{i} {names[i]}: 失败 0/3  最后回复: {samples[-1]}')
            time.sleep(0.05)
        if fail_all:
            print('\n结论: 全部节点无回复 → 物理链路问题（电源/急停/CAN 线/适配器），不是单个电机。')
            print('下一步: python diagnose_serial.py --raw --id 2  看是否有任何原始字节返回。')
    finally:
        port.close()


if __name__ == '__main__':
    main()
