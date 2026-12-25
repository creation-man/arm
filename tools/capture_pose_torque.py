#!/usr/bin/env python3
"""只读姿态-力矩对照：一次串口会话内读六轴角度、算模型力矩、读实测力矩。

只发属性查询帧(0x1E)，不发模式切换 / 使能 / 运动 / 力矩命令。
输出：当前姿态下目标关节的模型 qfrc_bias、乘 scale 后的预测值、实测反馈值。

用法：
  python capture_pose_torque.py --model mjcf/arm_urdf_6_gripper.xml \
      --joint j5 --scale 1.93 --avg 50 --interval 0.05 --settle 1.0
"""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'scripts'))

import serial
import mujoco
import yaml

from read_position import read_position
from capture_torque import ADDR_ANGLE, ADDR_TORQUE, sample
from gripper_math import joint_positions


def convert(joint, angle):
    return math.radians(float(joint.get('sign', 1)) *
                        (angle - float(joint.get('offset_deg', 0))))


def mean_angle(port, node, timeout, avg, interval):
    vals = []
    for _ in range(avg):
        v, _ = read_position(port, node, timeout)
        if v is None:
            return None
        vals.append(v)
        import time
        time.sleep(interval)
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default=str(ROOT / 'config/joint_mapping.yaml'))
    ap.add_argument('--model', default=str(ROOT / 'mjcf/arm_urdf_6_gripper.xml'))
    ap.add_argument('--joint', default='j5', choices=['j1', 'j2', 'j3', 'j4', 'j5', 'j6'])
    ap.add_argument('--scale', type=float, default=1.0, help='预测力矩放大倍数')
    ap.add_argument('--avg', type=int, default=50)
    ap.add_argument('--interval', type=float, default=0.05)
    ap.add_argument('--settle', type=float, default=1.0)
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())['dr_mirror']
    joints = cfg['joints']
    gcfg = cfg.get('gripper')
    timeout = float(cfg.get('timeout_s', 0.1))
    port_name = cfg['port']

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    addr = {}
    for name in [j['name'] for j in joints] + list(joint_positions(0)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            ap.error(f'模型缺少关节 {name}')
        addr[name] = int(model.jnt_qposadr[jid])
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, args.joint)
    if tid < 0:
        ap.error(f'模型缺少目标关节 {args.joint}')

    import time
    with serial.Serial(port_name, int(cfg.get('baudrate', 115200)),
                       timeout=0.01, write_timeout=1, exclusive=True) as port:
        if args.settle > 0:
            time.sleep(args.settle)
        raw = {}
        for j in joints:
            raw[j['name']] = mean_angle(port, int(j['id']), timeout, 3, 0.01)
        graw = None
        if gcfg:
            graw = mean_angle(port, int(gcfg['id']), timeout, 3, 0.01)
        torque, _ = sample(port, int(next(j['id'] for j in joints if j['name'] == args.joint)),
                           ADDR_TORQUE, timeout, args.avg, args.interval)

    missing = [k for k, v in raw.items() if v is None]
    if missing or torque is None:
        print(f'读取失败: 角度缺少 {missing}, 力矩={torque}', flush=True)
        print('检查 CAN/USB/电源，确认没有其他脚本独占串口。', flush=True)
        return

    for j in joints:
        data.qpos[addr[j['name']]] = convert(j, raw[j['name']])
    if gcfg and graw is not None:
        travel = float(gcfg['travel_lower']) + float(gcfg['scale']) * (
            graw - float(gcfg['offset_deg']))
        travel = min(max(travel, float(gcfg['travel_lower'])), float(gcfg['travel_upper']))
        for name, value in joint_positions(travel).items():
            data.qpos[addr[name]] = value
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    pred = float(data.qfrc_bias[tid])
    measured = torque['mean']
    print('电机角(deg): ' + ' '.join(
        f'{k}={raw[k]:+.3f}' for k in ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']), flush=True)
    print('模型角(deg): ' + ' '.join(
        f'{k}={math.degrees(data.qpos[addr[k]]):+.2f}'
        for k in ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']), flush=True)
    print(f'{args.joint}: 模型={pred:+.4f} Nm  预测(×{args.scale:.2f})='
          f'{pred*args.scale:+.4f} Nm  实测={measured:+.4f} Nm  '
          f'差={measured-pred*args.scale:+.4f} Nm', flush=True)
    print(f'实测 std={torque["std"]:.4f}  采样内漂移={torque["drift"]:+.4f} '
          f'(r={torque["corr"]:+.2f}, t={torque["tstat"]:+.2f})', flush=True)
    if abs(torque['tstat']) > 2.5 and abs(torque['drift']) > 0.02:
        print('警告：姿态未稳，此点不要用。', flush=True)
    print('本脚本只读，不改模式 / 不发力矩。', flush=True)

    if args.csv:
        import os
        new = not os.path.exists(args.csv)
        with open(args.csv, 'a', encoding='utf-8') as f:
            if new:
                f.write('# joint,pred_Nm,pred_scaled_Nm,measured_Nm,measured_std,drift,tstat,scale\n')
            f.write(f'{args.joint},{pred:.5f},{pred*args.scale:.5f},{measured:.5f},'
                    f'{torque["std"]:.5f},{torque["drift"]:.5f},'
                    f'{torque["tstat"]:.2f},{args.scale:.3f}\n')
        print(f'已追加到 {args.csv}', flush=True)


if __name__ == '__main__':
    main()
