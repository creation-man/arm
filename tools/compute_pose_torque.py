#!/usr/bin/env python3
"""纯计算：只读六轴角度，算当前姿态下所有关节的重力补偿力矩。

严格只读 —— 只发属性查询帧(0x1E)读 38001 角度，不发任何力矩帧 / 模式切换 /
使能 / 运动命令。用于"先算需要多少力矩，再去实测对比"的流程。

补偿指令公式与 gravity_comp.py 完全一致（常量直接从该文件解析，避免两处不一致）:
    tau_cmd = GRAVITY_SCALE[name] * TORQUE_SIGN[name] * qfrc_bias[name]

用法：
  python compute_pose_torque.py --model mjcf/arm_urdf_6_gripper.xml
  python compute_pose_torque.py --with-measured --avg 50 --interval 0.05
"""
import argparse
import ast
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'scripts'))

import serial
import mujoco
import yaml

from read_position import read_position
from capture_torque import ADDR_TORQUE, sample
from gripper_math import joint_positions

JOINT_ORDER = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']


def load_compConstants():
    """从 gravity_comp.py 解析 GRAVITY_SCALE / TORQUE_SIGN / TORQUE_LIMITS。"""
    src = (ROOT / 'scripts/gravity_comp.py').read_text()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('GRAVITY_SCALE', 'TORQUE_SIGN', 'TORQUE_LIMITS'):
                out[node.targets[0].id] = ast.literal_eval(node.value)
    for k in ('GRAVITY_SCALE', 'TORQUE_SIGN', 'TORQUE_LIMITS'):
        if k not in out:
            raise RuntimeError(f'gravity_comp.py 缺少常量 {k}')
    return out['GRAVITY_SCALE'], out['TORQUE_SIGN'], out['TORQUE_LIMITS']


def convert(joint, angle):
    return math.radians(float(joint.get('sign', 1)) *
                        (angle - float(joint.get('offset_deg', 0))))


def mean_angle(port, node, timeout, avg=3, interval=0.01):
    vals = []
    for _ in range(avg):
        v, _ = read_position(port, node, timeout)
        if v is None:
            return None
        vals.append(v)
        time.sleep(interval)
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default=str(ROOT / 'config/joint_mapping.yaml'))
    ap.add_argument('--model', default=str(ROOT / 'mjcf/arm_urdf_6_gripper.xml'))
    ap.add_argument('--avg', type=int, default=3, help='角度平均次数')
    ap.add_argument('--interval', type=float, default=0.01)
    ap.add_argument('--settle', type=float, default=0.5)
    ap.add_argument('--with-measured', action='store_true',
                    help='同时只读实测力矩(38003)做对比；默认不读')
    ap.add_argument('--torque-avg', type=int, default=50)
    args = ap.parse_args()

    scale, sign, limits = load_compConstants()

    cfg = yaml.safe_load(Path(args.config).read_text())['dr_mirror']
    joints = cfg['joints']
    gcfg = cfg.get('gripper')
    timeout = float(cfg.get('timeout_s', 0.1))
    port_name = cfg['port']

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    addr = {}
    for j in joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j['name'])
        if jid < 0:
            ap.error(f'模型缺少关节 {j["name"]}')
        addr[j['name']] = int(model.jnt_qposadr[jid])
    for name in joint_positions(0):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            ap.error(f'模型缺少夹爪关节 {name}')
        addr[name] = int(model.jnt_qposadr[jid])

    with serial.Serial(port_name, int(cfg.get('baudrate', 115200)),
                       timeout=0.01, write_timeout=1, exclusive=True) as port:
        if args.settle > 0:
            time.sleep(args.settle)
        raw = {}
        for j in joints:
            raw[j['name']] = mean_angle(port, int(j['id']), timeout, args.avg, args.interval)
        graw = None
        if gcfg:
            graw = mean_angle(port, int(gcfg['id']), timeout, args.avg, args.interval)
        measured = {}
        if args.with_measured:
            for j in joints:
                t, _ = sample(port, int(j['id']), ADDR_TORQUE, timeout,
                              args.torque_avg, 0.05)
                measured[j['name']] = t['mean'] if t else None

    missing = [k for k, v in raw.items() if v is None]
    if missing:
        print(f'读取失败: 角度缺少 {missing}', flush=True)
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

    print('电机角(deg): ' + ' '.join(f'{k}={raw[k]:+.3f}' for k in JOINT_ORDER), flush=True)
    print('模型角(deg): ' + ' '.join(
        f'{k}={math.degrees(data.qpos[addr[k]]):+.2f}' for k in JOINT_ORDER), flush=True)
    print('', flush=True)
    hdr = f'{"关节":<4} {"模型力矩Nm":>12} {"倍率k":>7} {"方向":>5} {"应发补偿Nm":>12} {"限幅Nm":>8}'
    if args.with_measured:
        hdr += f' {"实测Nm":>10} {"差":>9}'
    print(hdr, flush=True)
    print('-' * len(hdr), flush=True)
    for name in JOINT_ORDER:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        bias = float(data.qfrc_bias[jid])
        cmd = scale[name] * sign[name] * bias
        row = (f'{name:<4} {bias:>+12.4f} {scale[name]:>7.2f} {sign[name]:>+5d} '
               f'{cmd:>+12.4f} {limits[name]:>8.2f}')
        if args.with_measured:
            m = measured.get(name)
            row += f' {(f"{m:+.4f}" if m is not None else "N/A"):>10}' + \
                   (f' {(m-cmd):>+9.4f}' if m is not None else '       N/A')
        print(row, flush=True)
    print('', flush=True)
    print('公式: 应发补偿 = 模型力矩 × 倍率k × 方向sign  (与 gravity_comp.py 一致)', flush=True)
    over = [n for n in JOINT_ORDER
            if abs(scale[n] * sign[n] * float(data.qfrc_bias[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])) > limits[n]]
    print(f'限幅检查: {"超限 " + str(over) if over else "全部通过 ✓"}', flush=True)
    print('本脚本只读：只发 0x1E 属性查询，不发任何力矩 / 模式 / 使能 / 运动命令。', flush=True)


if __name__ == '__main__':
    main()
