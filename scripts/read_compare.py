#!/usr/bin/env python3
"""纯只读：摆好姿态 → 读 38001 角度 + 38003 实测力矩 → 与模型算出的补偿并排对比。

本脚本**不发任何电机命令**：代码里没有 port.write / 力矩帧 / 模式切换 / 增益，
所有轴始终保持上电位置锁定；Q 或 Ctrl+C 退出也不发释放帧。
（若你把关节切到过 0 力矩全软，需要先重新上电恢复位置锁定，再手摆姿态读数。）

对比列（均在电机坐标，可直接相减）：
  计算补偿 = 与 gravity_comp.py 完全相同的满额前馈
             j2 = 符号 × (ks·T1+ku·T2+kf·T3+kw·T4)（默认 free 预设）
             其余轴 = GRAVITY_SCALE × AXIS_TRIM × 符号 × qfrc_bias
  38003实测 = 上电位置保持力矩（≈ 重力 + 摩擦）
  差(实-算) = 实测 − 计算；|计算|<|实测| 欠补（会下垂），|计算|>|实测| 过补（会上抬）

用法：
  python scripts/read_compare.py                      # 持续刷新，摆到哪看哪
  python scripts/read_compare.py --log /tmp/pose.csv   # 同时存 CSV，可直接喂给 compare_torque.py
  python scripts/read_compare.py --preset fixed        # 用 kw=1.70 那组对比
  python scripts/read_compare.py --terms 1.73,1.65,1.45,2.26

按键：空格=定格/恢复刷新（方便读数），Q 或 Ctrl+C=退出（均不发帧）。
"""
import argparse
import math
import os
import select
import sys
import termios
import time
import tty
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'scripts'))
import yaml
import serial
import mujoco
from read_position import read_position
from capture_torque import read_property, ADDR_TORQUE

import gravity_comp as gc   # 复用同一套系数/换算/CSV 格式，保证"算出来的"与控制器一致

FRICTION = {'j2': 0.543, 'j3': 0.543, 'j4': 0.09, 'j5': 0.09}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', choices=['free', 'fixed'], default=gc.J2_PRESET_DEFAULT,
                    help='j2 系数预设，默认与控制器一致（free）')
    ap.add_argument('--terms', default=None, help='覆盖 j2 四项系数 ks,ku,kf,kw（逗号分隔）')
    ap.add_argument('--j4-terms', default=None,
                    help='覆盖 j4 分项系数 kf,kw（逗号分隔）：j4 前馈 = kf*(-T3) + kw*(-T4)')
    ap.add_argument('--joints', default='j2,j3,j4,j5', help='显示哪些轴，默认 j2,j3,j4,j5')
    ap.add_argument('--period', type=float, default=0.4, help='刷新周期秒，默认 0.4')
    ap.add_argument('--avg', type=int, default=5, help='38003 每轴采样平均次数，默认 5')
    ap.add_argument('--log', default=None,
                    help='存 CSV（与 gravity_comp.py 同格式，可直接给 compare_torque.py / fit_j2_plan.py）')
    ap.add_argument('--plain', action='store_true', help='滚动打印而非原地重绘')
    args = ap.parse_args()

    if args.terms:
        vals = [float(x) for x in args.terms.split(',') if x.strip()]
        if len(vals) != 4:
            ap.error('--terms 需要 4 个系数 ks,ku,kf,kw')
        gc.J2_TERMS = {'ks': vals[0], 'ku': vals[1], 'kf': vals[2], 'kw': vals[3]}
    else:
        gc.J2_TERMS = dict(gc.J2_PRESETS[args.preset])
    if args.j4_terms:
        v4 = [float(x) for x in args.j4_terms.split(',') if x.strip()]
        if len(v4) != 2:
            ap.error('--j4-terms 需要 2 个系数 kf,kw')
        gc.J4_TERMS = {'kf': v4[0], 'kw': v4[1]}
        print(f'*** j4 分项系数: kf={v4[0]:.4f} kw={v4[1]:.4f}')
    show = [n for n in gc.JOINTS if n in [s.strip() for s in args.joints.split(',')]]
    if not show:
        ap.error('--joints 无有效轴')

    cfg = yaml.safe_load((ROOT / 'config/joint_mapping.yaml').read_text())['dr_mirror']
    joints = {j['name']: j for j in cfg['joints']}
    model_path = Path(os.environ.get(
        'GRAVITY_MJCF', str(ROOT / 'mjcf/arm_urdf_6_gripper.xml')))
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    qadr = {n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in gc.JOINTS}

    log_fp = None
    if args.log:
        p = Path(args.log)
        p.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(p, 'a', encoding='utf-8')
        if log_fp.tell() == 0:
            log_fp.write(gc.CSV_HEADER + '\n')

    port = serial.Serial(gc.PORT, 115200, timeout=0.01, write_timeout=1, exclusive=True)
    redraw = not args.plain
    print('*** 纯只读对比：绝不发任何电机帧，所有轴保持上电位置锁定。')
    print('*** 手动把关节摆到目标姿态、停稳，即可看「计算补偿」与「38003实测」并排对比。')
    k = gc.J2_TERMS
    print(f"*** j2 四项系数: ks={k['ks']:.4f} ku={k['ku']:.4f} "
          f"kf={k['kf']:.4f} kw={k['kw']:.4f}  (与 gravity_comp.py 同源)")
    print('*** 空格=定格/恢复  Q 或 Ctrl+C=退出（都不发帧）\n', flush=True)

    frozen = False
    old_term = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    try:
        while True:
            t0 = time.monotonic()
            r, _, _ = select.select([sys.stdin], [], [], 0)
            if r:
                ch = sys.stdin.read(1).strip().lower()
                if ch == 'q':
                    break
                if ch == ' ':
                    frozen = not frozen
                    print('定格' if frozen else '恢复刷新', flush=True)

            angles, measured = {}, {}
            ok = True
            for name in gc.JOINTS:
                a, _ = read_position(port, int(joints[name]['id']), 0.08)
                if a is None:
                    ok = False
                    break
                angles[name] = a
                vals = []
                for _ in range(max(1, args.avg)):
                    mv, _ = read_property(port, int(joints[name]['id']), ADDR_TORQUE, 0.05)
                    if mv is not None:
                        vals.append(mv)
                measured[name] = (sum(vals) / len(vals)) if vals else None
            if not ok:
                print('读取失败：请检查 CAN/USB/供电（本脚本不发任何帧）', flush=True)
                time.sleep(args.period)
                continue

            q_deg = {n: float(joints[n].get('sign', 1)) * (angles[n] - float(joints[n]['offset_deg']))
                     for n in gc.JOINTS}
            for n in gc.JOINTS:
                data.qpos[qadr[n]] = math.radians(q_deg[n])
            mujoco.mj_forward(model, data)
            raw = {n: float(data.qfrc_bias[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                   for n in gc.JOINTS}
            calc = {n: gc.feedforward(n, q_deg, raw[n]) for n in gc.JOINTS}

            if not frozen:
                lines = []
                hdr = (f'{"轴":<4} {"模型角":>8} {"计算补偿":>10} {"38003实测":>10} '
                       f'{"差(实-算)":>10} {"|差|/摩擦":>9}')
                lines.append(hdr)
                lines.append('-' * len(hdr))
                for name in show:
                    m = measured[name]
                    c = calc[name]
                    if m is None:
                        lines.append(f'{name:<4} {q_deg[name]:>+8.1f} {c:>+10.3f} {"N/A":>10}')
                        continue
                    d = m - c
                    fr = FRICTION.get(name, 0.543)
                    tag = '欠补' if abs(c) < abs(m) - 0.01 else (
                        '过补' if abs(c) > abs(m) + 0.01 else '平衡')
                    lines.append(f'{name:<4} {q_deg[name]:>+8.1f} {c:>+10.3f} {m:>+10.3f} '
                                 f'{d:>+10.3f} {abs(d)/fr*100:8.0f}%  {tag}')
                lines.append('电机角=38001原始; 模型角=sign×(电机角-offset); 差=实测−计算（同号可直接减）')
                block = '\n'.join(lines)
                if redraw:
                    sys.stdout.write('\x1b[H\x1b[J' + block + '\n')
                else:
                    print(block)
                sys.stdout.flush()

            if log_fp is not None:
                pose = ','.join(f'{q_deg[n]:.3f}' for n in gc.JOINTS)
                motor_pose = ','.join(f'{angles[n]:.3f}' for n in gc.JOINTS)
                raw_all = ','.join(f'{raw[n]:.6f}' for n in gc.JOINTS)
                meas_all = ','.join(
                    ('' if measured[n] is None else f'{measured[n]:.6f}') for n in gc.JOINTS)
                log_fp.write(
                    f'{time.time():.3f},j2,{q_deg["j2"]:.3f},{angles["j2"]:.3f},'
                    f'{raw["j2"]:.6f},{calc["j2"]:.6f},{calc["j2"]:.6f},'
                    f'{measured["j2"] if measured["j2"] is not None else 0:.6f},100.0,'
                    f'0.000,0.000,0.000,1.000,{pose},{motor_pose},{raw_all},{meas_all}\n')
                log_fp.flush()

            dt = args.period - (time.monotonic() - t0)
            if dt > 0:
                time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        if log_fp is not None:
            log_fp.close()
        port.close()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
        print('\n退出：未发任何电机帧。')


if __name__ == '__main__':
    main()
