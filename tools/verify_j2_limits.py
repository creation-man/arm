#!/usr/bin/env python3
"""校验 j2 四项系数的安全性（纯离线，不读串口、不发任何电机命令）。

  1. 闭式四项 vs MuJoCo qfrc_bias 的最大偏差（确认公式本身严格成立）
  2. 各预设的全姿态最大补偿量 vs TORQUE_LIMITS['j2'] = 8.0 Nm

用法:  python verify_j2_limits.py [mjcf路径]
"""
import math
import random
import sys
from pathlib import Path

import mujoco

C = {'T1': -2.10203, 'T2': -1.56797, 'T3': -0.46788, 'T4': 0.17983}
PRESETS = {
    'free (默认)': (1.7303, 1.6450, 1.4520, 2.2564),
    'fixed(对比)': (1.7332, 1.6273, 1.4896, 1.7000),
}
LIMIT = 8.0
ROOT = Path(__file__).resolve().parents[1]
MJCF = (sys.argv[1] if len(sys.argv) > 1
        else str(ROOT / 'mjcf/arm_urdf_6_gripper.xml'))


def terms(j2, j3, j4, j5):
    t = math.radians(j2 + j3)
    f = t - math.radians(j4)
    return (C['T1'] * math.sin(math.radians(j2)), C['T2'] * math.sin(t),
            C['T3'] * math.sin(f), C['T4'] * math.sin(math.radians(j5)) * math.cos(f))


m = mujoco.MjModel.from_xml_path(MJCF)
d = mujoco.MjData(m)
J = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']
jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in J}
qadr = {n: int(m.jnt_qposadr[jid[n]]) for n in J}

random.seed(7)
worst = {k: (0.0, None) for k in PRESETS}
maxdiff = 0.0
N = 20000
for _ in range(N):
    q = {n: random.uniform(-180, 180) for n in J}
    T = terms(q['j2'], q['j3'], q['j4'], q['j5'])
    for n in J:
        d.qpos[qadr[n]] = math.radians(q[n])
    mujoco.mj_forward(m, d)
    mj = float(d.qfrc_bias[jid['j2']])
    maxdiff = max(maxdiff, abs(mj - sum(T)))
    for k, (ks, ku, kf, kw) in PRESETS.items():
        v = abs(ks * T[0] + ku * T[1] + kf * T[2] + kw * T[3])
        if v > worst[k][0]:
            worst[k] = (v, tuple(round(q[n], 1) for n in ('j2', 'j3', 'j4', 'j5')))

print(f'闭式四项 vs MuJoCo qfrc_bias 最大偏差 = {maxdiff:.5f} Nm  ({N} 随机姿态)')
for k, (v, p) in worst.items():
    print(f'{k}: 全姿态最大 |tau_j2| = {v:.3f} Nm @ j2,j3,j4,j5={p}   '
          f'限幅 {LIMIT} → {"安全" if v < LIMIT else "会触限幅!"}')

print('\n折叠象限（之前 100% 仍下垂的姿态）补偿量对比：')
for pose in [(81.7, -110.8, 0.1, -1.3), (84.8, -111.1, -1.0, 0.4)]:
    T = terms(*pose)
    old = 1.68 * 0.95 * sum(T)
    print(f'  {pose}: 旧单k={old:+.3f}  ' +
          '  '.join(f'{k}={sum(c*t for c, t in zip(v, T)):+.3f}' for k, v in PRESETS.items()))
