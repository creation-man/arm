#!/usr/bin/env python3
"""单关节重力矩辨识：由多姿态 (电机角, 反馈力矩) 拟合 tau = a*sin(q)+c*cos(q)+b。

只做离线数值拟合，不读串口、不发任何电机命令。

输入 CSV（每行: q_motor_deg, tau_Nm），q 用电机读数即可，offset 只影响相位。
  # 注释和空行会跳过
例:
  -56.0, 0.09
  -24.0, 0.16
    4.0, 0.2465
   26.0, 0.16
   56.0, 0.09

用法:
  python fit_joint_torque.py data.csv --joint j5
  python fit_joint_torque.py data.csv --joint j5 --offset 5.666 --sign 1
"""
import argparse
import math

import numpy as np


def fit(q_deg, tau):
    q = np.radians(np.asarray(q_deg, dtype=float))
    y = np.asarray(tau, dtype=float)
    # 设计矩阵: [sin(q), cos(q), 1]
    X = np.column_stack([np.sin(q), np.cos(q), np.ones_like(q)])
    coef, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)
    a, c, b = coef
    A = math.hypot(a, c)              # 正弦幅值
    phi = math.atan2(a, c)            # tau = A*cos(q-phi)+b
    pred = X @ coef
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    return dict(a=a, c=c, b=b, A=A, phi_deg=math.degrees(phi), rmse=rmse, r2=r2, pred=pred)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv', help='数据文件: 每行 q_motor_deg, tau_Nm')
    ap.add_argument('--joint', default='j5')
    ap.add_argument('--offset', type=float, default=0.0,
                    help='该关节 offset_deg（用于换算模型角，默认不改）')
    ap.add_argument('--sign', type=float, default=1.0, help='该关节 sign')
    ap.add_argument('--model-amp', type=float, default=None,
                    help='模型 qfrc_bias 的幅值(Nm)，用于对比，可选')
    args = ap.parse_args()

    rows = []
    with open(args.csv, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [p.strip() for p in line.replace(';', ',').split(',') if p.strip()]
            if len(parts) < 2:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if len(rows) < 3:
        ap.error(f'至少需要 3 组数据，当前只有 {len(rows)} 组')

    q = [r[0] for r in rows]
    tau = [r[1] for r in rows]
    res = fit(q, tau)

    print(f'=== {args.joint} 重力矩拟合 ===')
    print(f'数据点: {len(rows)}')
    print(f'tau(q) = {res["a"]:+.5f}*sin(q) + {res["c"]:+.5f}*cos(q) + {res["b"]:+.5f}')
    print(f'       = {res["A"]:.5f}*cos(q - {res["phi_deg"]:+.2f}°) + {res["b"]:+.5f}')
    print(f'幅值 A = {res["A"]:.5f} Nm   零偏 b = {res["b"]:+.5f} Nm')
    print(f'拟合质量: RMSE={res["rmse"]:.5f} Nm  R²={res["r2"]:.4f}')
    print(f'等效一阶质量矩 m*d = A/g = {res["A"]/9.81:.6f} kg·m')
    if args.model_amp is not None:
        print(f'模型幅值 {args.model_amp:.5f} Nm -> 实测/模型 = {res["A"]/args.model_amp:.3f}x')
    print()
    print('各点: q_motor(deg)  tau实测   tau拟合   q_model(deg)')
    for (qm, tm), pred in zip(rows, res['pred']):
        qmodel = args.sign * (qm - args.offset)
        print(f'  {qm:+8.3f}  {tm:+.5f}  {pred:+.5f}   {qmodel:+8.3f}')


if __name__ == '__main__':
    main()
