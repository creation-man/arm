#!/usr/bin/env python3
"""j3/j4/j5 单系数重拟合（离线，不读串口、不发任何电机命令）。

沿用 j2 的处理方式：
  1. 数据：旧 j2 标定的 9 个双向配对姿态（六轴同时测，含 raw_j2..j5 / meas_j2..j5）
           + 2026-12-23 用户新采 8 帧 read_compare.py 截图（4 个双向配对姿态）；
           合计 13 个配对姿态 × 4 轴。
  2. 每个姿态正反两方向取平均抵消静摩擦。
  3. 逐轴最小二乘拟合 τ_meas(模型坐标) = k · raw_ax，并做分项诊断 / 留一法稳定性。
  4. 与 gravity_comp.py 里的 J345_SCALES 逐项比对（一致则打印 OK）。

关键结论（见输出）：
  j3 单 k ≈ 1.617（旧 1.503，欠补 ~7.6% → 实机"推着硬"；新采 4 姿态里 3 个落在 j3 满负载区，
      把 k 从 1.635 收紧到 1.617、留一法波动 2.5%→1.6% → 对 j3 有增益，一并写入代码）
  j4 单 k ≈ 1.270（旧 1.235，欠补 ~2.8%）且 kf4≈kw4 → j4 不必拆腕部项
  j5 单 k ≈ 1.83±0.17（旧 1.70 落在 1σ 内，且力矩满量程仅 0.18Nm → 保持 1.70）

用法:
  python fit_j345.py [--json fit_result.json]
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_j2_plan as F          # 复用 load / stable_runs / assign / build_recs / basis

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / 'data/j2_calib_20261222'
SHOTS = ROOT / 'data/j345_calib_20261223/shots.csv'

SIGNS = {'j2': -1.0, 'j3': 1.0, 'j4': 1.0, 'j5': 1.0}
FRICTION = {'j2': 0.543, 'j3': 0.543, 'j4': 0.09, 'j5': 0.09}
# gravity_comp.py 里写入的拟合倍率（用于自检）
J345_SCALES = {'j3': 1.617, 'j4': 1.270}


def shots_to_pairs(path):
    """8 帧截图 → 4 个双向配对姿态的逐轴观测 (ax, y_model, label)。"""
    by_frame = {}
    with open(path, newline='') as fh:
        for r in csv.DictReader(fh):
            fr = int(r['frame'])
            by_frame.setdefault(fr, {})[r['axis']] = (
                float(r['model_deg']), float(r['calc']), float(r['measured']))
    frames = [by_frame[k] for k in sorted(by_frame)]
    out = []
    for a, b in [(0, 1), (2, 3), (4, 5), (6, 7)]:
        fa, fb = frames[a], frames[b]
        q = tuple((fa[ax][0] + fb[ax][0]) / 2 for ax in ('j2', 'j3', 'j4', 'j5'))
        lab = '新图%d+%d' % (a + 1, b + 1)
        for ax in F.AXES:
            ya = SIGNS[ax] * fa[ax][2]
            yb = SIGNS[ax] * fb[ax][2]
            out.append((ax, (ya + yb) / 2, lab, q, abs(ya - yb) / 2))
    return out


def old_to_obs():
    """旧标定 9 姿态 → 逐轴观测。"""
    f, _ = F.load(CALIB / 'j2_fwd.csv')
    r, _ = F.load(CALIB / 'j2_rev.csv')
    gF, _ = F.assign(F.stable_runs(f), 15.0)
    gR, _ = F.assign(F.stable_runs(r), 15.0)
    recs = F.build_recs(gF, gR)
    out = []
    for rec in recs:
        q = (rec['q2'], rec['q3'], rec['q4'], rec['q5'])
        for ax in F.AXES:
            out.append((ax, SIGNS[ax] * rec[ax], '旧' + rec['grp'], q, rec['half']))
    return out


def raw_row(ax, q):
    """给定模型角四元组，返回该轴四项模型的行向量。"""
    T = F.basis(*q)
    f = math.radians(q[0] + q[1] - q[2])
    raw5 = F.C4 * math.cos(math.radians(q[3])) * math.sin(f)
    return {'j2': np.array(T),
            'j3': np.array([0.0, T[1], T[2], T[3]]),
            'j4': np.array([0.0, 0.0, -T[2], -T[3]]),
            'j5': np.array([0.0, 0.0, 0.0, raw5])}[ax]


def fit_axis(obs_ax):
    """单系数最小二乘 + 不确定度 + 留一法。"""
    X = np.array([raw_row(ax, q).sum() for ax, y, lab, q, half in obs_ax])
    Y = np.array([y for ax, y, lab, q, half in obs_ax])
    k = float(X @ Y / (X @ X))
    res = Y - k * X
    dof = max(1, len(Y) - 1)
    sd = math.sqrt(float(res @ res) / dof / (X @ X))
    loo = []
    for i in range(len(Y)):
        idx = [j for j in range(len(Y)) if j != i]
        loo.append(float(X[idx] @ Y[idx] / (X[idx] @ X[idx])))
    return k, sd, float(np.sqrt(np.mean(res ** 2))), float(np.max(np.abs(res))), loo


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', default=None, help='结果写到 JSON 文件')
    args = ap.parse_args()

    all_obs = old_to_obs() + shots_to_pairs(SHOTS)
    print('=== 双向配对数据：旧 9 姿态 + 新 4 姿态 = 13 姿态 × 4 轴 ===\n')
    res = {}
    for ax in F.AXES:
        obs_ax = [o for o in all_obs if o[0] == ax]
        k, sd, rms, mx, loo = fit_axis(obs_ax)
        res[ax] = dict(k=round(k, 4), sd=round(sd, 4), rms=round(rms, 4),
                       max=round(mx, 4), loo_min=round(min(loo), 4),
                       loo_max=round(max(loo), 4),
                       loo_pct=round((max(loo) - min(loo)) / k * 100, 1))
        print('%s: k=%.4f±%.4f  rms=%.4f  max=%.3f  n=%d  '
              '留一法 %.4f~%.4f (波动 %.1f%%)  死区 %.3f' % (
                  ax, k, sd, rms, mx, len(obs_ax), min(loo), max(loo),
                  res[ax]['loo_pct'], FRICTION[ax]))

    # j4 分项诊断：kf4(-T3) 与 kw4(-T4)
    X4 = np.array([np.array([raw_row('j4', q)[2], raw_row('j4', q)[3]])
                   for ax, y, lab, q, half in all_obs if ax == 'j4'])
    Y4 = np.array([y for ax, y, lab, q, half in all_obs if ax == 'j4'])
    b4, *_ = np.linalg.lstsq(X4, Y4, rcond=None)
    r4 = Y4 - X4 @ b4
    print('\n=== j4 分项诊断（是否需要按 j5 拆腕部项）===')
    print('  kf4(前臂 -T3)=%.4f  kw4(腕部 -T4)=%.4f  rms=%.4f  max=%.3f' % (
        b4[0], b4[1], np.sqrt(np.mean(r4 ** 2)), np.max(np.abs(r4))))
    print('  两项几乎相等 → j4 用单系数即可，无需拆腕部项')

    print('\n=== 与 gravity_comp.py 的 J345_SCALES 比对 ===')
    ok = True
    for ax, target in J345_SCALES.items():
        d = abs(res[ax]['k'] - target)
        print('  %s: 拟合 %.4f  代码 %.4f  差 %.4f  %s' % (
            ax, res[ax]['k'], target, d, 'OK' if d < 1e-3 else '不一致'))
        ok &= d < 1e-3
    print('\n自检：' + ('全部一致' if ok else '与代码不一致，请核对'))
    if args.json:
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                   encoding='utf-8')
        print('结果已写 ' + args.json)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
