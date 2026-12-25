#!/usr/bin/env python3
"""j2 四项系数重拟合（离线，不读串口、不发任何电机命令）。

与 fit_j2_terms.py 的区别
--------------------------
fit_j2_terms.py 用"姿态聚类(默认 0.8° 容差)+段内隐式配对"，对实测日志过于严格：
真实摆姿态有 ±1~2° 误差、姿态之间还夹着过渡段，0.8° 容差会把同一姿态切碎，
跨文件几乎配不上对（实测只配成 1 对）。

本工具用 2026-12-22 定案的那套流程，能从 /tmp/j2_fwd.csv + /tmp/j2_rev.csv
**精确复现**写进 gravity_comp.py 的两组系数：

  1. 去重：CSV 每时间戳 4 行（四个允许轴各一行）→ 按 time 去重；
     剔除"六轴 meas 全同"的坏帧（fwd 里有 1 行六轴同为 1.234）。
  2. 稳定段：角度变化 < 0.15° 且 ≥ 6 个采样的连续段才算一个姿态。
  3. 归类：把每段归到最近的**规划姿态**（tools/j2_pose_plan.py 的 7 组 × 镜像），
     容差 15°（欧氏距离，四轴）。
  4. 双向配对：同一规划姿态必须有 fwd 与 rev 两遍数据，段内按采样数加权平均，
     再两遍取平均 → 抵消 ±0.543 Nm 静摩擦。缺方向的姿态直接剔除。
  5. 联合最小二乘：每个(姿态, 轴) 一行，j2/j3/j4/j5 四轴联合，符号自动判定。

输出
----
  ★ 四项全自由拟合（**默认结论**，纯数据，不引用任何旧参数）  ks ku kf kw
    kw 约束拟合（--kw 1.70 等，属引入外部先验，仅供对比）      ks ku kf
    逐轴单 k（诊断各轴 38003 刻度是否一致）
    留一法（看系数稳定性）
    kw 不确定度对 j2 补偿量的实际影响
    与 gravity_comp.py 里的 J2_PRESETS 逐项比对（一致则打印 OK）

用法
----
  python fit_j2_plan.py data/j2_calib_20261222/j2_fwd.csv data/j2_calib_20261222/j2_rev.csv
  python fit_j2_plan.py fwd.csv rev.csv --tol 15 --stable-tol 0.15
  python fit_j2_plan.py fwd.csv rev.csv --kw 1.70      # 额外做 kw 约束对比（外部先验）
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# 模型四项系数（20000 随机姿态验证，闭式 vs MuJoCo 最大偏差 0.0004 Nm）
C1, C2, C3, C4 = -2.10203, -1.56797, -0.46788, +0.17983
AXES = ['j2', 'j3', 'j4', 'j5']

# 规划姿态（模型角，度）—— 与 tools/j2_pose_plan.py 保持一致
PLAN = [
    ('P1', '纯肩部，隔离 ks', (80, -80, 0, 0)),
    ('P2', '纯上臂，隔离 ku', (0, 90, 90, 0)),
    ('P3', '上臂+前臂，分离 kf', (0, 90, 0, 0)),
    ('P4', '腕项，分离 kw', (0, 90, 90, 90)),
    ('P5', '同号最大，定绝对尺度', (80, 0, 0, 0)),
    ('P6', '中值，稳健性', (45, 45, 0, 0)),
    ('P7', '折叠象限，验证当前下垂', (80, -110, 0, 0)),
]
POSES = []
for _g, _d, _p in PLAN:
    POSES.append((_g, _p))
    POSES.append((_g + "'", tuple(-x for x in _p)))

# gravity_comp.py 里写入的预设，用于自检
#   free  = 纯数据结论（默认）
#   fixed = kw 锚定为 j5 实机旧值 1.70（外部先验，仅供对比）
J2_PRESETS = {
    'free': (1.7303, 1.6450, 1.4520, 2.2564),
    'fixed': (1.7332, 1.6273, 1.4896, 1.7000),
}
FRICTION = 0.543


def basis(j2, j3, j4, j5):
    t = math.radians(j2 + j3)
    f = t - math.radians(j4)
    return np.array([C1 * math.sin(math.radians(j2)),
                     C2 * math.sin(t),
                     C3 * math.sin(f),
                     C4 * math.sin(math.radians(j5)) * math.cos(f)])


def model_ax(ax, r):
    T = basis(r['q2'], r['q3'], r['q4'], r['q5'])
    if ax == 'j2':
        return float(T.sum())
    if ax == 'j3':
        return float(T[1:].sum())
    if ax == 'j4':
        return float(-T[2] - T[3])
    return C4 * math.cos(math.radians(r['q5'])) * math.sin(
        math.radians(r['q2'] + r['q3'] - r['q4']))


def load(path):
    """读 CSV → 按时间戳去重 + 剔除六轴 meas 全同的坏帧。"""
    rows = {}
    bad = 0
    with open(path, newline='') as fh:
        for r in csv.DictReader(fh):
            d = {}
            for k, v in r.items():
                try:
                    d[k] = float(v)
                except (ValueError, TypeError):
                    d[k] = None
            if any(d.get(f'meas_j{i}') is None for i in range(1, 7)):
                continue
            if len({round(d[f'meas_j{i}'], 4) for i in range(1, 7)}) == 1:
                bad += 1          # 六轴读数完全相同 = 坏帧
                continue
            rows[round(d['time'], 3)] = d
    return [rows[k] for k in sorted(rows)], bad


def stable_runs(rows, tol=0.15, minn=6):
    """角度变化 < tol 且连续 ≥ minn 个采样 → 一个稳定段（= 一次停稳的姿态）。"""
    if not rows:
        return []
    out, cur = [], [rows[0]]
    for r in rows[1:]:
        if all(abs(r[f'q{a}_deg'] - cur[0][f'q{a}_deg']) < tol for a in (2, 3, 4, 5)):
            cur.append(r)
        else:
            out.append(cur)
            cur = [r]
    out.append(cur)
    res = []
    for s in out:
        if len(s) < minn:
            continue
        g = lambda k: float(np.mean([r[k] for r in s]))
        res.append(dict(n=len(s), q2=g('q2_deg'), q3=g('q3_deg'),
                        q4=g('q4_deg'), q5=g('q5_deg'),
                        **{ax: g(f'meas_{ax}') for ax in AXES}))
    return res


def assign(recs, tol):
    """把每段归到最近的规划姿态（四轴欧氏距离 ≤ tol）。"""
    groups = {g: [] for g, _ in POSES}
    un = []
    for r in recs:
        best, bd = None, 1e9
        for g, p in POSES:
            d = math.sqrt(sum((r[k] - p[i]) ** 2
                              for i, k in enumerate(('q2', 'q3', 'q4', 'q5'))))
            if d < bd:
                bd, best = d, g
        (groups[best] if bd <= tol else un).append((r, bd))
    return groups, un


def weighted(lst, k):
    return float(np.average([r[k] for r in lst], weights=[r['n'] for r in lst]))


def build_recs(gF, gR):
    recs = []
    for g, p in POSES:
        a = [x[0] for x in gF[g]]
        b = [x[0] for x in gR[g]]
        if not a or not b:
            continue
        recs.append(dict(
            grp=g, plan=p,
            **{k: (weighted(a, k) + weighted(b, k)) / 2 for k in ('q2', 'q3', 'q4', 'q5')},
            **{ax: (weighted(a, ax) + weighted(b, ax)) / 2 for ax in AXES},
            nf=len(a), nr=len(b),
            half=abs(weighted(a, 'j2') - weighted(b, 'j2')) / 2))
    return recs


def design(recs, signs):
    X, Y, meta = [], [], []
    for r in recs:
        T = basis(r['q2'], r['q3'], r['q4'], r['q5'])
        f = math.radians(r['q2'] + r['q3'] - r['q4'])
        for ax in AXES:
            if ax == 'j2':
                row = [T[0], T[1], T[2], T[3]]
            elif ax == 'j3':
                row = [0.0, T[1], T[2], T[3]]
            elif ax == 'j4':
                row = [0.0, 0.0, -T[2], -T[3]]
            else:
                row = [0.0, 0.0, 0.0,
                       C4 * math.cos(math.radians(r['q5'])) * math.sin(f)]
            X.append(row)
            Y.append(signs[ax] * r[ax])
            meta.append((r, ax))
    return np.array(X), np.array(Y), meta


def report(name, Xm, Y, names, drop0=False):
    Yk = Y
    if drop0:
        keep = np.any(np.abs(Xm) > 1e-12, axis=1)
        Xm, Yk = Xm[keep], Y[keep]
    sv = np.linalg.svd(Xm, compute_uv=False)
    beta, *_ = np.linalg.lstsq(Xm, Yk, rcond=None)
    res = Yk - Xm @ beta
    rms = float(np.sqrt(np.mean(res ** 2)))
    dof = max(1, len(Yk) - Xm.shape[1])
    s2 = float(res @ res) / dof
    sd = np.sqrt(np.diag(np.linalg.inv(Xm.T @ Xm) * s2))
    print(f'  {name:24s} cond={sv[0]/sv[-1]:6.1f}  rms={rms:.4f}  '
          f'max|r|={np.max(np.abs(res)):.3f}  n={len(Yk)}')
    print('      ' + '  '.join(f'{names[i]}={beta[i]:+.4f}±{sd[i]:.4f}'
                                for i in range(Xm.shape[1])))
    return beta, sd, res, rms


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', help='正向接近的日志（gravity_comp.py --approach fwd）')
    ap.add_argument('csv2', help='反向接近的日志（--approach rev）')
    ap.add_argument('--stable-tol', type=float, default=0.15,
                    help='稳定段的角度变化容差（度），默认 0.15')
    ap.add_argument('--min-samples', type=int, default=6, help='稳定段最少采样数，默认 6')
    ap.add_argument('--tol', type=float, default=15.0,
                    help='归到规划姿态的四轴欧氏距离容差（度），默认 15')
    ap.add_argument('--kw', type=float, default=0.0,
                    help='【可选，外部先验】把 kw 固定为该值再拟合 ks/ku/kf，仅供对比；'
                         '默认 0 = 不做，纯数据四项全自由拟合即为结论')
    ap.add_argument('--json', default=None, help='把结果写到这个 JSON 文件')
    args = ap.parse_args()

    rowsF, badF = load(args.csv)
    rowsR, badR = load(args.csv2)
    F = stable_runs(rowsF, args.stable_tol, args.min_samples)
    R = stable_runs(rowsR, args.stable_tol, args.min_samples)
    print(f'正向 {len(rowsF)} 行(去重后, 剔除坏帧 {badF}) → {len(F)} 个稳定段')
    print(f'反向 {len(rowsR)} 行(去重后, 剔除坏帧 {badR}) → {len(R)} 个稳定段')

    gF, uF = assign(F, args.tol)
    gR, uR = assign(R, args.tol)
    recs = build_recs(gF, gR)
    print(f'按规划姿态归类(容差 {args.tol:g}°)：两方向都有数据的姿态 {len(recs)}/{len(POSES)}；'
          f'未归类 fwd {len(uF)} 段 / rev {len(uR)} 段\n')

    print(f"{'组':4s} {'规划(j2,j3,j4,j5)':22s} {'nf':>3} {'nr':>3} | "
          f"{'j2正':>7} {'j2反':>7} {'j2均':>7} {'半差':>6} | {'j3均':>7} {'j4均':>7} {'j5均':>7}")
    for r in recs:
        a = [x[0] for x in gF[r['grp']]]
        b = [x[0] for x in gR[r['grp']]]
        print(f"{r['grp']:4s} {str(r['plan']):22s} {r['nf']:3d} {r['nr']:3d} | "
              f"{weighted(a,'j2'):+7.3f} {weighted(b,'j2'):+7.3f} {r['j2']:+7.3f} "
              f"{r['half']:6.3f} | {r['j3']:+7.3f} {r['j4']:+7.3f} {r['j5']:+7.3f}")
    if recs:
        halves = [r['half'] for r in recs]
        print(f'\nj2 摩擦半差：均值 {np.mean(halves):.3f} Nm，最大 {max(halves):.3f} Nm'
              f'（死区半宽 ≈ {FRICTION} Nm）')
    if len(recs) < 4:
        sys.exit('\n双向配对姿态不足 4 个，无法拟合四项系数；请补采缺失方向的姿态。')

    signs = {}
    for ax in AXES:
        num = sum(r[ax] * model_ax(ax, r) for r in recs)
        signs[ax] = -1.0 if num < 0 else 1.0
    print('38003 与模型符号关系：' + ', '.join(f'{a}:{signs[a]:+.0f}' for a in AXES))

    X, Y, meta = design(recs, signs)
    print(f'\n=== 联合拟合（{len(recs)} 姿态 × {len(AXES)} 轴 = {len(Y)} 观测）===')
    raw = np.array([model_ax(ax, r) for r, ax in meta])
    report('单系数 k（对照）', raw[:, None], Y, ['k'], drop0=True)
    X2 = []
    for r, ax in meta:
        T = basis(r['q2'], r['q3'], r['q4'], r['q5'])
        down = T[1] + T[2] + T[3]
        X2.append([T[0], down] if ax == 'j2' else [0, down] if ax == 'j3'
                  else [0, -(T[2] + T[3])] if ax == 'j4' else [0, 0])
    report('ks | kd(下游合并)', np.array(X2), Y, ['ks', 'kd'], drop0=True)
    report('ks,ku,kf（丢 kw）', X[:, :3], Y, ['ks', 'ku', 'kf'], drop0=True)
    b4, sd4, res4, rms4 = report('★ ks,ku,kf,kw（四项全自由）', X, Y,
                                 ['ks', 'ku', 'kf', 'kw'])

    out = {'free': [round(float(v), 4) for v in b4],
           'rms_free': round(rms4, 4),
           'sd_free': [round(float(v), 4) for v in sd4],
           'signs': signs,
           'poses': [r['grp'] for r in recs]}

    print('\n=== 逐轴单 k（诊断各轴 38003 刻度是否一致；纯数据内部检查）===')
    single = {}
    for ax in AXES:
        idx = [i for i, (r, a) in enumerate(meta) if a == ax]
        ra = raw[idx]
        single[ax] = float(ra @ Y[idx]) / float(ra @ ra)
        print(f'  {ax}: 单 k = {single[ax]:+.4f}   |raw| 范围 '
              f'{np.min(np.abs(ra)):.3f}~{np.max(np.abs(ra)):.3f} Nm  (n={len(idx)})')
    m23 = (single['j2'] + single['j3']) / 2
    print(f'  → j5 相对 j2/j3 均值({m23:.4f}) 的刻度比 = {single["j5"]/m23:.4f}'
          f'（>1 说明 j5 的 38003 读数刻度偏高）')

    print('\n=== 留一法（去掉一个姿态重拟，看系数稳定性）===')
    print(f"{'去掉':5s} {'ks':>8} {'ku':>8} {'kf':>8} {'kw':>8} {'rms':>7}")
    loo = {k: [] for k in ('ks', 'ku', 'kf', 'kw')}
    for i, r in enumerate(recs):
        sub = [x for j, x in enumerate(recs) if j != i]
        Xs, Ys, _ = design(sub, signs)
        bs, *_ = np.linalg.lstsq(Xs, Ys, rcond=None)
        rs = Ys - Xs @ bs
        for k, v in zip(('ks', 'ku', 'kf', 'kw'), bs):
            loo[k].append(float(v))
        print(f"{r['grp']:5s} {bs[0]:+8.4f} {bs[1]:+8.4f} {bs[2]:+8.4f} "
              f"{bs[3]:+8.4f} {np.sqrt(np.mean(rs**2)):7.4f}")
    for k in ('ks', 'ku', 'kf', 'kw'):
        a = loo[k]
        print(f'  {k}: {min(a):.4f} ~ {max(a):.4f}   均值 {np.mean(a):.4f}  '
              f'相对波动 {(max(a)-min(a))/np.mean(a)*100:.1f}%')

    print('\n=== j2 轴逐姿态残差（四项自由模型）===')
    print(f"{'组':5s} {'j2实测(符号后)':>14} {'预测':>9} {'残差':>8} {'占摩擦带':>9}")
    jr = []
    for r in recs:
        T = basis(r['q2'], r['q3'], r['q4'], r['q5'])
        meas = signs['j2'] * r['j2']
        pred = float(T @ b4)
        res = meas - pred
        jr.append(res)
        print(f"{r['grp']:5s} {meas:+14.3f} {pred:+9.3f} {res:+8.3f} "
              f"{abs(res)/FRICTION*100:8.0f}%")
    print(f'  j2 轴 rms = {np.sqrt(np.mean(np.square(jr))):.4f} Nm，'
          f'最大 |残差| = {max(abs(x) for x in jr):.3f} Nm'
          f'（死区半宽 {FRICTION} Nm → {"全部在摩擦带内" if max(abs(x) for x in jr) < FRICTION else "有超出摩擦带的"}）')

    print('\n=== kw 不确定度对 j2 补偿量的实际影响（T4 满量程仅 0.18 Nm）===')
    for kw in (1.9584, 2.8537):
        bb = np.array([b4[0], b4[1], b4[2], kw])
        d = [abs(float(basis(r['q2'], r['q3'], r['q4'], r['q5']) @ bb)
                 - float(basis(r['q2'], r['q3'], r['q4'], r['q5']) @ b4)) for r in recs]
        print(f'  kw={kw:.4f} → 与自由拟合最大差 {max(d):.3f} Nm，平均差 {np.mean(d):.4f} Nm')

    if args.kw > 0:
        print(f'\n=== 【外部先验对比】把 kw 固定为 {args.kw:.4f} 再拟合 ks/ku/kf ===')
        print('  注意：kw 不是本次数据得出的，属引入外部锚定，仅供对比，不作为默认结论。')
        print(f"{'kw固定':>8} {'ks':>8} {'ku':>8} {'kf':>8} {'rms':>7} {'max':>7}")
        for kw in (1.60, 1.70, 1.80, 2.00, float(b4[3])):
            Yc = Y - kw * X[:, 3]
            b, *_ = np.linalg.lstsq(X[:, :3], Yc, rcond=None)
            rr = Yc - X[:, :3] @ b
            print(f'{kw:8.4f} {b[0]:+8.4f} {b[1]:+8.4f} {b[2]:+8.4f} '
                  f'{np.sqrt(np.mean(rr**2)):7.4f} {np.max(np.abs(rr)):7.3f}')
        Yc = Y - args.kw * X[:, 3]
        b3, sd3, res3, rms3 = report(f'kw={args.kw:.2f} 固定', X[:, :3], Yc,
                                     ['ks', 'ku', 'kf'])
        fin = [float(b3[0]), float(b3[1]), float(b3[2]), float(args.kw)]
        out['fixed'] = [round(v, 4) for v in fin]
        out['rms_fixed'] = round(rms3, 4)

    print('\n=== 与 gravity_comp.py 的 J2_PRESETS 比对 ===')
    ok = True
    d = max(abs(a - b) for a, b in zip(out['free'], J2_PRESETS['free']))
    print(f"  free (默认): 拟合 {out['free']}  代码 {list(J2_PRESETS['free'])}  "
          f"最大差 {d:.4f}  {'OK' if d < 1e-3 else '不一致'}")
    ok &= d < 1e-3
    if 'fixed' in out:
        d = max(abs(a - b) for a, b in zip(out['fixed'], J2_PRESETS['fixed']))
        print(f"  fixed(对比): 拟合 {out['fixed']}  代码 {list(J2_PRESETS['fixed'])}  "
              f"最大差 {d:.4f}  {'OK' if d < 1e-3 else '不一致'}")
        ok &= d < 1e-3

    print('\n=== 旧单系数 vs 新模型 在各姿态的补偿量 ===')
    print(f"{'姿态':26s} {'raw_j2':>8} {'旧1.596':>8} {'四项自由':>9} {'kw固定':>9}")
    for name, p in [('截图下垂(81.7,-110.8)', (81.7, -110.8, 0.1, -1.3)),
                    ('P1(80,-80)', (80, -80, 0, 0)), ('P5(80,0)', (80, 0, 0, 0)),
                    ('P6(45,45)', (45, 45, 0, 0)), ('P3(0,90,0)', (0, 90, 0, 0)),
                    ('P2(0,90,90)', (0, 90, 90, 0)),
                    ('P4(0,90,90,90)', (0, 90, 90, 90)), ('P7(80,-110)', (80, -110, 0, 0))]:
        T = basis(*p)
        fb = abs(float(T @ b4))
        fx = abs(float(T @ np.array(out['fixed']))) if 'fixed' in out else float('nan')
        print(f'{name:26s} {T.sum():+8.3f} {1.596*abs(T.sum()):8.3f} {fb:9.3f} {fx:9.3f}')

    print('\n=== 最终参数（纯数据，不引用任何旧参数）===')
    print(f"  ks={out['free'][0]:.4f}  ku={out['free'][1]:.4f}  "
          f"kf={out['free'][2]:.4f}  kw={out['free'][3]:.4f}")
    print(f"  rms={rms4:.4f} Nm  max|r|={np.max(np.abs(res4)):.3f} Nm")

    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                   encoding='utf-8')
        print(f'\n结果已写 {args.json}')
    print('\n自检：' + ('全部一致' if ok else '与代码里的预设不一致，请核对'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
