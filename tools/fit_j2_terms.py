#!/usr/bin/env python3
"""j2 重力补偿分项重拟合（离线，不读串口、不发任何电机命令）。

⚠️ 2026-12-22 起推荐用 tools/fit_j2_plan.py
--------------------------------------------
本工具的默认流程（0.8° 姿态聚类 + 段内隐式配对）对真实摆姿态的日志过于严格：
姿态有 ±1~2° 误差、姿态间还夹着过渡段，0.8° 容差会把同一姿态切碎，跨文件几乎
配不上对（实测 549/245 行只配成 1 对），拟合出的系数与实际标定不一致。

fit_j2_plan.py 改用「稳定段提取 + 按规划姿态归类(15° 容差) + 跨文件双向配对」，
能**精确复现**已写入 gravity_comp.py 的 J2_PRESETS：
    fixed: ks=1.7332 ku=1.6273 kf=1.4896 kw=1.7000
    free : ks=1.7303 ku=1.6450 kf=1.4520 kw=2.2564
本工具保留作为通用/探索性拟合（可只看 j2、可用 --anchor 定实机尺度）。

背景
----
旧做法是"单系数 k × MuJoCo qfrc_bias"。2026-12-21 实机在折叠象限 100% 仍下垂，
说明单 k 不够。本工具改用**四项物理分解**（已用 20000 个随机姿态验证，闭式 vs
MuJoCo 最大偏差 0.0004 Nm）：

    raw_j2 = T1 + T2 + T3 + T4
      T1 = -2.10203 * sin(j2)                    肩部连杆
      T2 = -1.56797 * sin(j2+j3)                 上臂
      T3 = -0.46788 * sin(j2+j3-j4)              前臂
      T4 = +0.17983 * sin(j5)*cos(j2+j3-j4)      腕部
    raw_j3 = T2 + T3 + T4
    raw_j4 = -T3 - T4
    raw_j5 = +0.17983 * cos(j5) * sin(j2+j3-j4)
    raw_j1 = 0,  raw_j6 ≈ 0

真实机械臂的每一项都可能有自己的倍率（URDF 漏件/第 7 轴未建模等），所以拟合
    tau_meas = ks*T1 + ku*T2 + kf*T3 + kw*T4
而不是单 k。系数物理含义 = 该连杆"真实质量矩 / 模型质量矩"。

为什么必须用 38003 的双向接近配对
--------------------------------
38003 是"上电位置保持力矩" = 重力 ± 静摩擦。单向接近会带 ±0.54 Nm 的摩擦偏置。
必须在同一目标姿态**从两个方向各接近一次**，取两次平均，摩擦才抵消。
本工具把同一姿态的多次采样聚成一段，段内再按"接近方向"配对（见 --pair-tol）。

两阶段定标（关键）
------------------
阶段 A（dry-run，只读）：本工具拟合出 ks:ku:kf:kw 的**比值**。
   注意 j2 的 38003 读数刻度比 j3 偏高约 11%，所以 dry-run 的绝对值不可直接写入控制。
阶段 B（实机）：在 P5（同号最大力矩）用 V 键找实机中性点，得到一个绝对尺度 s，
   最终系数 = s * (ks, ku, kf, kw)。本工具提供 --anchor 传入该尺度。

用法
----
  # 阶段 A：拟合（读 gravity_comp.py --dry-run --with-measured 写出的 CSV）
  python fit_j2_terms.py /tmp/j2_new.csv

  # 只用 j2 测量（数据里其它轴 meas 为空时）
  python fit_j2_terms.py /tmp/j2_new.csv --axes j2

  # 阶段 B：把实机中性尺度折进去，输出可直接粘贴的系数
  python fit_j2_terms.py /tmp/j2_new.csv --anchor-pose 80,0,0,0 --anchor-torque 4.075
"""
import argparse
import csv
import math
import sys

import numpy as np

# 模型四项系数（由 MuJoCo qfrc_bias 精确拟合得到，20000 姿态最大偏差 0.0004 Nm）
C_SHOULDER = -2.10203
C_UPPER = -1.56797
C_FOREARM = -0.46788
C_WRIST = +0.17983
TERM_NAMES = ['ks(肩)', 'ku(上臂)', 'kf(前臂)', 'kw(腕)']


def basis(j2, j3, j4, j5):
    """返回 (T1, T2, T3, T4) 四个模型分项（Nm）。角度单位：度。"""
    t = math.radians(j2 + j3)
    f = t - math.radians(j4)
    return np.array([
        C_SHOULDER * math.sin(math.radians(j2)),
        C_UPPER * math.sin(t),
        C_FOREARM * math.sin(f),
        C_WRIST * math.sin(math.radians(j5)) * math.cos(f),
    ])


def model_raw(j2, j3, j4, j5):
    """闭式模型重力矩（各轴）。"""
    T1, T2, T3, T4 = basis(j2, j3, j4, j5)
    f = math.radians(j2 + j3 - j4)
    return {
        'j1': 0.0,
        'j2': T1 + T2 + T3 + T4,
        'j3': T2 + T3 + T4,
        'j4': -T3 - T4,
        'j5': C_WRIST * math.cos(math.radians(j5)) * math.sin(f),
        'j6': 0.0,
    }


def load_rows(path):
    rows = []
    with open(path, newline='') as fh:
        for r in csv.DictReader(fh):
            d = {}
            for k, v in r.items():
                if k is None:
                    continue
                try:
                    d[k] = float(v)
                except (ValueError, TypeError):
                    d[k] = None
            rows.append(d)
    return rows


def segment(rows, tol=0.8):
    """按 (q2,q3,q4,q5) 聚类成段；同一目标姿态的多次接近会落在同一段。"""
    segs = []
    for r in rows:
        if any(r.get(k) is None for k in ('q2_deg', 'q3_deg', 'q4_deg', 'q5_deg')):
            continue
        key = (r['q2_deg'], r['q3_deg'], r['q4_deg'], r['q5_deg'])
        for s in segs:
            k0 = s[0]['_key']
            if all(abs(key[i] - k0[i]) < tol for i in range(4)):
                s.append(r)
                break
        else:
            r['_key'] = key
            segs.append([r])
    return segs


def summarize(segs, pair_tol=0.25):
    """每段 → 一条记录。

    配对（抵消 ±0.543 Nm 静摩擦）有两种来源：
      1. 显式：--csv2 传入"反方向接近"的第二份日志，按姿态跨文件配对（推荐，最可靠）。
      2. 隐式：同一段内四轴角度跨度 > pair_tol，说明两个方向接近的采样都落在同一段，
         按"角度偏离段均值"的符号分成两簇，各取均值再平均。
    两者都没有时整段取均值 → 结果含摩擦偏置，工具会标注"单向"。
    """
    out = []
    for s in segs:
        g = lambda k: float(np.mean([r[k] for r in s if r.get(k) is not None])) \
            if any(r.get(k) is not None for r in s) else None
        rec = {
            'n': len(s),
            'q2': g('q2_deg'), 'q3': g('q3_deg'), 'q4': g('q4_deg'), 'q5': g('q5_deg'),
            'src': s[0].get('_src', 'A'),
        }
        # 四轴角度跨度（任一轴跨度大即视为双向接近）
        span = 0.0
        for k in ('q2_deg', 'q3_deg', 'q4_deg', 'q5_deg'):
            vals = [r[k] for r in s if r.get(k) is not None]
            if vals:
                span = max(span, max(vals) - min(vals))
        rec['span'] = span
        rec['paired'] = False
        rec['pair_src'] = '单向'
        for ax in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6'):
            vals = [r[f'meas_{ax}'] for r in s if r.get(f'meas_{ax}') is not None]
            if not vals:
                rec[ax] = None
                continue
            rec[ax] = float(np.mean(vals))
            rec.setdefault('_per_axis', {})[ax] = vals
        if span > pair_tol and len(s) >= 4:
            # 隐式配对：以 q2 相对段均值的偏离符号分两簇
            q2m = rec['q2']
            lo = [r for r in s if r['q2_deg'] <= q2m]
            hi = [r for r in s if r['q2_deg'] > q2m]
            if lo and hi:
                ok = True
                for ax in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6'):
                    a = [r[f'meas_{ax}'] for r in lo if r.get(f'meas_{ax}') is not None]
                    b = [r[f'meas_{ax}'] for r in hi if r.get(f'meas_{ax}') is not None]
                    if a and b:
                        rec[ax] = (float(np.mean(a)) + float(np.mean(b))) / 2
                    elif a or b:
                        ok = False
                if ok:
                    rec['paired'] = True
                    rec['pair_src'] = '段内双向'
        out.append(rec)
    return out


def pair_across_files(recs_a, recs_b, tol=1.5):
    """把两份日志（正向接近 / 反向接近）中姿态相同的段配对，各轴取两次均值。

    返回 (配对后的记录列表, 未配对记录列表)。
    """
    used_b = set()
    paired, unpaired = [], []
    for a in recs_a:
        best = None
        for i, b in enumerate(recs_b):
            if i in used_b:
                continue
            if all(abs(a[k] - b[k]) < tol for k in ('q2', 'q3', 'q4', 'q5')):
                best = i
                break
        if best is None:
            unpaired.append(a)
            continue
        used_b.add(best)
        b = recs_b[best]
        rec = {'n': a['n'] + b['n'], 'q2': (a['q2'] + b['q2']) / 2,
               'q3': (a['q3'] + b['q3']) / 2, 'q4': (a['q4'] + b['q4']) / 2,
               'q5': (a['q5'] + b['q5']) / 2,
               'span': 0.0, 'paired': True, 'pair_src': '跨文件双向', 'src': 'A+B'}
        for ax in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6'):
            if a[ax] is None or b[ax] is None:
                rec[ax] = None
            else:
                rec[ax] = (a[ax] + b[ax]) / 2
        paired.append(rec)
    for i, b in enumerate(recs_b):
        if i not in used_b:
            unpaired.append(b)
    return paired, unpaired


def build_design(recs, axes):
    """构造联合最小二乘设计矩阵与观测向量。

    每个 (姿态, 轴) 贡献一行：系数向量是该项在该轴上的投影。
    38003 与 qfrc_bias 的符号关系逐轴自动判定（取使相关系数为正的方向）。
    """
    X, Y, meta = [], [], []
    # 先判符号
    signs = {}
    for ax in axes:
        num = den = 0.0
        for rc in recs:
            if rc[ax] is None:
                continue
            m = model_raw(rc['q2'], rc['q3'], rc['q4'], rc['q5'])[ax]
            num += rc[ax] * m
            den += m * m
        signs[ax] = -1.0 if num < 0 else 1.0
    for rc in recs:
        T = basis(rc['q2'], rc['q3'], rc['q4'], rc['q5'])
        for ax in axes:
            if rc[ax] is None:
                continue
            f = math.radians(rc['q2'] + rc['q3'] - rc['q4'])
            if ax == 'j2':
                row = [T[0], T[1], T[2], T[3]]
            elif ax == 'j3':
                row = [0.0, T[1], T[2], T[3]]
            elif ax == 'j4':
                row = [0.0, 0.0, -T[2], -T[3]]
            elif ax == 'j5':
                row = [0.0, 0.0, 0.0,
                       C_WRIST * math.cos(math.radians(rc['q5'])) * math.sin(f)]
            else:
                continue
            X.append(row)
            Y.append(signs[ax] * rc[ax])
            meta.append((rc, ax))
    return np.array(X), np.array(Y), signs, meta


def fit_report(X, Y, k, label, names=None, drop_zero_rows=False):
    """最小二乘拟合前 k 列，打印条件数 / rms / 系数±标准差。

    drop_zero_rows: 丢掉设计矩阵整行为 0 的观测（例如双系数模型下的 j5 行），
                    否则它们会白白计入 rms。
    """
    names = names or TERM_NAMES
    Xk = X[:, :k]
    Yk = Y
    if drop_zero_rows:
        keep = np.any(np.abs(Xk) > 1e-12, axis=1)
        Xk, Yk = Xk[keep], Yk[keep]
    sv = np.linalg.svd(Xk, compute_uv=False)
    beta, *_ = np.linalg.lstsq(Xk, Yk, rcond=None)
    res = Yk - Xk @ beta
    rms = float(np.sqrt(np.mean(res ** 2)))
    dof = max(1, len(Yk) - k)
    s2 = float(res @ res) / dof
    try:
        cov = np.linalg.inv(Xk.T @ Xk) * s2
        sd = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        sd = np.full(k, float('nan'))
    print(f'  {label:28s} cond={sv[0] / sv[-1]:7.1f}  rms={rms:.4f} Nm  '
          f'max|r|={np.max(np.abs(res)):.3f}  (n={len(Yk)})')
    print('      ' + '  '.join(f'{names[i]}={beta[i]:+.4f}±{sd[i]:.4f}'
                                for i in range(k)))
    return beta, sd, res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', help='gravity_comp.py --dry-run --with-measured 写出的 CSV（正向接近）')
    ap.add_argument('--csv2', default=None,
                    help='第二份日志：同一批姿态**从反方向接近**再采一遍。'
                         '给定时按姿态跨文件配对取平均，抵消 ±0.543Nm 静摩擦（推荐）。')
    ap.add_argument('--axes', default='j2,j3,j4,j5',
                    help='参与拟合的轴（逗号分隔）。只有 j2 有数据时填 j2')
    ap.add_argument('--tol', type=float, default=0.8, help='姿态聚类容差（度）')
    ap.add_argument('--pair-tol', type=float, default=0.25,
                    help='段内四轴角度跨度超过该值视为双向接近并配对')
    ap.add_argument('--anchor-pose', default=None,
                    help='实机中性点姿态 j2,j3,j4,j5（度，模型角）')
    ap.add_argument('--anchor-torque', type=float, default=None,
                    help='该姿态实机中性所需力矩绝对值（Nm）')
    ap.add_argument('--no-table', action='store_true', help='不打印逐段表')
    args = ap.parse_args()

    axes = [a.strip() for a in args.axes.split(',') if a.strip()]
    rows = load_rows(args.csv)
    if not rows:
        sys.exit('CSV 为空或无法解析')
    for r in rows:
        r['_src'] = 'A'
    segs = segment(rows, args.tol)
    recs = summarize(segs, args.pair_tol)
    print(f'读入 {len(rows)} 行 → {len(segs)} 段（姿态聚类容差 {args.tol}°）')

    if args.csv2:
        rows2 = load_rows(args.csv2)
        if not rows2:
            sys.exit('--csv2 为空或无法解析')
        for r in rows2:
            r['_src'] = 'B'
        segs2 = segment(rows2, args.tol)
        recs2 = summarize(segs2, args.pair_tol)
        print(f'第二份日志 {len(rows2)} 行 → {len(segs2)} 段')
        recs, unpaired = pair_across_files(recs, recs2, tol=max(1.5, args.tol * 2))
        print(f'跨文件配对成功 {len(recs)} 个姿态；未配对 {len(unpaired)} 段（将按单向参与，'
              f'若占比高请检查两份日志的姿态是否一致）')
        if unpaired:
            recs = recs + unpaired
    paired = sum(1 for r in recs if r['paired'])
    print(f'参与拟合 {len(recs)} 段：双向配对 {paired} 段，单向（含摩擦偏置）{len(recs) - paired} 段\n')
    if paired == 0:
        print('⚠️ 没有任何一段完成双向配对：摩擦偏置无法抵消，拟合结果会系统性偏。')
        print('   建议：同一批姿态正、反两个方向各采一遍，分别存 --csv / --csv2。\n')

    if not args.no_table:
        print(f"{'q2':>8} {'q3':>8} {'q4':>7} {'q5':>7} {'n':>4} {'配对':>10} | "
              f"{'模型raw_j2':>10} {'meas_j2':>9} {'meas_j3':>9} {'meas_j4':>9} {'meas_j5':>9}")
        for r in sorted(recs, key=lambda r: -abs(model_raw(r['q2'], r['q3'], r['q4'], r['q5'])['j2'])):
            m = model_raw(r['q2'], r['q3'], r['q4'], r['q5'])
            fm = lambda v: '     N/A' if v is None else f'{v:+9.3f}'
            print(f"{r['q2']:+8.1f} {r['q3']:+8.1f} {r['q4']:+7.1f} {r['q5']:+7.1f} "
                  f"{r['n']:4d} {r.get('pair_src', '单向'):>10} | "
                  f"{m['j2']:+10.3f} {fm(r['j2'])} {fm(r['j3'])} {fm(r['j4'])} {fm(r['j5'])}")
        print()

    X, Y, signs, meta = build_design(recs, axes)
    if len(Y) < 4:
        sys.exit('有效观测不足 4 条，无法拟合四项系数；请补采数据或用 --axes j2 降阶')
    print(f'参与拟合的观测 {len(Y)} 条（轴 {",".join(axes)}）')
    print('38003 与模型符号关系（自动判定）: ' +
          ', '.join(f'{a}:{signs[a]:+.0f}' for a in axes) + '\n')

    print('=== 模型对比（越小 rms 越好；条件数太大说明该项不可辨识）===')
    results = {}
    k1 = np.array([1.0])  # 单系数：四项合并成一个 raw
    X1 = np.array([[model_raw(rc['q2'], rc['q3'], rc['q4'], rc['q5'])[ax]]
                   for rc, ax in meta])
    results['single'] = fit_report(X1, Y, 1, '单系数 k（对照）',
                                   names=['k'], drop_zero_rows=True)
    # 双系数：ks 乘 T1，kd 乘"下游三项合并"。逐轴构造，不能直接取 X[:, :2]。
    # 注意 j4 的模型是 -T3-T4（不含 T2），j5 的模型不在 T 分解内，这两轴要按各自定义构造。
    X2 = []
    for rc, ax in meta:
        T = basis(rc['q2'], rc['q3'], rc['q4'], rc['q5'])
        down = T[1] + T[2] + T[3]
        if ax == 'j2':
            X2.append([T[0], down])
        elif ax == 'j3':
            X2.append([0.0, down])
        elif ax == 'j4':
            X2.append([0.0, -(T[2] + T[3])])
        else:
            X2.append([0.0, 0.0])     # j5 项不在 T 分解里，对双系数无贡献
    X2 = np.array(X2)
    b2, sd2, _ = fit_report(X2, Y, 2, 'ks | kd(下游三项合并)',
                            names=['ks(肩)', 'kd(下游)'], drop_zero_rows=True)
    results['2'] = (b2, sd2, None)
    results['3'] = fit_report(X, Y, 3, 'ks,ku,kf（丢弃 kw 项）', drop_zero_rows=True)
    results['4'] = fit_report(X, Y, 4, 'ks,ku,kf,kw（全四项）')

    beta, sd, res = results['4']
    print('\n=== 逐条残差（四项模型）===')
    order = np.argsort(-np.abs(res))
    print(f"{'q2':>8} {'q3':>8} {'q4':>7} {'q5':>7} {'轴':>3} {'实测':>9} {'预测':>9} {'残差':>8}")
    for i in order[:min(20, len(res))]:
        rc, ax = meta[i]
        print(f"{rc['q2']:+8.1f} {rc['q3']:+8.1f} {rc['q4']:+7.1f} {rc['q5']:+7.1f} "
              f"{ax:>3} {Y[i]:+9.3f} {X[i] @ beta:+9.3f} {res[i]:+8.3f}")

    if args.anchor_pose and args.anchor_torque is not None:
        p = [float(x) for x in args.anchor_pose.split(',')]
        T = basis(*p)
        pred = abs(float(T @ beta))
        if pred < 1e-6:
            sys.exit('anchor 姿态的模型预测为 0，无法定尺度')
        s = args.anchor_torque / pred
        print(f'\n=== 阶段 B：实机中性尺度 ===')
        print(f'  anchor 姿态 {p} → 四项模型预测 {pred:.4f} Nm，'
              f'实机中性需 {args.anchor_torque:.4f} Nm → 尺度 s = {s:.4f}')
        fin = beta * s
        print(f'  最终系数: ' + '  '.join(f'{TERM_NAMES[i]}={fin[i]:+.4f}' for i in range(4)))
        print('\n  可粘贴到 gravity_comp.py:')
        print(f"    J2_TERMS = {{'ks': {fin[0]:.4f}, 'ku': {fin[1]:.4f}, "
              f"'kf': {fin[2]:.4f}, 'kw': {fin[3]:.4f}}}")
    else:
        print('\n（未给 --anchor-pose/--anchor-torque：以上仅为 dry-run 比值，'
              '绝对值不可直接写入控制）')


if __name__ == '__main__':
    main()
