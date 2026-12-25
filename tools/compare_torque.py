#!/usr/bin/env python3
"""离线对比：模型算出的补偿力矩 vs 38003 实测保持力矩（不读串口、不发任何电机命令）。

数据来自 gravity_comp.py --dry-run --with-measured 采的 fwd/rev 两遍 CSV。
处理流程复用 tools/fit_j2_plan.py（去重 → 稳定段 → 规划姿态归类 → 双向配对抵消摩擦）。

对比约定（与 gravity_comp.py 的 dry-run 表格一致）：
  计算 = 应发补偿 = TORQUE_SIGN[轴] × (ks·T1+ku·T2+kf·T3+kw·T4)  [j2]
  实测 = 38003 原始读数（上电位置保持力矩 ≈ 重力 + 摩擦，双向配对后摩擦已抵消）
  两者在电机坐标下同号，可直接相减：残差 = 实测 − 计算
  |计算| < |实测| = 欠补（会下垂）；|计算| > |实测| = 过补（会上抬）

输出：终端对照表 + 自包含 HTML 报告（散点图 + j2 逐姿态柱状图 + 全表）。

用法：
  python tools/compare_torque.py data/j2_calib_20261222/j2_fwd.csv data/j2_calib_20261222/j2_rev.csv
  python tools/compare_torque.py fwd.csv rev.csv --preset fixed --html /tmp/cmp.html
"""
import argparse
import html
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_j2_plan as F

SIGNS = {'j2': -1.0, 'j3': 1.0, 'j4': 1.0, 'j5': 1.0}


def build_rows(csv_fwd, csv_rev, beta, tol=15.0, stable_tol=0.15, min_samples=6):
    rowsF, badF = F.load(csv_fwd)
    rowsR, badR = F.load(csv_rev)
    f = F.stable_runs(rowsF, stable_tol, min_samples)
    r = F.stable_runs(rowsR, stable_tol, min_samples)
    gF, _ = F.assign(f, tol)
    gR, _ = F.assign(r, tol)
    recs = F.build_recs(gF, gR)
    X, Y, meta = F.design(recs, SIGNS)
    pred = X @ np.asarray(beta, float)
    out = []
    for (rec, ax), p, m in zip(meta, pred, Y):
        s = SIGNS[ax]
        calc = s * float(p)      # 应发补偿（电机坐标）
        meas = s * float(m)      # 38003 原始读数
        out.append(dict(grp=rec['grp'], ax=ax, calc=calc, meas=meas,
                        resid=meas - calc,
                        pose=(rec['q2'], rec['q3'], rec['q4'], rec['q5']),
                        half=rec['half'] if ax == 'j2' else None))
    return out, len(recs), badF + badR


def svg_scatter(rows, friction):
    """散点：x=实测, y=计算, 对角线 y=x, ±摩擦带。"""
    W, H = 640, 420
    L, R, T, B = 62, 24, 34, 52
    xs = [r['meas'] for r in rows] + [r['calc'] for r in rows]
    lo, hi = min(xs + [0.0]), max(xs + [0.0])
    pad = 0.25
    lo, hi = lo - pad, hi + pad
    span = hi - lo
    sx = lambda v: L + (v - lo) / span * (W - L - R)
    sy = lambda v: H - B - (v - lo) / span * (H - T - B)
    col = {'j2': '#2563eb', 'j3': '#0d9488', 'j4': '#d97706', 'j5': '#7c3aed'}
    parts = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
             f'style="background:#fff;font-family:system-ui,sans-serif">']
    # 网格
    step = 1.0 if span < 7 else 2.0
    v = math.ceil(lo / step) * step
    while v <= hi:
        parts.append(f'<line x1="{sx(v):.1f}" y1="{T}" x2="{sx(v):.1f}" y2="{H-B}" '
                     f'stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<line x1="{L}" y1="{sy(v):.1f}" x2="{W-R}" y2="{sy(v):.1f}" '
                     f'stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{sx(v):.1f}" y="{H-B+16}" text-anchor="middle" '
                     f'font-size="11" fill="#6b7280">{v:.0f}</text>')
        parts.append(f'<text x="{L-8}" y="{sy(v)+4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="#6b7280">{v:.0f}</text>')
        v += step
    # ±摩擦带（相对 y=x）
    a, b = max(lo, lo), min(hi, hi)
    p1 = [(sx(a), sy(a + friction)), (sx(b), sy(b + friction)),
          (sx(b), sy(b - friction)), (sx(a), sy(a - friction))]
    pts = ' '.join(f'{x:.1f},{y:.1f}' for x, y in p1)
    parts.append(f'<polygon points="{pts}" fill="#fef3c7" opacity="0.65"/>')
    parts.append(f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" '
                 f'y2="{sy(hi):.1f}" stroke="#111827" stroke-width="1.4" '
                 f'stroke-dasharray="5,4"/>')
    parts.append(f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#374151"/>')
    parts.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#374151"/>')
    for r in rows:
        parts.append(f'<circle cx="{sx(r["meas"]):.1f}" cy="{sy(r["calc"]):.1f}" r="5" '
                     f'fill="{col[r["ax"]]}" opacity="0.85" stroke="#fff" stroke-width="1">'
                     f'<title>{r["grp"]} {r["ax"]}: 实测{r["meas"]:+.3f} 计算{r["calc"]:+.3f} '
                     f'残差{r["resid"]:+.3f} Nm</title></circle>')
    parts.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-10}" text-anchor="middle" '
                 f'font-size="12" fill="#374151">38003 实测力矩 (Nm)</text>')
    parts.append(f'<text x="16" y="{(T+H-B)/2:.0f}" text-anchor="middle" font-size="12" '
                 f'fill="#374151" transform="rotate(-90 16 {(T+H-B)/2:.0f})">'
                 f'模型计算补偿力矩 (Nm)</text>')
    parts.append(f'<text x="{W-R-6}" y="{T+14}" text-anchor="end" font-size="11" '
                 f'fill="#92400e">浅黄带 = |残差| ≤ {friction:.3f} Nm（j2 摩擦死区）</text>')
    parts.append('</svg>')
    return ''.join(parts)


def svg_bars(rows_j2, friction):
    """j2 逐姿态：实测 vs 计算 并排柱 + 残差标注。"""
    W = 640
    n = len(rows_j2)
    H = 300 + (0 if n <= 10 else (n - 10) * 22)
    L, R, T, B = 62, 24, 40, 60
    vals = [r[k] for r in rows_j2 for k in ('meas', 'calc')] + [0.0]
    lo, hi = min(vals) - 0.3, max(vals) + 0.3
    sy = lambda v: H - B - (v - lo) / (hi - lo) * (H - T - B)
    zero = sy(0)
    slot = (W - L - R) / max(1, n)
    bw = min(20, slot * 0.32)
    parts = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
             f'style="background:#fff;font-family:system-ui,sans-serif">']
    step = 1.0 if hi - lo < 8 else 2.0
    v = math.ceil(lo / step) * step
    while v <= hi:
        parts.append(f'<line x1="{L}" y1="{sy(v):.1f}" x2="{W-R}" y2="{sy(v):.1f}" '
                     f'stroke="#e5e7eb"/>')
        parts.append(f'<text x="{L-8}" y="{sy(v)+4:.1f}" text-anchor="end" font-size="11" '
                     f'fill="#6b7280">{v:.0f}</text>')
        v += step
    parts.append(f'<line x1="{L}" y1="{zero:.1f}" x2="{W-R}" y2="{zero:.1f}" '
                 f'stroke="#374151" stroke-width="1.2"/>')
    for i, r in enumerate(rows_j2):
        cx = L + slot * (i + 0.5)
        x1, x2 = cx - bw - 2, cx + 2
        for x, val, fill in ((x1, r['meas'], '#94a3b8'), (x2, r['calc'], '#2563eb')):
            y0, y1 = min(zero, sy(val)), max(zero, sy(val))
            parts.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw:.1f}" '
                         f'height="{max(1.0, y1-y0):.1f}" fill="{fill}" rx="2">'
                         f'<title>{r["grp"]} j2: {"实测" if fill=="#94a3b8" else "计算"} '
                         f'{val:+.3f} Nm</title></rect>')
        parts.append(f'<text x="{cx:.1f}" y="{H-B+18}" text-anchor="middle" '
                     f'font-size="11" fill="#374151">{html.escape(r["grp"])}</text>')
        res = r['resid']
        pct = abs(res) / friction * 100
        parts.append(f'<text x="{cx:.1f}" y="{H-B+34}" text-anchor="middle" '
                     f'font-size="10" fill="{"#b91c1c" if abs(res)>friction else "#6b7280"}">'
                     f'{res:+.2f}</text>')
    parts.append(f'<rect x="{L}" y="{T-22}" width="11" height="11" fill="#94a3b8"/>'
                 f'<text x="{L+16}" y="{T-12}" font-size="11" fill="#374151">38003 实测</text>'
                 f'<rect x="{L+110}" y="{T-22}" width="11" height="11" fill="#2563eb"/>'
                 f'<text x="{L+126}" y="{T-12}" font-size="11" fill="#374151">模型计算补偿</text>'
                 f'<text x="{W-R}" y="{T-12}" text-anchor="end" font-size="11" '
                 f'fill="#6b7280">姿态下方数字 = 实测−计算 (Nm)</text>')
    parts.append('</svg>')
    return ''.join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', help='正向接近 CSV（--approach fwd）')
    ap.add_argument('csv2', help='反向接近 CSV（--approach rev）')
    ap.add_argument('--preset', choices=['free', 'fixed'], default='free',
                    help='用哪组 j2 系数，默认 free（纯数据结论）')
    ap.add_argument('--terms', default=None,
                    help='直接给定 ks,ku,kf,kw 四个系数离线试算（逗号分隔），'
                         '优先级高于 --preset；只用已采 CSV 重算残差，不碰设备')
    ap.add_argument('--html', default=None,
                    help='HTML 报告输出路径；默认写在 CSV 同目录 torque_compare.html')
    ap.add_argument('--friction', type=float, default=F.FRICTION,
                    help='j2 静摩擦死区半宽，默认 0.543 Nm')
    args = ap.parse_args()

    if args.terms:
        try:
            vals = [float(x) for x in args.terms.split(',') if x.strip()]
        except ValueError:
            ap.error('--terms 必须是 4 个数字，逗号分隔')
        if len(vals) != 4:
            ap.error(f'--terms 需要 4 个系数 ks,ku,kf,kw，实得 {len(vals)} 个')
        beta = tuple(vals)
        src = 'custom(--terms)'
    else:
        beta = F.J2_PRESETS[args.preset]
        src = args.preset
    rows, npose, bad = build_rows(args.csv, args.csv2, beta)
    if not rows:
        print('没有配对的稳定姿态，无法对比'); return 1
    res = np.array([r['resid'] for r in rows])
    rms = float(np.sqrt(np.mean(res ** 2)))
    mx = float(np.max(np.abs(res)))
    out_ok = sum(abs(r['resid']) <= args.friction for r in rows)

    print(f'系数 {src}: ks={beta[0]:.4f} ku={beta[1]:.4f} '
          f'kf={beta[2]:.4f} kw={beta[3]:.4f}')
    print(f'{npose} 个双向配对姿态 × 4 轴 = {len(rows)} 观测（剔除坏帧 {bad}）')
    print(f'rms={rms:.4f} Nm  max|残差|={mx:.3f} Nm  '
          f'落在 ±{args.friction:.3f} 摩擦带内 {out_ok}/{len(rows)}')
    print(f"\n{'姿态':6s} {'轴':4s} {'模型计算':>10} {'38003实测':>10} "
          f"{'残差(实-算)':>12} {'|残差|/摩擦带':>13}")
    print('-' * 62)
    for r in rows:
        print(f"{r['grp']:6s} {r['ax']:4s} {r['calc']:+10.3f} {r['meas']:+10.3f} "
              f"{r['resid']:+12.3f} {abs(r['resid'])/args.friction*100:12.0f}%")

    out_html = Path(args.html) if args.html else Path(args.csv).parent / 'torque_compare.html'
    tr = []
    for r in rows:
        pct = abs(r['resid']) / args.friction * 100
        flag = '欠补' if abs(r['calc']) < abs(r['meas']) - 0.01 else (
            '过补' if abs(r['calc']) > abs(r['meas']) + 0.01 else '平衡')
        cls = ' style="background:#fef2f2;color:#b91c1c"' if pct > 100 else ''
        tr.append(f'<tr><td>{html.escape(r["grp"])}</td><td>{r["ax"]}</td>'
                  f'<td>{r["calc"]:+.3f}</td><td>{r["meas"]:+.3f}</td>'
                  f'<td>{r["resid"]:+.3f}</td><td{cls}>{pct:.0f}%</td>'
                  f'<td>{flag}</td></tr>')
    doc = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>计算力矩 vs 实测力矩</title><style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:980px;margin:24px auto;
padding:0 20px;color:#111827;background:#fafafa}}
h1{{font-size:20px;margin:0 0 6px}} h2{{font-size:15px;margin:26px 0 8px}}
p,li{{font-size:13px;line-height:1.6;color:#374151}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:14px;margin:12px 0}}
.kv{{display:flex;gap:24px;flex-wrap:wrap;font-size:13px}}
.kv b{{color:#111827}} table{{border-collapse:collapse;width:100%;font-size:12px;background:#fff}}
th,td{{border-bottom:1px solid #e5e7eb;padding:5px 8px;text-align:right}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2),th:last-child,td:last-child{{text-align:left}}
th{{background:#f3f4f6;font-weight:600}} .note{{font-size:12px;color:#6b7280}}
</style></head><body>
<h1>j2 模型计算力矩 vs 38003 实测力矩</h1>
<p class="note">离线对比（未发任何电机命令）· 数据：双向接近配对 {npose} 姿态 × 4 轴 ·
{src} · ks={beta[0]:.4f} ku={beta[1]:.4f} kf={beta[2]:.4f} kw={beta[3]:.4f}</p>
<div class="card"><div class="kv">
<span>rms 残差 <b>{rms:.4f} Nm</b></span>
<span>最大 |残差| <b>{mx:.3f} Nm</b></span>
<span>摩擦死区 ±<b>{args.friction:.3f} Nm</b></span>
<span>落在死区内 <b>{out_ok}/{len(rows)}</b></span>
</div></div>
<h2>1. 全部四轴：计算 vs 实测散点</h2>
<div class="card">{svg_scatter(rows, args.friction)}</div>
<h2>2. j2 轴逐姿态对比</h2>
<div class="card">{svg_bars([r for r in rows if r['ax']=='j2'], args.friction)}</div>
<h2>3. 逐条对照表</h2>
<div class="card"><table><thead><tr><th>姿态</th><th>轴</th><th>模型计算 (Nm)</th>
<th>38003 实测 (Nm)</th><th>残差 实测−计算</th><th>|残差|/摩擦带</th><th>判断</th>
</tr></thead><tbody>{''.join(tr)}</tbody></table>
<p class="note">「模型计算」= 应发补偿（电机坐标），与脚本 dry-run 表格「应发补偿」同列；
「38003 实测」= 上电位置保持力矩（≈ 重力+摩擦），正/反双向配对取平均已抵消静摩擦。
残差按幅值判断：|计算|&lt;|实测| 为欠补（会下垂），|计算|&gt;|实测| 为过补（会上抬）。
红底行 = |残差| 超出 j2 摩擦死区。</p></div>
</body></html>'''
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding='utf-8')
    print(f'\nHTML 报告: {out_html}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
