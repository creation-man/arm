#!/usr/bin/env python3
"""打印 j2 重拟合的标准姿态表（14 个姿态 = 7 组 × 镜像），含模型角/电机角/预期模型力矩。

纯离线计算，不读串口、不发任何电机命令。
角度约定：模型角 = sign × (电机角 - offset)，见 config/joint_mapping.yaml。

用法:
  python j2_pose_plan.py                 # 打印全部 14 个姿态
  python j2_pose_plan.py --only P1,P5    # 只看某几组
  python j2_pose_plan.py --motor         # 只打印电机角（摆姿态时对照用）
  python j2_pose_plan.py --approach fwd  # 只打印"正向采集"那一遍的电机角 + 可直接粘贴的命令
  python j2_pose_plan.py --approach rev  # 只打印"反向采集"那一遍的电机角 + 可直接粘贴的命令
"""
import argparse
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# 四项模型系数（20000 随机姿态验证，闭式 vs MuJoCo 最大偏差 0.0004 Nm）
C_T1 = -2.10203   # 肩部连杆  sin(j2)
C_T2 = -1.56797   # 上臂      sin(j2+j3)
C_T3 = -0.46788   # 前臂      sin(j2+j3-j4)
C_T4 = +0.17983   # 腕部      sin(j5)*cos(j2+j3-j4)

# (组号, 用途, (j2, j3, j4, j5))  —— 模型角，单位度
PLAN = [
    ('P1', '纯肩部，隔离 ks',        (80, -80,   0,   0)),
    ('P2', '纯上臂，隔离 ku',        (0,   90,  90,   0)),
    ('P3', '上臂+前臂，分离 kf',      (0,   90,   0,   0)),
    ('P4', '腕项，分离 kw',          (0,   90,  90,  90)),
    ('P5', '同号最大，定绝对尺度',     (80,   0,   0,   0)),
    ('P6', '中值，稳健性',            (45,  45,   0,   0)),
    ('P7', '折叠象限，验证当前下垂',   (80, -110,  0,   0)),
]
FRICTION = 0.543   # j2 实测静摩擦死区半宽 Nm


def terms(j2, j3, j4, j5):
    t = math.radians(j2 + j3)
    f = t - math.radians(j4)
    return (C_T1 * math.sin(math.radians(j2)),
            C_T2 * math.sin(t),
            C_T3 * math.sin(f),
            C_T4 * math.sin(math.radians(j5)) * math.cos(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', default=None, help='只打印这些组，逗号分隔，如 P1,P5')
    ap.add_argument('--motor', action='store_true', help='只打印电机角（摆姿态对照用）')
    ap.add_argument('--approach', choices=['fwd', 'rev'], default=None,
                    help='fwd=正向采集那一遍（各轴都从"目标电机角−8°"一侧递增推到目标）；'
                         'rev=反向采集那一遍（各轴都从"目标电机角+8°"一侧递减拉回目标）。'
                         '给定时打印该遍的目标电机角 + 预摆点 + 可直接粘贴的采集命令。')
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / 'config/joint_mapping.yaml').read_text())['dr_mirror']
    jmap = {j['name']: j for j in cfg['joints']}

    def to_motor(name, model_deg):
        j = jmap[name]
        s = float(j.get('sign', 1))
        off = float(j.get('offset_deg', 0.0))
        return s * model_deg + off        # 由 model = sign*(motor-offset) 反解

    only = {s.strip() for s in args.only.split(',')} if args.only else None

    rows = []
    for gid, desc, p in PLAN:
        if only and gid not in only:
            continue
        rows.append((gid, desc, p))
        rows.append((gid + "'", desc + '（镜像）', tuple(-x for x in p)))

    if args.approach:
        pre = -8.0 if args.approach == 'fwd' else +8.0
        tag = '正向采集（fwd）' if args.approach == 'fwd' else '反向采集（rev）'
        print(f'=== {tag}：目标电机角 + 预摆点 ===')
        print(f'每个姿态都先摆到"预摆点"，再{"递增推到" if args.approach == "fwd" else "递减拉回"}目标，'
              f'让该姿态的最后一个动作方向在整遍采集中保持一致。')
        print(f'{"组":4s} {"用途":22s} | '
              f'{"目标j2":>8s} {"目标j3":>8s} {"目标j4":>8s} {"目标j5":>8s} | '
              f'{"预摆j2":>8s} {"预摆j3":>8s} {"预摆j4":>8s} {"预摆j5":>8s} | {"raw_j2":>8s}')
        for gid, desc, p in rows:
            m = [to_motor(n, v) for n, v in zip(('j2', 'j3', 'j4', 'j5'), p)]
            raw2 = sum(terms(*p))
            print(f'{gid:4s} {desc[:22]:22s} | '
                  f'{m[0]:+8.2f} {m[1]:+8.2f} {m[2]:+8.2f} {m[3]:+8.2f} | '
                  f'{m[0]+pre:+8.2f} {m[1]+pre:+8.2f} {m[2]+pre:+8.2f} {m[3]+pre:+8.2f} | '
                  f'{raw2:+8.3f}')
        print()
        print(f'采集命令（dry-run 只读，不发任何帧；日志自动写 /tmp/j2_{args.approach}.csv）：')
        print('python scripts/gravity_comp.py '
              f'--joints j2,j3,j4,j5 --dry-run --with-measured --approach {args.approach}')
        print()
        print('注意：')
        print('  1. 预摆点只是"从哪一侧进"的引导，±8° 即可；到位后必须**停稳 5~10 秒**再换下一个姿态。')
        print('  2. 角度不用精确，±2° 无妨（拟合用的是 38001 实测角度，不是目标值）。')
        print('  3. j4/j5 必须真的摆到位（这是分离 kf/kw 的唯一依据）。')
        print('  4. 另一遍用 --approach '
              + ('rev' if args.approach == 'fwd' else 'fwd')
              + ' 采，命令与日志文件完全独立。')
        return

    if args.motor:
        print(f"{'组':4s} {'电机j2':>9s} {'电机j3':>9s} {'电机j4':>9s} {'电机j5':>9s}")
        for gid, desc, p in rows:
            m = [to_motor(n, v) for n, v in zip(('j2', 'j3', 'j4', 'j5'), p)]
            print(f"{gid:4s} {m[0]:+9.2f} {m[1]:+9.2f} {m[2]:+9.2f} {m[3]:+9.2f}")
        return

    print(f"{'组':4s} {'用途':24s} {'j2':>5s} {'j3':>5s} {'j4':>5s} {'j5':>5s} | "
          f"{'T1肩':>7s} {'T2上臂':>7s} {'T3前臂':>7s} {'T4腕':>7s} | "
          f"{'raw_j2':>8s} {'raw_j3':>8s} {'摩擦占比':>8s}")
    for gid, desc, p in rows:
        t = terms(*p)
        raw2 = sum(t)
        raw3 = sum(t[1:])
        pct = FRICTION / abs(raw2) * 100 if abs(raw2) > 1e-9 else float('inf')
        print(f"{gid:4s} {desc:24s} {p[0]:+5.0f} {p[1]:+5.0f} {p[2]:+5.0f} {p[3]:+5.0f} | "
              f"{t[0]:+7.3f} {t[1]:+7.3f} {t[2]:+7.3f} {t[3]:+7.3f} | "
              f"{raw2:+8.3f} {raw3:+8.3f} {pct:7.0f}%")

    print('\n摆姿态须知：')
    print('  1. 上表是**模型角**；电机角 = sign×模型角 + offset（j2 的 sign=-1，其余 sign=+1、offset=0）。')
    print('     敲 `python j2_pose_plan.py --motor` 直接看电机角。')
    print('  2. 每个姿态必须**从两个方向各接近一次**（先从正向摆过头再回来、再从负向摆过头再回来），')
    print('     让两次的 38003 读数都落进同一段，工具会自动配对取平均抵消 ±0.543Nm 静摩擦。')
    print('  3. j4/j5 必须真的摆到位（旧数据 j4 全在 ±14°、j5 全在 ±10°，导致 kf/kw 完全不可辨识）。')
    print('  4. 采集用 dry-run 只读模式（不发任何帧），正/反两个方向各采一遍、日志分开存：')
    print('     python scripts/gravity_comp.py \\')
    print('         --joints j2,j3,j4,j5 --dry-run --with-measured --approach fwd')
    print('     python scripts/gravity_comp.py \\')
    print('         --joints j2,j3,j4,j5 --dry-run --with-measured --approach rev')
    print('  5. 拟合（推荐 fit_j2_plan.py：稳定段 + 按规划姿态归类 + 双向配对，')
    print('     能复现 gravity_comp.py 里已写入的 J2_PRESETS）：')
    print('     python tools/fit_j2_plan.py /tmp/j2_fwd.csv /tmp/j2_rev.csv')
    print('     2026-12-22 的标定数据已存档在 data/j2_calib_20261222/。')


if __name__ == '__main__':
    main()
