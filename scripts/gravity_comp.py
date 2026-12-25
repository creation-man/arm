#!/usr/bin/env python3
"""重力补偿控制器（纯力矩模式 0x01D），支持单轴与多轴同时补偿。

原理：实时读关节角 -> MuJoCo qfrc_bias(重力矩) -> sign 映射 -> 0x01D 下发目标扭矩。

多轴模式（--joints j2,j3,j4,j5）：
  - 每轴独立状态：未切入(上电位置锁定) / 已切入力矩模式 / 已切出(持续 0 力矩=全软)
  - 数字键 1~6 逐轴切入/切出；切入时补偿量 RAMP_S 秒渐入，避免力矩阶跃
  - 主 gain 仍是单一标量（安全斜坡），每轴再乘 AXIS_TRIM（该轴实机已验证的中性 gain）
  - 关键限制：一旦某轴进入过力矩模式，就回不到位置锁定，只能保持 0 力矩（全软）；
    要恢复锁定必须重新上电。所以"切出"= 该轴全软，不是"锁回去"。

安全机制：
  - 真实模式启动时不发任何帧：所有轴保持上电位置锁定，gain=0，全部轴未切入
  - 真实模式 gain 永远从 0 起步，只能按键 + - 手动上调；--gain 仅允许 dry-run
  - 每轴扭矩独立限幅 TORQUE_LIMITS（Nm）
  - 可选 --kd：速度阻尼，静止时之力矩为 0；不产生位置刚度，不会顶限位
  - 可选 --bias：焦点轴的静态偏置（限幅 ±0.6 Nm），随 gain 一起缩放，gain=0 时仍为 0
  - 绝不引入 Kp 位置环：L 键/位置冻结已移除，不切位置模式，避免弹回撞限位
  - Q/退出为"纯释放"：不锁定不急停，交给用户手扶
  - 某轴读取失败立即转入软释放

按键：G=使能/暂停，1~6=逐轴切入/切出，+/-=调gain(±5%)，B/N=调焦点轴bias(±0.05Nm)，
      C/V=比例，T/Y=对焦点轴注入测试力矩，Q=纯释放

其他轴策略（二选一）：
  默认         ：其他轴持续发 0 力矩帧（全软，需手扶/绑带固定）
  --hold-others：其他轴完全不发帧，保持上电位置锁定；只有已切入的轴切力矩模式。
                 适用于单轴/多轴验证：其他轴不用手扶、不碰位置模式切换，避免弹回。
                 注意：必须先重新上电，让所有轴处于上电位置锁定状态再运行。
"""
import argparse
import math
import os
import select
import struct
import sys
import termios
import threading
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

# 串口设备路径：可用环境变量 GRAVITY_PORT 或 --port 覆盖（不同机器/USB 口 ID 不同）
PORT = os.environ.get('GRAVITY_PORT', '/dev/serial/by-id/usb-Dr-Tech_DR-USB_CAN_87949F8F174B-if00')
ADAPTER_HEAD = bytes.fromhex('aa0000080000')
RATE_HZ = 15.0
TEST_TORQUE = 0.25        # 手动注入测试扭矩 Nm（T/Y 键，开关式持续）
# 每轴扭矩限幅 Nm（略高于该轴最大重力矩：j2≈3.3 j3≈1.6 j4≈0.45）
TORQUE_LIMITS = {'j1': 8.0, 'j2': 8.0, 'j3': 8.0,   # PDA-12-57 额定~12Nm
                 'j4': 4.0, 'j5': 4.0,              # PDA-05-57 额定~5Nm
                 'j6': 2.0}                         # PDA-01-45 额定1Nm/堵转3Nm
# 力矩方向覆盖表：塌落试验发现某轴方向反了就改成 -1
# j2: 38003 反馈与 qfrc_bias 系统性反号，实测确认取 -1
TORQUE_SIGN = {'j1': 1, 'j2': -1, 'j3': 1, 'j4': 1, 'j5': 1, 'j6': 1}
# 质量/重力辨识倍率：多姿态拟合 τ_meas = k·qfrc_bias（URDF 漏件导致模型质量偏小）
# j2: 21 点两轮独立拟合 k≈1.68（旧14点1.666 / 新7点1.672），残差 RMS 0.33 Nm
# j3: 50 行(25姿态)拟合 k≈1.67（无偏置1.666 / 按姿态1.640 / 带偏置1.642），与 j2 一致→全链均匀偏轻
# j3 符号: 38003 反馈与 qfrc_bias 同号，TORQUE_SIGN['j3']=+1 保持不变
# j5: 双向接近配对 j4=-90 侧 k≈1.51、+90 侧 k≈1.70；2026-12-19 用户选择取 1.70，
#     使 +90 侧实机 100% 时净力矩≈0（实发 -0.3057Nm vs 真重力 -0.3053Nm）。
#     代价：j4=-90 侧过补约 12.6%（真重力 0.2715Nm），该姿态可能上抬，已知折中。
# j4 实测力矩~0.39Nm与手腕摩擦同量级，2026-12-20 九段 dry-run 拟合：各段隐含 k4=1.10~1.57，
#     最小二乘中心 1.325，j4<0 侧≈1.255 / j4>0 侧≈1.457（离散主要来自摩擦/滞回）。
#     2026-12-20 取中心值 1.30 作为实机起点（略偏保守=宁欠勿过）；若 100% 仍下垂，
#     用 V 键调"补偿比例"(每 0.1x = k_eff +0.13) 继续上探，不必改代码重启。
#     2026-12-20 实机结果：k4=1.30 在 gain 95% 时轻推停住（中性）→ k_eff=1.235。
# j2 2026-12-21 复核：412 行/24 段 dry-run 的 ks=1.841±0.051、kd=1.856±0.076（差异不显著）
#     → 当时结论"不需要拆成 ks·S2+kd·raw_j3，单 k 足够"。**该结论已被 2026-12-22 的重拟合推翻**：
#     折叠象限实机 100% 仍下垂，j2 现默认走下面的四项分项模型（J2_PRESETS）。
#     这里的 j2=1.68 与 AXIS_TRIM['j2']=0.95 仅在 --j2-preset legacy 时才用到（回退对比）。
#     j2 静摩擦死区 ≈ ±0.54 Nm。
GRAVITY_SCALE = {'j1': 1.0, 'j2': 1.68, 'j3': 1.67, 'j4': 1.30, 'j5': 1.70, 'j6': 1.0}
# 每轴实机已验证的"中性 gain"（轻推后停在新位置，既不回弹也不下垂）：
#   j2 95%（2026-12-21）、j3 90%（已实机确认）、j4 95%（2026-12-20）、j5 100%（2026-12-19）。
# 多轴模式下把它折进每轴前馈，这样主 gain=100% 时四个轴同时落在各自的中性点，
# 不必为每个轴单独调 gain（主 gain 仍是从 0 起步的安全斜坡）。
AXIS_TRIM = {'j1': 1.0, 'j2': 0.95, 'j3': 0.90, 'j4': 0.95, 'j5': 1.00, 'j6': 1.0}
# ---------------------------------------------------------------------------
# j2 四项分项模型（2026-12-21 新增，2026-12-22 已拟合定案 → 现为 j2 的**默认**路径）
# ---------------------------------------------------------------------------
# 折叠象限实机 100% 仍下垂 → 单 k 不够。MuJoCo qfrc_bias 可精确分解为四项
# （20000 随机姿态验证，闭式 vs MuJoCo 最大偏差 0.0004 Nm）：
#     T1 = -2.10203 * sin(j2)                  肩部连杆
#     T2 = -1.56797 * sin(j2+j3)               上臂
#     T3 = -0.46788 * sin(j2+j3-j4)            前臂
#     T4 = +0.17983 * sin(j5)*cos(j2+j3-j4)    腕部
#     raw_j2 = T1+T2+T3+T4 ; raw_j3 = T2+T3+T4 ; raw_j4 = -T3-T4
#     raw_j5 = +0.17983*cos(j5)*sin(j2+j3-j4) ; raw_j1 = 0 ; raw_j6 ≈ 0
# 真实臂每项倍率可不同（URDF 漏件 / 第 7 轴未建模），故用
#     tau_j2 = ks*T1 + ku*T2 + kf*T3 + kw*T4
#
# 系数来源：2026-12-22 用 data/j2_calib_20261222/{j2_fwd.csv,j2_rev.csv}（正/反双向接近）
#   → 稳定段提取 + 按 7 组规划姿态归类（容差 15°）→ 9 个双向配对姿态 × 4 轴联合最小二乘。
#   数据处理要点：CSV 每时间戳 4 行需去重；fwd 有 1 行六轴 meas 同为 1.234 的坏帧须剔除。
#
#   ★ preset 'free'（**默认**，纯数据结论）：四项全部自由拟合，不引用任何旧实机参数
#       ks=1.7303±0.0404  ku=1.6450±0.0401  kf=1.4520±0.1262  kw=2.2564±0.3253
#       rms=0.1503 Nm  max|r|=0.427 Nm  （四轴联合 36 观测，条件数 12.8）
#       留一法波动：ks 3.9% / ku 4.8% / kf 10.5% / kw 18.3%
#       全姿态最大补偿 6.987 Nm < j2 限幅 8.0 Nm（20000 随机姿态）
#       j2 轴逐姿态残差全部落在静摩擦死区（±0.543 Nm）内，最大 0.426 Nm（79% 摩擦带）
#
#   preset 'fixed'（备选，**引入了外部锚定**）：把 kw 固定为 1.7000（来自 j5 实机旧验证值），
#       再拟合 ks/ku/kf → ks=1.7332 ku=1.6273 kf=1.4896 kw=1.7000，rms=0.1570 max=0.499
#       与 free 的差：ks/ku/kf 仅 0.003/0.019/0.040（<3%），rms 略差。
#       **kw=1.70 不是本次数据得出的**，是旧参数；用户 2026-12-22 明确要求不参考旧参数，
#       故它不再是默认，仅保留供对比。
#
#   kw 的不确定度对 j2 补偿影响很小：T4（腕项）满量程只有 0.18 Nm，
#       kw 在 1.96~2.85 之间变化时，9 个标定姿态的 j2 补偿最大只差 0.054~0.107 Nm
#       （平均 0.006~0.013 Nm），远小于摩擦死区 0.543 Nm。
#       只有 P4'（j5=-90°）这类腕项主导的姿态敏感：kw 1.70→2.85 差 0.207 Nm。
#
# 旧单系数路径（k=1.68 × trim 0.95 = 1.596）保留为 --j2-preset legacy，仅供回退对比，
#   **不再作为 j2 的推荐值**：折叠象限（j2=+81.7, j3=-110.8）它只给 1.744 Nm，
#   新模型给 2.021 Nm，欠补 0.277 Nm 正是当时 100% 仍下垂的原因。
J2_TERM_COEF = {'T1': -2.10203, 'T2': -1.56797, 'T3': -0.46788, 'T4': +0.17983}
J2_PRESETS = {
    'free': {'ks': 1.7303, 'ku': 1.6450, 'kf': 1.4520, 'kw': 2.2564},
    'fixed': {'ks': 1.7332, 'ku': 1.6273, 'kf': 1.4896, 'kw': 1.7000},
}
J2_PRESET_DEFAULT = 'free'    # 纯数据结论；'fixed' 含外部锚定 kw=1.70（旧参数）
J2_TERMS = dict(J2_PRESETS[J2_PRESET_DEFAULT])   # None = 走旧单系数 k 路径（legacy）
# ---------------------------------------------------------------------------
# j3 / j4 单系数重拟合（2026-12-23 定案 → 默认生效）；j5 保持原值不动
# ---------------------------------------------------------------------------
# 用 data/j345_calib_20261223/shots.csv（8 帧 read_compare 截图，4 个双向配对姿态）
# + data/j2_calib_20261222（9 个双向配对姿态）= 13 姿态逐轴拟合，工具 tools/fit_j345.py：
#   j3: k=1.6173±0.0253（旧 1.503 欠补 ~7.6% → 实机"推着硬"；rms 0.149、留一法波动 1.6%）
#       测 j4 的 4 个新姿态里 3 个落在 j3 满负载区(-2.03Nm)，把 k 从 1.635 收紧到 1.617、
#       留一法波动 2.5%→1.6%，对 j3 确有增益，故一并采用。
#   j4: k=1.2701±0.0265（旧 1.235 欠补 ~2.8% → j5=±90° 且臂一侧时腕部项把重力矩顶过死区；
#       rms 0.034、留一法波动 2.6%；分项 kf4=1.2701/kw4=1.2693 几乎相等 → 无需拆腕部项）
#   j5: 仍走旧 k_eff = 1.70（诊断拟合 1.83±0.17 含 1.70、实机已验证 → 不动）
# 这里直接给 k_eff（已折算中性点），不再乘 AXIS_TRIM；
# --j3-preset legacy 退回 j3 旧 1.67×0.90=1.503，--j4-preset legacy 退回 j4 旧 1.30×0.95=1.235，
# 两轴独立可分别回退对比。
J345_SCALES = {'j3': 1.617, 'j4': 1.270}
# j4 分项模型（2026-12-24 定案 → 默认生效）：j4 前馈 = kf*(-T3) + kw*(-T4)。
#   13 旧姿态 + 12-24 正/负双向配对帧（φ=57.6°，半差 0.087≈死区 0.09）；
#   先按 V×1.1 得 kf1.485/kw1.595，实机复核发现 j5=0° 需 gain 90%、
#   j5=±90° 需 gain 95% → 纯前臂项 kf 放大 10% 过头，故只把 kf 降回 1.350、kw 保持 1.595。
#   此时 j5=0° 与 j5=-90° 两个实机姿态残差分别 -0.005 / +0.016 Nm（均≈0），
#   全 16 姿态 max 残差 0.094 Nm≈1.0×死区，全姿态最大发帧 < 限幅 4.0。
#   --j4-preset legacy 退回旧单系数 1.30×0.95=1.235；--j4-terms kf,kw 可覆盖。
J4_TERMS_DEFAULT = {'kf': 1.350, 'kw': 1.595}
J4_TERMS = dict(J4_TERMS_DEFAULT)
J3_ENABLED = True
J4_ENABLED = True
# 轴切入力矩模式时补偿量的渐入时间（秒），避免力矩阶跃
RAMP_S = 1.5
JOINTS = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']
# CSV 表头：前 31 列与旧格式一致；新增 raw_j1..j6（各轴模型重力）与 meas_j1..j6（各轴 38003 实测），
# 这样一次 dry-run 采集可同时得到全部轴的重力/保持力矩，不必为每个轴单独跑一遍。
CSV_HEADER = ('time,joint,model_deg,motor_deg,qfrc_bias,full,full_eff,measured,balance_pct,kd,bias,gain,scale,'
              'q1_deg,q2_deg,q3_deg,q4_deg,q5_deg,q6_deg,'
              'm1_deg,m2_deg,m3_deg,m4_deg,m5_deg,m6_deg,'
              'raw_j1,raw_j2,raw_j3,raw_j4,raw_j5,raw_j6,'
              'meas_j1,meas_j2,meas_j3,meas_j4,meas_j5,meas_j6\n')
CMD_TORQUE = 0x01D        # C 扭矩控制指令
CMD_SYS = 0x008           # 系统控制指令


def j2_term_torques(q_deg):
    """按四项分解返回 j2 的各分项模型力矩 (T1,T2,T3,T4)，单位 Nm。

    q_deg: dict，含 'j2'..'j5' 的**模型角**（度）。仅在 J2_TERMS 非 None 时用于补偿。
    """
    t = math.radians(q_deg['j2'] + q_deg['j3'])
    f = t - math.radians(q_deg['j4'])
    c = J2_TERM_COEF
    return (c['T1'] * math.sin(math.radians(q_deg['j2'])),
            c['T2'] * math.sin(t),
            c['T3'] * math.sin(f),
            c['T4'] * math.sin(math.radians(q_deg['j5'])) * math.cos(f))


def feedforward(name, q_deg, tau_model):
    """返回该轴的满额前馈力矩（未乘 gain/比例/渐入，未加 bias）。

    j2 在 J2_TERMS 非 None 时走四项分项模型（系数即绝对倍率，
    不再乘 GRAVITY_SCALE/AXIS_TRIM）；其余轴仍是 k·trim·符号·qfrc_bias。
    """
    if J2_TERMS is not None and name == 'j2':
        T1, T2, T3, T4 = j2_term_torques(q_deg)
        return TORQUE_SIGN[name] * (
            J2_TERMS['ks'] * T1 + J2_TERMS['ku'] * T2
            + J2_TERMS['kf'] * T3 + J2_TERMS['kw'] * T4)
    if name == 'j4' and J4_TERMS is not None and J4_ENABLED:
        _, _, T3, T4 = j2_term_torques(q_deg)
        # raw_j4 = -T3 - T4；kf 管前臂项，kw 管 j5 驱动的腕部项
        return TORQUE_SIGN[name] * (J4_TERMS['kf'] * (-T3) + J4_TERMS['kw'] * (-T4))
    if ((name == 'j3' and J3_ENABLED) or (name == 'j4' and J4_ENABLED)) \
            and name in J345_SCALES:
        # j3/j4 已按 13 姿态双向配对重拟合，k_eff 已折算中性点，不再乘 AXIS_TRIM
        return TORQUE_SIGN[name] * J345_SCALES[name] * tau_model
    return GRAVITY_SCALE[name] * AXIS_TRIM[name] * TORQUE_SIGN[name] * tau_model


def frame(motor_id, cmd_id, payload: bytes) -> bytes:
    can_id = (motor_id << 5) | cmd_id
    pad = 8 - len(payload)
    return ADAPTER_HEAD + can_id.to_bytes(2, 'big') + payload + b'\x00' * pad


def torque_frame(motor_id, torque_nm, mode_param=0.0, target_mode=1) -> bytes:
    """0x01D: 目标扭矩 float32(Nm) + 模式参数 i16(0.01) + 目标模式 u16."""
    payload = struct.pack('<f', torque_nm) + \
        struct.pack('<h', int(round(mode_param * 100))) + \
        struct.pack('<H', target_mode)
    return frame(motor_id, CMD_TORQUE, payload)


def estop_frame(motor_id) -> bytes:
    """系统指令 0x008, sys_num=0x06(急停), sys_data=0."""
    payload = struct.pack('<I', 0x06) + struct.pack('<hh', 0, 0)
    return frame(motor_id, CMD_SYS, payload)


# L 键/位置冻结功能已移除：不再向电机发 0x00C/0x008 位置模式指令（曾导致弹回撞限位）。
# 其他轴只有两种状态：hold-others 下保持上电位置锁定（不发帧）；默认模式下持续 0 力矩全软。


def estop_axes(port, joints, names):
    for name in names:
        port.write(estop_frame(int(joints[name]['id'])))
    port.flush()


def release_all(port, joints):
    """纯释放：给所有轴下发 0 力矩帧（0x01D, mode=1 直接控制），臂全软。
    不是急停(0x008)——只把目标力矩清零，不锁定电机。"""
    for name in JOINTS:
        port.write(torque_frame(int(joints[name]['id']), 0.0))
    port.flush()


def release_active(port, joints, active):
    """只释放 active 轴：给 active 轴发 0 力矩帧；其他轴不发任何帧，
    保持上电位置锁定状态。用于 --hold-others 模式。"""
    for name in active:
        port.write(torque_frame(int(joints[name]['id']), 0.0))
    port.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('安全机制')[0])
    parser.add_argument('--port', default=None,
                        help='串口设备路径（默认取环境变量 GRAVITY_PORT，否则用模块默认 by-id）；'
                             '不同机器用 ls /dev/serial/by-id/ 查自己的 DR-USB_CAN 设备')
    parser.add_argument('--joint', default=None, choices=JOINTS,
                        help='单轴补偿（等价 --joints <name>）；默认 j2')
    parser.add_argument('--joints', default=None,
                        help='多轴同时补偿，逗号分隔，如 j2,j3,j4,j5。'
                             '列出的轴可用数字键 1~6 逐个切入力矩模式；未列出的轴永不发帧。'
                             'j1/j6 重力矩恒为 0，一般不必列出。')
    parser.add_argument('--hold-others', action='store_true',
                        help='未切入力矩模式的轴完全不发帧，保持上电位置锁定；'
                             '只有已切入的轴切力矩模式')
    parser.add_argument('--auto-enter', action='store_true',
                        help='启动即把 --joint/--joints 列出的轴切入力矩模式（老版本 j5 的行为），'
                             '不必再按数字键。gain 仍从 0 起步，需按 G 使能后用 + 上调。'
                             '注意：切入后该轴即为目标力矩控制，gain=0 时是 0 力矩=全软，'
                             'j2/j3 等承重轴必须在启动前就用手托住！')
    parser.add_argument('--enter-delay', type=float, default=3.0,
                        help='--auto-enter 时切入前的倒计时秒数（默认 3.0），留时间手扶；0=不等待')
    parser.add_argument('--dry-run', action='store_true',
                        help='影子模式：只读角度、按完整公式算力矩并打印，绝不发任何帧'
                             '(含启动清零/释放/退出)。用于零风险验证计算链路')
    parser.add_argument('--with-measured', action='store_true',
                        help='dry-run 时同时只读实测力矩(38003)，模型/实测并排对比')
    parser.add_argument('--torque-avg', type=int, default=5,
                        help='实测力矩采样次数(默认5，仅 --with-measured 时生效)')
    parser.add_argument('--plain', action='store_true',
                        help='退回普通滚动打印（默认 dry-run 用原地重绘，不刷屏）')
    parser.add_argument('--gain', type=float, default=0.0,
                        help='仅 dry-run: 预置影子增益(0~1)；真实模式必须从0按键上调')
    parser.add_argument('--kd', type=float, default=0.0,
                        help='速度阻尼 Nm/(rad/s)，0=关闭；建议0.2~0.5起步，上限2')
    parser.add_argument('--bias', default=None,
                        help='焦点轴静态偏置Nm，限幅±0.6，随gain缩放；0=关闭。'
                             '多轴时只作用于当前焦点轴（最近一次按数字键切入的轴）')
    parser.add_argument('--log', default=None,
                        help='dry-run: 追加CSV日志(姿态/模型/实测/平衡%%)，供多姿态统计')
    parser.add_argument('--approach', choices=['fwd', 'rev'], default=None,
                        help='采集方向标记（仅 --dry-run）。fwd=各轴都从"比目标小"的一侧接近目标；'
                             'rev=各轴都从"比目标大"的一侧接近目标。同一批姿态正反各采一遍，'
                             '用 fit_j2_terms.py 的 --csv/--csv2 配对取平均即可抵消 ±0.543Nm 静摩擦。'
                             '给定时若未指定 --log，自动写 /tmp/j2_<approach>.csv，'
                             '并用同名 .approach 标记文件防止两个方向的数据混进同一个 CSV。')
    parser.add_argument('--j2-terms', default=None,
                        help='j2 四项分项系数 ks,ku,kf,kw（逗号分隔，4 个数），优先级最高。'
                             '给定时 j2 改用 tau=ks*T1+ku*T2+kf*T3+kw*T4，'
                             '不再乘 GRAVITY_SCALE/AXIS_TRIM。'
                             '不给时用 --j2-preset 选定的预设。')
    parser.add_argument('--j2-preset', default=None,
                        choices=['free', 'fixed', 'legacy'],
                        help="j2 系数预设："
                             "free=ks1.7303/ku1.6450/kf1.4520/kw2.2564（**默认**，四项全自由拟合，"
                             "纯数据结论，不引用任何旧参数；rms 0.1503）；"
                             "fixed=ks1.7332/ku1.6273/kf1.4896/kw1.7000（把 kw 锚定为 j5 实机旧值 "
                             "1.70，属外部先验，仅供对比）；"
                             "legacy=退回旧单系数 k=1.68×trim0.95（仅回退对比用，折叠象限会下垂）。")
    parser.add_argument('--j3-preset', default=None, choices=['fit', 'legacy'],
                        help="j3 系数预设：fit=1.617（**默认**，13 姿态双向配对拟合，"
                             "已折算中性点不再乘 trim，含测 j4 时新采的 4 个 j3 满负载姿态）；"
                             "legacy=退回旧 k·trim（1.67×0.90=1.503，仅回退对比）。")
    parser.add_argument('--j4-preset', default=None, choices=['fit', 'legacy'],
                        help="j4 系数预设：fit=1.270（**默认**，2026-12-23 13 姿态双向配对拟合，"
                             "已折算中性点不再乘 trim）；"
                             "legacy=退回旧 k·trim（1.30×0.95=1.235，仅回退对比）。"
                             "j3/j4 两轴独立可分别回退；j5 保持 1.70 不动。")
    parser.add_argument('--j4-terms', default=None,
                        help='j4 分项系数 kf,kw（逗号分隔，试验用）：'
                             '给定后 j4 前馈 = kf*(-T3) + kw*(-T4)，kw 可共享 j2 的腕部系数 2.2564；'
                             '不给时保持默认单系数 1.270 不变。')
    parser.add_argument('--j4-sign', type=int, default=None, choices=[1, -1],
                        help='j4 力矩方向覆盖（试验用）：-1 反转 j4 前馈与 T/Y 注入方向，'
                             '用于判别 0x01D 发帧方向是否与重力相反（j2 当初即靠 -1 修正）；'
                             '不给时保持默认 +1。')
    args = parser.parse_args()

    # j2 四项分项系数：--j2-terms > --j2-preset > 模块默认（fixed）
    global J2_TERMS
    if args.j2_terms:
        try:
            vals = [float(x) for x in args.j2_terms.split(',') if x.strip()]
        except ValueError:
            parser.error('--j2-terms 必须是 4 个数字，逗号分隔')
        if len(vals) != 4:
            parser.error(f'--j2-terms 需要 4 个系数 ks,ku,kf,kw，实得 {len(vals)} 个')
        if any(abs(v) > 5.0 for v in vals):
            parser.error('--j2-terms 单个系数绝对值不得超过 5.0（防止误输入导致危险力矩）')
        J2_TERMS = {'ks': vals[0], 'ku': vals[1], 'kf': vals[2], 'kw': vals[3]}
        j2_src = '命令行 --j2-terms'
    elif args.j2_preset == 'legacy':
        J2_TERMS = None
        j2_src = 'legacy 旧单系数 k=1.68×trim0.95'
    elif args.j2_preset:
        J2_TERMS = dict(J2_PRESETS[args.j2_preset])
        j2_src = f'预设 {args.j2_preset}'
    else:
        J2_TERMS = dict(J2_PRESETS[J2_PRESET_DEFAULT])
        j2_src = f'预设 {J2_PRESET_DEFAULT}（默认）'

    # j3/j4 系数：各自 --j3-preset / --j4-preset fit（默认）> legacy；j5 不动
    global J3_ENABLED, J4_ENABLED
    j3_src = 'fit 13 姿态拟合（默认，k_eff 已折算中性点）'
    if args.j3_preset == 'legacy':
        J3_ENABLED = False
        j3_src = 'legacy 旧 k·trim（1.67×0.90=1.503）'
    else:
        J3_ENABLED = True
    global J4_TERMS
    j4_src = (f'分项 kf={J4_TERMS_DEFAULT["kf"]:.3f}/kw={J4_TERMS_DEFAULT["kw"]:.3f}'
              '（默认，14 姿态配对 + 实机 V×1.1 定案）')
    if args.j4_preset == 'legacy':
        J4_ENABLED = False
        J4_TERMS = None
        j4_src = 'legacy 旧 k·trim（1.30×0.95=1.235）'
    else:
        J4_ENABLED = True
        J4_TERMS = dict(J4_TERMS_DEFAULT)
    if args.j4_terms:
        try:
            v4 = [float(x) for x in args.j4_terms.split(',') if x.strip()]
        except ValueError:
            parser.error('--j4-terms 必须是 2 个数字，逗号分隔')
        if len(v4) != 2 or any(abs(v) > 5.0 for v in v4):
            parser.error('--j4-terms 需 2 个系数 kf,kw，且单个绝对值不得超过 5.0')
        J4_TERMS = {'kf': v4[0], 'kw': v4[1]}
        J4_ENABLED = True
        j4_src = f'命令行 --j4-terms kf={v4[0]:.4f} kw={v4[1]:.4f}'
    if args.j4_sign is not None:
        TORQUE_SIGN['j4'] = args.j4_sign
        print(f'*** 试验开关: TORQUE_SIGN[j4] = {args.j4_sign:+d}（覆盖默认 +1）')

    # 解析允许切入力矩模式的轴集合
    if args.joints:
        names = [s.strip() for s in args.joints.split(',') if s.strip()]
        bad = [n for n in names if n not in JOINTS]
        if bad:
            parser.error(f'--joints 含未知关节: {bad}（可选 {JOINTS}）')
        if args.joint:
            parser.error('--joint 与 --joints 只能给一个')
        allowed = [n for n in JOINTS if n in names]      # 按 j1..j6 顺序去重
    else:
        allowed = [args.joint or 'j2']

    hold_others = args.hold_others
    dry_run = args.dry_run
    if not 0.0 <= args.gain <= 1.0:
        parser.error('--gain 必须在 0~1 之间')
    if not 0.0 <= args.kd <= 2.0:
        parser.error('--kd 必须在 0~2 Nm/(rad/s) 之间')
    if args.bias is not None and abs(args.bias) > 0.6:
        parser.error('--bias 限幅 ±0.6 Nm')
    if args.gain > 0.0 and not dry_run:
        parser.error('--gain 仅允许配合 --dry-run；真实模式请用 G 使能后按 + 手动上调')
    with_measured = args.with_measured and dry_run
    torque_avg = max(1, args.torque_avg)
    redraw = dry_run and not args.plain   # 原地重绘：表格固定，不滚动
    cfg = yaml.safe_load((ROOT / 'config/joint_mapping.yaml').read_text())['dr_mirror']
    joints = {j['name']: j for j in cfg['joints']}
    # 必须与 compute_pose_torque.py / 系数拟合使用同一模型（URDF 重导的 6 轴模型）
    model_path = Path(os.environ.get(
        'GRAVITY_MJCF',
        str(ROOT / 'mjcf/arm_urdf_6_gripper.xml')))
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    qadr = {}
    for name in JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr[name] = int(model.jnt_qposadr[jid])

    # 每轴独立状态：
    #   on      当前是否处于力矩模式（正在发补偿帧）
    #   ever_on 是否曾切入力矩模式（一旦为 True，退出/切出后只能保持 0 力矩全软，回不到位置锁定）
    #   ramp    切入后补偿量渐入系数 0→1（RAMP_S 秒），避免力矩阶跃
    state = {'gain': args.gain if dry_run else 0.0,
             'enabled': False, 'comp_scale': 1.0, 'frozen': False,
             'focus': allowed[0],
             'axis_on': {n: False for n in JOINTS},
             'axis_ever_on': {n: False for n in JOINTS},
             'axis_ramp': {n: 0.0 for n in JOINTS},
             'axis_bias': {n: 0.0 for n in JOINTS},
             'inject_val': 0.0}
    if args.bias is not None:
        state['axis_bias'][allowed[0]] = float(args.bias)
    if dry_run:
        # dry-run 不发任何帧，默认把允许的轴都视为"已切入"，这样影子估算/CSV 日志覆盖全部允许轴
        for n in allowed:
            state['axis_on'][n] = True
            state['axis_ever_on'][n] = True
    last_angle = {name: None for name in JOINTS}   # 上一轮原始电机角(deg)
    filt_vel = {name: 0.0 for name in JOINTS}      # 低通后电机角速度(rad/s)
    lock = threading.Lock()

    log_fp = None
    log_path = args.log
    if args.approach:
        if not dry_run:
            parser.error('--approach 仅允许配合 --dry-run（它只影响日志文件名与标记，不发任何帧）')
        if not log_path:
            log_path = f'/tmp/j2_{args.approach}.csv'
    if log_path:
        if not dry_run:
            parser.error('--log 仅允许配合 --dry-run')
        # 旧格式 CSV（含到 m6_deg 为止）不追加，避免列错位；自动改写 .v2 新文件
        if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
            with open(log_path, 'r', encoding='utf-8') as fh:
                first = fh.readline()
            if first != CSV_HEADER:
                print(f'[日志] {log_path} 为旧表头格式，改写新文件 {log_path}.v2', flush=True)
                log_path = log_path + '.v2'
        if args.approach:
            marker = log_path + '.approach'
            if os.path.exists(marker):
                with open(marker, 'r', encoding='utf-8') as fh:
                    prev = fh.read().strip()
                if prev and prev != args.approach:
                    parser.error(
                        f'{log_path} 已被标记为 "{prev}" 方向采集，不能再混入 "{args.approach}" 数据。\n'
                        f'  正/反两个方向必须分开存，否则摩擦偏置无法抵消。\n'
                        f'  请改用 --log 指定另一个文件，或删除 {marker} 后重试。')
            else:
                with open(marker, 'w', encoding='utf-8') as fh:
                    fh.write(args.approach)
            if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
                with open(log_path, 'r', encoding='utf-8') as fh:
                    n_prev = sum(1 for _ in fh) - 1
                print(f'[采集] {log_path} 已存在 {n_prev} 行，本次为**追加**（方向={args.approach}）',
                      flush=True)
            print(f'[采集] 方向={args.approach}  日志={log_path}', flush=True)
            print('[采集] 摆姿态时**所有轴都从同一侧接近**（按电机角/38001 读数判断）：'
                  + ('先摆到"目标电机角 − 8°"，再**递增**推到目标'
                     if args.approach == 'fwd' else
                     '先摆到"目标电机角 + 8°"，再**递减**拉回目标'), flush=True)
            print('[采集] 每个姿态停稳 5~10 秒再换下一个；按 Q 或 Ctrl+C 结束。', flush=True)
        log_fp = open(log_path, 'a', encoding='utf-8')
        if log_fp.tell() == 0:
            log_fp.write(CSV_HEADER)

    port_path = args.port or PORT
    port = serial.Serial(port_path, 115200, timeout=0.01, write_timeout=1, exclusive=True)
    # 单字符即时读键（不等回车），退出时恢复终端设置
    old_term = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())

    # 启动时绝不发任何帧：所有轴保持上电位置锁定，gain=0，没有任何轴切力矩模式。
    # 只有用户按数字键才逐轴切入（切入时才开始发帧）。
    print(__doc__.split('安全机制')[0])
    if dry_run:
        print('*** DRY-RUN 影子模式: 只读角度 + 算力矩 + 打印；绝不写串口，电机不会被驱动。')
        if redraw:
            print('*** 原地重绘: 表格固定在屏幕顶部刷新，不滚动；按 S 定格(停刷新)再按 S 恢复。')
        if with_measured:
            print('*** 对比模式: 每轮只读 38003 实测力矩，与模型并排显示（仍零下发）。')
    gain_start = state['gain'] if dry_run else 0.0
    print(f'安全机制: {"auto-enter 倒计时后才切入" if args.auto_enter and not dry_run else "启动不发任何帧"} '
          f'| gain={gain_start*100:.0f}% 起步 | 每轴限幅 {TORQUE_LIMITS} | '
          f'Kp=0(无位置环) | Kd={args.kd:.2f} | Q/退出纯释放(不锁定)')
    print(f'允许切入力矩模式的轴: {allowed}（'
          f'{"已用 --auto-enter 自动切入" if args.auto_enter and not dry_run else "数字键 1~6 逐轴切入/切出"}，'
          f'焦点轴={state["focus"]}）')
    print('按键: 1~6 切入/切出该轴 | G 使能/暂停 | +/- 调gain(±5%) | B/N 调焦点轴bias(±0.05Nm) | '
          'C/V 调补偿比例 | T/Y 对焦点轴注入测试力矩 | Q 纯释放')
    print('注意: L 键/位置冻结功能已移除；无 Kp 位置环，绝不切位置模式。')
    print('重要: 某轴一旦切入力矩模式，切出后只能保持 0 力矩（全软），回不到位置锁定；'
          '要恢复锁定必须重新上电。')
    if hold_others:
        print('*** hold-others: 未切入力矩模式的轴不发任何帧，保持上电位置锁定。请先重新上电！')
    else:
        print('*** 默认模式: 未切入力矩模式的轴在使能后持续发 0 力矩帧（全软，需手扶）。')
    print(f'力矩 = (前馈 + bias)·gain·比例·渐入 - Kd·速度；'
          f'前馈 = k·符号·qfrc_bias（j2 四项模型；j3 拟合 k_eff；j4 分项 kf/kw）。')
    print(f'辨识倍率 GRAVITY_SCALE: {GRAVITY_SCALE}')
    print(f'实机中性 trim AXIS_TRIM: {AXIS_TRIM}  '
          f'(j2 走四项、j3 走拟合 k_eff、j4 走分项 kf/kw 时不乘 trim；j5 100% 保持原值；'
          f'j1/j6 重力矩恒为 0)')
    if J3_ENABLED or J4_ENABLED:
        parts = []
        if J3_ENABLED:
            parts.append(f"j3={J345_SCALES['j3']:.4f} [{j3_src}]")
        if J4_ENABLED:
            parts.append((f"j4 kf={J4_TERMS['kf']:.4f} kw={J4_TERMS['kw']:.4f}"
                          if J4_TERMS is not None else f"j4={J345_SCALES['j4']:.4f}")
                         + f" [{j4_src}]")
        print('*** 已启用拟合系数（不再乘 AXIS_TRIM）: ' + '  '.join(parts))
        print('    来源: 2026-12-23 13 姿态双向配对 tools/fit_j345.py；'
              'j4 2026-12-24 加 2 帧正/负配对 + 实机 V×1.1；j5 保持 1.70 不动。')
        if J4_TERMS is not None:
            print('    tau_j4 = kf*(-T3) + kw*(-T4)（前臂/腕部独立倍率）')
    if J2_TERMS is not None:
        print('*** j2 已启用四项分项模型（不再乘 GRAVITY_SCALE/AXIS_TRIM）: '
              f"ks={J2_TERMS['ks']:.4f} ku={J2_TERMS['ku']:.4f} "
              f"kf={J2_TERMS['kf']:.4f} kw={J2_TERMS['kw']:.4f}   [{j2_src}]")
        print('    tau_j2 = ks*(-2.10203*sin(j2)) + ku*(-1.56797*sin(j2+j3)) '
              '+ kf*(-0.46788*sin(j2+j3-j4)) + kw*(0.17983*sin(j5)*cos(j2+j3-j4))')
        print('    来源: 2026-12-22 纯数据拟合（正/反双向配对，9 姿态 × 4 轴 = 36 观测，'
              'rms 0.1503 Nm，未引用任何旧参数）')
        print('    全姿态最大补偿 6.987 Nm < 限幅 8.0 Nm；'
              'j2 逐姿态残差最大 0.426 Nm，全部落在静摩擦死区 ±0.543 Nm 内。')
    else:
        print('*** j2 走 legacy 旧单系数路径 k=1.68×trim0.95=1.596 '
              '（仅回退对比用；折叠象限已知会下垂）')

    def do_release():
        """纯释放：给所有"曾切入力矩模式"的轴发 0 力矩帧。
        从未切入的轴在 hold-others 下绝不发帧（保持上电位置锁定）。"""
        if dry_run:
            return
        touched = [n for n in JOINTS if state['axis_ever_on'][n]]
        if hold_others:
            if touched:
                release_active(port, joints, touched)
        else:
            release_all(port, joints)

    # --auto-enter：启动即把允许的轴切入力矩模式（老版本 j5 的行为），不必按数字键。
    # 切入后 gain 仍为 0 → 目标力矩 0 → 该轴全软；承重轴必须已用手托住。
    if args.auto_enter and not dry_run:
        for name in allowed:
            state['axis_on'][name] = True
            state['axis_ever_on'][name] = True
            state['axis_ramp'][name] = 0.0
        state['focus'] = allowed[-1]
        print(f'\n*** auto-enter: 即将把 {allowed} 切入力矩模式（0x01D，目标力矩 0）。')
        print('*** 切入后这些轴立即全软（0 力矩），请务必已用手托住负载！')
        delay = max(0.0, float(args.enter_delay))
        try:
            if delay > 0:
                for left in range(int(delay), 0, -1):
                    print(f'*** {left} 秒后切入…（Ctrl+C 可取消）', flush=True)
                    time.sleep(1.0)
                if delay - int(delay) > 1e-6:
                    time.sleep(delay - int(delay))
        except KeyboardInterrupt:
            print('\n已取消 auto-enter：未发任何帧，所有轴保持上电位置锁定。')
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
            port.close()
            return
        print(f'*** 已切入 {allowed}（焦点轴={state["focus"]}）。'
              f'按 G 使能，再按 + 逐步上调 gain；补偿量 {RAMP_S:.1f}s 渐入。\n', flush=True)
    elif args.auto_enter and dry_run:
        print('*** auto-enter 在 dry-run 下无意义（dry-run 本就不发帧），忽略。')

    # 原地重绘下，按键反馈不单独 print（会插进表格），只置 dirty 让下一轮统一重画
    def note(msg):
        if redraw and not state['frozen']:
            return
        print(msg, flush=True)

    cycle = 1.0 / RATE_HZ
    n = 0
    last_ts = None
    try:
        while True:
            t0 = time.monotonic()
            # 非阻塞读按键
            r, _, _ = select.select([sys.stdin], [], [], 0)
            if r:
                ch = sys.stdin.read(1).strip().lower()
                if ch == 'q':
                    do_release()
                    if dry_run:
                        print('立即释放：DRY-RUN 未发任何帧')
                    else:
                        touched = [n for n in JOINTS if state['axis_ever_on'][n]]
                        print('立即释放：已给 %s 发 0 力矩（全软，请手扶住臂）；'
                              '其余轴保持上电位置锁定' % (touched or '无'))
                    break
                elif ch in '123456':
                    name = 'j' + ch
                    if name not in allowed:
                        note(f'{name} 不在 --joints 允许列表 {allowed} 内，忽略')
                    elif state['axis_on'][name]:
                        # 切出：只能保持 0 力矩全软，回不到位置锁定
                        state['axis_on'][name] = False
                        state['axis_ramp'][name] = 0.0
                        note(f'{name} 切出 → 保持 0 力矩（全软）。'
                             f'注意：该轴已进过力矩模式，回不到位置锁定，需重新上电才恢复')
                    else:
                        state['axis_on'][name] = True
                        state['axis_ever_on'][name] = True
                        state['axis_ramp'][name] = 0.0
                        state['focus'] = name
                        note(f'{name} 切入力矩模式（焦点轴={name}），'
                             f'补偿量 {RAMP_S:.1f}s 渐入；请手扶住该轴负载！')
                elif ch == 'g':
                    if state['enabled']:
                        state['enabled'] = False
                        state['gain'] = 0.0
                        state['inject_val'] = 0.0   # 暂停时清掉 T/Y 持续注入，防再使能突然发力
                        for name in JOINTS:
                            state['axis_ramp'][name] = 0.0
                        do_release()
                        note('暂停：gain=0，已切入的轴全部发 0 力矩（全软，请手扶住臂）')
                    else:
                        state['enabled'] = True
                        on = [n for n in JOINTS if state['axis_on'][n]]
                        note(f'使能: True  gain={state["gain"]*100:.0f}%  '
                             f'已切入力矩模式的轴={on or "无（先按数字键切入）"}')
                elif ch in ('+', '='):
                    state['gain'] = min(1.0, state['gain'] + 0.05)
                    note(f'gain = {state["gain"]*100:.0f}%')
                elif ch == '-':
                    state['gain'] = max(0.0, state['gain'] - 0.05)
                    note(f'gain = {state["gain"]*100:.0f}%')
                elif ch == 'b':
                    f = state['focus']
                    state['axis_bias'][f] = min(0.6, state['axis_bias'][f] + 0.05)
                    note(f'{f} bias = {state["axis_bias"][f]:+.3f}Nm')
                elif ch == 'n':
                    f = state['focus']
                    state['axis_bias'][f] = max(-0.6, state['axis_bias'][f] - 0.05)
                    note(f'{f} bias = {state["axis_bias"][f]:+.3f}Nm')
                elif ch == 'c':
                    state['comp_scale'] = max(0.2, state['comp_scale'] - 0.1)
                    note(f'补偿比例 = {state["comp_scale"]:.1f}x')
                elif ch == 'v':
                    state['comp_scale'] = min(3.0, state['comp_scale'] + 0.1)
                    note(f'补偿比例 = {state["comp_scale"]:.1f}x')
                elif ch == 's':
                    if redraw:
                        state['frozen'] = not state['frozen']
                        print(f'{"*** 已定格：表格停止刷新，按 S 恢复 ***" if state["frozen"] else "*** 已恢复刷新 ***"}', flush=True)
                        n = 0   # 立即重画一次
                    else:
                        note('S 键仅在原地重绘模式(dry-run 默认)有效')
                elif ch == 't':
                    if state.get('inject_val') == TEST_TORQUE:
                        state['inject_val'] = 0.0
                        note('注入关闭')
                    else:
                        state['inject_val'] = TEST_TORQUE
                        note(f'对焦点轴 {state["focus"]} 持续注入 +{TEST_TORQUE} Nm'
                             f'（再按T关闭，按Y反向）')
                elif ch == 'y':
                    if state.get('inject_val') == -TEST_TORQUE:
                        state['inject_val'] = 0.0
                        note('注入关闭')
                    else:
                        state['inject_val'] = -TEST_TORQUE
                        note(f'对焦点轴 {state["focus"]} 持续注入 -{TEST_TORQUE} Nm'
                             f'（再按Y关闭，按T反向）')

            # 读全部关节
            ok = True
            angles = {}
            for name in JOINTS:
                j = joints[name]
                angle, _ = read_position(port, int(j['id']), 0.08)
                if angle is None:
                    ok = False
                    break
                angles[name] = angle
            if not ok:
                # 读不全 -> 立即释放（已切入的轴发 0 力矩，从未切入的轴保持锁定）
                state['gain'] = 0.0
                state['enabled'] = False
                last_ts = None
                for name in JOINTS:
                    last_angle[name] = None
                    filt_vel[name] = 0.0
                    state['axis_ramp'][name] = 0.0
                do_release()
                if dry_run:
                    print('读取失败 -> DRY-RUN 未发任何帧（请检查 CAN/USB/供电）', flush=True)
                else:
                    print('读取失败 -> 已给所有切入过的轴发 0 力矩（请手扶住臂！）；'
                          '其余轴保持上电位置锁定', flush=True)
                time.sleep(cycle)
                continue

            # 由原始电机角差分得到速度并低通；阻尼只与电机角速度有关，不依赖 sign 映射
            now = time.monotonic()
            dt = cycle if last_ts is None else max(1e-3, min(0.2, now - last_ts))
            last_ts = now
            alpha = 1.0 - math.exp(-dt / 0.15)
            for name in JOINTS:
                a = angles[name]
                prev = last_angle[name]
                if prev is None:
                    inst_vel = 0.0
                else:
                    delta = (a - prev + 180.0) % 360.0 - 180.0
                    inst_vel = math.radians(delta) / dt
                filt_vel[name] = (1.0 - alpha) * filt_vel[name] + alpha * inst_vel
                last_angle[name] = a

            # 映射到模型角并算重力矩
            for name in JOINTS:
                j = joints[name]
                data.qpos[qadr[name]] = math.radians(
                    float(j.get('sign', 1)) * (angles[name] - float(j['offset_deg'])))
            mujoco.mj_forward(model, data)

            with lock:
                gain = state['gain'] if state['enabled'] else 0.0
                enabled = state['enabled']
                comp_scale = state.get('comp_scale', 1.0)
                inject = state.get('inject_val', 0.0)   # 开关式持续注入（只作用于焦点轴）
                focus = state['focus']
            torques = {}
            model_torques = {}
            # 各轴模型角（度），供 j2 四项模型与显示使用
            q_deg = {n: math.degrees(data.qpos[qadr[n]]) for n in JOINTS}
            for name in JOINTS:
                j = joints[name]
                tau_model = float(data.qfrc_bias[mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, name)])
                model_torques[name] = tau_model
                on = state['axis_on'][name]
                # 前馈 = k·trim·符号·qfrc_bias（或 j2 四项模型）+ 该轴 bias；gain=0 时全为 0
                full = feedforward(name, q_deg, tau_model)
                if on and enabled:
                    full += state['axis_bias'][name]
                # 切入后渐入，避免力矩阶跃
                if on and enabled:
                    state['axis_ramp'][name] = min(
                        1.0, state['axis_ramp'][name] + dt / RAMP_S)
                else:
                    state['axis_ramp'][name] = 0.0
                ramp = state['axis_ramp'][name]
                tau_motor = full * gain * comp_scale * ramp
                if on and enabled:
                    tau_motor += -args.kd * filt_vel[name]
                    if name == focus:
                        tau_motor += TORQUE_SIGN[name] * inject
                tau_motor = max(-TORQUE_LIMITS[name], min(TORQUE_LIMITS[name], tau_motor))
                torques[name] = tau_motor
                # 发帧规则：
                #   已切入且使能 → 发补偿力矩
                #   曾切入但当前未切入/未使能 → 发 0 力矩（保持全软，回不到位置锁定）
                #   从未切入 → hold-others 下绝不发帧（保持上电位置锁定）
                if not dry_run:
                    if state['axis_ever_on'][name]:
                        port.write(torque_frame(int(j['id']), tau_motor))
                    elif not hold_others and enabled:
                        # 默认全软模式：使能后未切入的轴也发 0 力矩（手扶着摆姿势用）
                        port.write(torque_frame(int(j['id']), 0.0))
                        state['axis_ever_on'][name] = True   # 已发过帧，退出时必须释放

            port.flush()
            n += 1
            if redraw and state['frozen']:
                # 定格：不重画，屏幕保持上一帧；仍照常读角度/算力矩（零下发不变）
                time.sleep(max(0, cycle - (time.monotonic() - t0)))
                continue
            if n % RATE_HZ == 0:
                sent = ' '.join(f'{k}:{v:+.3f}Nm' for k, v in torques.items()
                                if state['axis_on'][k])
                locked = [n_ for n_ in JOINTS if not state['axis_ever_on'][n_]]
                if hold_others:
                    others = f'上电锁定(未发帧):{locked}'
                else:
                    others = f'0软待机:{locked}'
                if dry_run:
                    # 影子模式：即使 gain=0 也显示完整链路；可选并排只读实测 38003
                    measured = {}
                    if with_measured:
                        for name in JOINTS:
                            vals = []
                            for _ in range(torque_avg):
                                mv, _ = read_property(
                                    port, int(joints[name]['id']), ADDR_TORQUE, 0.05)
                                if mv is not None:
                                    vals.append(mv)
                            measured[name] = (sum(vals) / len(vals)) if vals else None
                    lines = []
                    on_list = [n for n in JOINTS if state['axis_on'][n]]
                    lines.append(f'--- DRY-RUN 影子模式(未发任何帧) gain={gain*100:.0f}% '
                                 f'scale={comp_scale:.1f}x 使能={enabled} '
                                 f'已切入={on_list} | 1~6=切轴 S=定格/恢复 Q=退出 ---')
                    hdr = (f'{"关节":<4} {"状态":<6} {"电机角":>8} {"模型角":>8} {"模型重力":>10} '
                           f'{"k·trim":>7} {"符号":>4} {"应发补偿":>10}')
                    if with_measured:
                        hdr += f' {"实测Nm":>10} {"实测/模型":>10} {"差":>9}'
                    lines.append(hdr)
                    lines.append('-' * len(hdr))
                    for name in JOINTS:
                        ang = math.degrees(data.qpos[qadr[name]])
                        motor_ang = angles[name]   # 38001 原始输出轴角
                        g = GRAVITY_SCALE[name] * AXIS_TRIM[name]
                        s = TORQUE_SIGN[name]
                        raw = model_torques[name]
                        bias_n = state['axis_bias'][name] if state['axis_on'][name] else 0.0
                        if J2_TERMS is not None and name == 'j2':
                            g_txt = '  四项'      # 四项模型下 k·trim 不再适用
                        elif name == 'j4' and J4_TERMS is not None and J4_ENABLED:
                            g_txt = '  分项'    # kf/kw 独立，g 不适用
                        elif ((name == 'j3' and J3_ENABLED) or (name == 'j4' and J4_ENABLED)) \
                                and name in J345_SCALES:
                            g = J345_SCALES[name]  # 拟合 k_eff，不再乘 trim
                            g_txt = f'{g:>7.3f}'
                        else:
                            g_txt = f'{g:>7.3f}'
                        cmd = feedforward(name, q_deg, raw) + bias_n
                        st = '切入' if state['axis_on'][name] else (
                            '允许' if name in allowed else '--')
                        row = (f'{name:<4} {st:<6} {motor_ang:>+8.1f} {ang:>+8.1f} {raw:>+10.3f} '
                               f'{g_txt:>7} {s:>+4d} {cmd:>+10.3f}')
                        if with_measured:
                            m = measured.get(name)
                            if m is None:
                                row += f' {"N/A":>10} {"N/A":>10} {"N/A":>9}'
                            else:
                                ratio = f'{m/raw:+.2f}' if abs(raw) > 1e-4 else '--'
                                row += f' {m:>+10.3f} {ratio:>10} {m-cmd:>+9.3f}'
                        lines.append(row)
                    lines.append('电机角=38001原始读数; 模型角=sign×(电机角-offset)')
                    if J2_TERMS is not None:
                        lines.append(
                            '应发补偿 = 符号 × (ks·T1+ku·T2+kf·T3+kw·T4) + bias（j2，四项模型）'
                            f" | ks={J2_TERMS['ks']:.4f} ku={J2_TERMS['ku']:.4f} "
                            f"kf={J2_TERMS['kf']:.4f} kw={J2_TERMS['kw']:.4f}")
                        lines.append('其余轴: 应发补偿 = 模型重力 × k × trim × 符号 + bias'
                                     '（gain/scale/渐入 未计入本列）')
                    else:
                        lines.append('应发补偿 = 模型重力 × k × trim × 符号 + bias'
                                     '（gain/scale/渐入 未计入本列）')
                    if with_measured:
                        lines.append('实测=38003(上电位置保持力矩≈重力+摩擦); 模型=当前姿态 MuJoCo qfrc_bias')
                        est = []
                        for name in JOINTS:
                            if not state['axis_on'][name]:
                                continue
                            m = measured.get(name)
                            full_raw = feedforward(name, q_deg, model_torques[name])
                            full_eff = full_raw + state['axis_bias'][name]  # 偏置已并入前馈估计
                            if m is None or abs(full_eff) < 1e-3:
                                continue
                            ang = math.degrees(data.qpos[qadr[name]])
                            bal = abs(m / full_eff)             # 实测/含偏置的满额补偿 = 影子平衡gain
                            if log_fp:
                                pose = ','.join(
                                    f'{math.degrees(data.qpos[qadr[j]]):.3f}' for j in JOINTS)
                                motor_pose = ','.join(f'{angles[j]:.3f}' for j in JOINTS)
                                raw_all = ','.join(
                                    f'{model_torques[j]:.6f}' for j in JOINTS)
                                meas_all = ','.join(
                                    ('' if measured.get(j) is None else f'{measured[j]:.6f}')
                                    for j in JOINTS)
                                log_fp.write(
                                    f'{time.time():.3f},{name},{ang:.3f},{angles[name]:.3f},'
                                    f'{model_torques[name]:.6f},'
                                    f'{full_raw:.6f},{full_eff:.6f},{m:.6f},{bal*100:.1f},{args.kd:.3f},'
                                    f'{state["axis_bias"][name]:.3f},{gain:.3f},{comp_scale:.3f},'
                                    f'{pose},{motor_pose},{raw_all},{meas_all}\n')
                                log_fp.flush()
                            cur = full_eff * gain * comp_scale  # 当前gain后的应发(不含T/Y注入)
                            gap = abs(cur) - abs(m)             # >0 过补, <0 欠补
                            tag = '欠补' if gap < -0.01 else ('过补' if gap > 0.01 else '平衡')
                            est.append(f'{name}:平衡≈{bal*100:.0f}% 当前{gain*100:.0f}%→{tag}{abs(gap):.2f}Nm')
                        if est:
                            lines.append('影子估算(仅起点,含摩擦): ' + ' | '.join(est))
                        if J2_TERMS is not None:
                            lines.append('注意: j2 走四项模型（系数即绝对倍率，不乘 AXIS_TRIM）；'
                                         '其余轴本列已含 AXIS_TRIM，平衡% 是相对折算后的值。')
                        else:
                            lines.append('注意: 本列已含 AXIS_TRIM(实机中性折算)，平衡% 是相对折算后的值。')
                    damp_show = -args.kd * filt_vel[focus] if enabled else 0.0
                    lines.append(f'附加: 焦点轴={focus} Kd={args.kd:.2f} 阻尼={damp_show:+.3f}Nm '
                                 f'bias={state["axis_bias"][focus]:+.3f}Nm (已并入前馈, 随gain缩放)')
                    if log_fp:
                        lines.append(f'CSV日志: {log_path}（含全部轴 raw_j1..j6 / meas_j1..j6）')
                    block = '\n'.join(lines)
                    if redraw:
                        # 光标回左上 + 清屏到末尾：表格固定原地刷新，不滚动刷屏
                        sys.stdout.write('\x1b[H\x1b[J' + block + '\n')
                    else:
                        sys.stdout.write(block + '\n')
                    sys.stdout.flush()
                else:
                    # 实机模式：只读显示，不增加任何串口写入。
                    # 第 1 行：全部六轴角度（电机角/模型角），保留原有的角度观察功能。
                    angle_line = ' '.join(
                        f'{j}:{angles[j]:+.1f}/{math.degrees(data.qpos[qadr[j]]):+.1f}'
                        for j in JOINTS)
                    print(f'角度(电机/模型°): {angle_line}', flush=True)
                    # 第 2 行：只显示 --joint/--joints 允许的轴的补偿状态，单行紧凑。
                    seg = []
                    for j in allowed:
                        st = '切入' if state['axis_on'][j] else '待切入'
                        seg.append(
                            f'{j}[{st}] 电机{angles[j]:+.1f}° 模型{math.degrees(data.qpos[qadr[j]]):+.1f}° '
                            f'发{torques[j]:+.3f}Nm 渐入{state["axis_ramp"][j]*100:.0f}%')
                    locked = [n_ for n_ in JOINTS if not state['axis_ever_on'][n_]]
                    others_tag = '上电锁定(未发帧)' if hold_others else '0软待机'
                    damp_show = -args.kd * filt_vel[focus] if enabled else 0.0
                    print(f'实机 | {" | ".join(seg)} | '
                          f'其他轴{others_tag}:{",".join(locked) or "无"} | '
                          f'gain={gain*100:.0f}% scale={comp_scale:.1f}x 使能={enabled} '
                          f'焦点={focus} Kd={args.kd:.2f}({damp_show:+.3f}Nm) '
                          f'bias={state["axis_bias"][focus]:+.3f}Nm', flush=True)
            time.sleep(max(0, cycle - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        print('\nCtrl+C -> 立即释放', flush=True)
    finally:
        # 兜底：任何退出路径（Q / Ctrl+C / 异常）都释放 active 轴。
        # hold 模式下其他轴从未发过帧，保持上电锁定，不能补发 0 力矩帧。
        try:
            do_release()
        except Exception as exc:
            print(f'释放帧下发失败: {exc}', flush=True)
        if dry_run:
            print('\n退出: DRY-RUN 结束，全程未写串口，电机状态未改变。')
        else:
            touched = [n for n in JOINTS if state['axis_ever_on'][n]]
            print('\n退出: 已给 %s 发 0 力矩（全软，请用手接住/摆放）。' % (touched or '无'))
            print('从未切入力矩模式的轴保持上电位置锁定。')
            print('注意：进过力矩模式的轴回不到位置锁定，需重新上电才恢复。')
        if log_fp is not None:
            log_fp.close()
        port.close()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)


if __name__ == '__main__':
    main()
