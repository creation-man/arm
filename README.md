# 六轴机械臂重力补偿（纯力矩模式）

基于 MuJoCo 模型重力项 `qfrc_bias` 的前馈重力补偿控制器，通过串口以 `0x01D` 纯力矩模式下发目标扭矩。不使用位置环（Kp=0），目标是把重力抵消掉，让机械臂在失重般的状态下「轻推到哪停到哪」。

## 效果与判据
- **成功判据**：纯力矩模式下轻推关节后松手，关节停在新位置，既不回弹也不下垂。
  - 下垂 = 欠补（前馈小于真重力）；回弹 / 持续上抬 = 过补（前馈大于真重力）。
  - 静止不动**不一定**成功：静摩擦死区会伪造「停住」，必须轻推验证中性平衡。
  - 推后「顿一下再回来」是谐波减速器齿隙 + 柔轮柔顺性 + 静摩擦重新锁住，属正常机械现象，非过补。
- j2 / j3 静摩擦死区约 ±0.543 Nm，j4 / j5 约 ±0.09 Nm；所有拟合残差均压进各自死区。

## 最终系数（代码默认，开机即生效）
| 轴 | 模型 | 系数 |
|---|---|---|
| j2 | `ks·T1 + ku·T2 + kf·T3 + kw·T4` | ks 1.7303 / ku 1.6450 / kf 1.4520 / kw 2.2564 |
| j3 | `1.617 × raw_j3` | 1.617 |
| j4 | `kf·(−T3) + kw·(−T4)` | kf 1.350 / kw 1.595 |
| j5 | `1.70 × raw_j5` | 1.70 |
| j1 / j6 | 重力矩恒为 0 | 不补偿 |

系数含义、四项闭式分解与拟合过程见 [`docs/algorithm.md`](docs/algorithm.md) 与 [`docs/calibration.md`](docs/calibration.md)。

## 目录结构
```
config/joint_mapping.yaml   关节 id / sign / offset / 串口
mjcf/                       URDF 导出的 MJCF 模型（qfrc_bias 基准，必须与拟合时一致）
scripts/gravity_comp.py     主控制器（单轴 / 多轴，默认 K 已内置）
scripts/read_compare.py     纯只读：计算补偿 vs 38003 实测并排对比（零发帧）
tools/                      拟合、采集、限幅校验、回归测试
data/                       标定原始数据与 fit_result.json（可复现系数）
docs/                       算法 / 标定 / 过程 / 操作 四篇说明
```

## 环境
Python 3.12，依赖 `mujoco`、`numpy`、`pyserial`、`PyYAML`（拟合/画图另需 `scipy`、`matplotlib`）：
```bash
pip install mujoco numpy pyserial PyYAML scipy matplotlib
```

## 快速开始
> ⚠️ 真实电机控制，务必先读 [`docs/operation.md`](docs/operation.md) 的安全红线。

1. **设串口**（三选一，无需改代码）：
   ```bash
   ls /dev/serial/by-id/     # 找到自己的 usb-Dr-Tech_DR-USB_CAN_*-if00
   export GRAVITY_PORT=/dev/serial/by-id/usb-Dr-Tech_...-if00
   ```
   也可在运行时加 `--port /dev/...`；若都不给，回退到代码里内置的默认 ID（需自行修改 `scripts/gravity_comp.py` 的 `PORT`）。
2. **模型路径**：仓库自带 `mjcf/arm_urdf_6_gripper.xml`，默认直接读取，无需设置。若要换模型，设 `export GRAVITY_MJCF=/你的路径/arm_urdf_6_gripper.xml`。**必须与拟合所用模型相同**，否则 `qfrc_bias` 基准变了、所有 K 失效。
3. **核对零点/方向**：同款各机 j1/j6 零点可能不同，用 `tools/read_position.py` 对照笔直姿态核对 `config/joint_mapping.yaml` 的 `sign` / `offset_deg`。
4. **只读验证 K**（零发帧、全轴位置锁定）：
   ```bash
   python scripts/read_compare.py --log /tmp/check.csv
   ```
   摆关键姿态，看各轴「计算 vs 38003 实测」差值是否在死区内。
5. **影子模式**（只读角度、算力矩、绝不发帧）：
   ```bash
   python scripts/gravity_comp.py --joints j2,j3,j4,j5 --dry-run
   ```
6. **实机全轴**（gain=0 起步、不发帧启动、数字键逐轴切入）：
   ```bash
   python scripts/gravity_comp.py --joints j2,j3,j4,j5 --hold-others
   ```
   按 `G` 使能、`2/3/4/5` 逐轴切入（切入前先扶住该轴）、`+` 逐档把 gain 推到 100%、轻推验证。

## 复现标定系数
```bash
python tools/fit_j2_plan.py data/j2_calib_20261222/j2_fwd.csv data/j2_calib_20261222/j2_rev.csv
python tools/fit_j345.py
python tools/test_j2_presets.py && python tools/test_j345_scales.py
```

## 安全须知
- 真实模式 gain 永远从 0 起步、启动不发任何帧；`--gain > 0` 仅允许 `--dry-run`。
- **切出 ≠ 锁回**：轴一旦进入力矩模式，只能保持 0 力矩全软，须重新上电才恢复位置锁定。
- 四轴全切后整臂全软，必须全程手扶；绝不引入 Kp 位置环；`Q`/退出为纯释放。
- 本仓库仅供研究与自有设备使用，实机操作风险由使用者自行承担。

详细文档：[算法](docs/algorithm.md) · [标定](docs/calibration.md) · [调试过程](docs/timeline.md) · [操作手册](docs/operation.md)
