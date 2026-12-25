#!/usr/bin/env python3
"""USB-CAN read-only measured-pose viewer; no mode changes or motion commands."""
import argparse
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append('/usr/lib/python3/dist-packages')
sys.path.insert(0, str(ROOT / 'tools'))
import yaml
import serial
import mujoco
import mujoco.viewer
from read_position import read_position
from gripper_math import joint_positions


def convert(joint, angle):
    return math.radians(float(joint.get('sign', 1)) *
                        (angle - float(joint.get('offset_deg', 0))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'config/joint_mapping.yaml'))
    parser.add_argument('--model', default=str(ROOT / 'mjcf/arm_urdf_3_gripper.xml'),
                        help='MJCF scene/model to load (read-only mirror)')
    parser.add_argument('--headless', type=int, default=0,
                        help='Read and verify this many cycles without opening a window')
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())['dr_mirror']
    joints = cfg['joints']
    gcfg = cfg.get('gripper')
    if len(joints) != 6 or len({j['id'] for j in joints}) != 6:
        parser.error('Six distinct motor IDs must be configured')
    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    addresses = {}
    for name in [j['name'] for j in joints] + list(joint_positions(0)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            parser.error(f'Missing model joint: {name}')
        addresses[name] = int(model.jnt_qposadr[jid])
    for name, value in joint_positions(0).items():
        data.qpos[addresses[name]] = value
    mujoco.mj_forward(model, data)
    lock = threading.Lock()
    stop = threading.Event()
    state = {'pose': None, 'stamp': 0.0, 'error': None, 'cycles': 0}

    def poll():
        try:
            with serial.Serial(cfg['port'], int(cfg.get('baudrate', 115200)),
                               timeout=0.01, write_timeout=1, exclusive=True) as port:
                last_log = 0.0
                while not stop.is_set():
                    started = time.monotonic()
                    measured = {}
                    missing = []
                    travel = None
                    for j in joints:
                        if stop.is_set():
                            return
                        angle, _ = read_position(port, int(j['id']), float(cfg.get('timeout_s', .1)))
                        if angle is None:
                            missing.append(j['id'])
                        else:
                            measured[j['name']] = convert(j, angle)
                    if gcfg and stop.is_set() is False:
                        angle, _ = read_position(port, int(gcfg['id']), float(cfg.get('timeout_s', .1)))
                        if angle is None:
                            missing.append(gcfg['id'])
                        else:
                            travel = float(gcfg['travel_lower']) + \
                                float(gcfg['scale']) * (angle - float(gcfg['offset_deg']))
                            travel = min(max(travel, float(gcfg['travel_lower'])), float(gcfg['travel_upper']))
                            measured.update(joint_positions(travel))
                    with lock:
                        state['cycles'] += 1
                        if not missing:
                            state['pose'] = measured
                            state['stamp'] = time.monotonic()
                    if time.monotonic() - last_log > 1:
                        if missing:
                            print(f'缺少 ID {missing}，保持最后一次完整姿态（不补零）。', flush=True)
                        else:
                            extra = f' 夹爪={travel*1000:.1f}mm' if travel is not None else ''
                            print('模型角度(deg): ' + ' '.join(f'{k}={math.degrees(v):.2f}' for k, v in measured.items() if k.startswith('j') and len(k) <= 2) + extra, flush=True)
                        last_log = time.monotonic()
                    if args.headless and state['cycles'] >= args.headless:
                        return
                    stop.wait(max(0, 1 / float(cfg.get('rate_hz', 15)) - (time.monotonic() - started)))
        except Exception as exc:
            with lock:
                state['error'] = str(exc)
            print(f'读取停止: {exc}', flush=True)

    worker = threading.Thread(target=poll, daemon=True)
    worker.start()
    print('只读实机镜像：不发送使能、失能、运动或参数写入命令。\n'
          '参考偏移已载入；ID顺序和方向需逐轴验证。', flush=True)

    def update():
        with lock:
            pose, stamp, error = state['pose'], state['stamp'], state['error']
        if error:
            raise RuntimeError(error)
        if pose is not None and time.monotonic() - stamp < .5:
            for name, value in pose.items():
                data.qpos[addresses[name]] = value
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)

    try:
        if args.headless:
            while worker.is_alive():
                update()
                time.sleep(.01)
            update()
            if state['pose'] is None:
                raise RuntimeError('没有收到完整六轴反馈')
            print('PASS: 完整六轴反馈已映射至 MuJoCo。', flush=True)
        else:
            with mujoco.viewer.launch_passive(model, data) as viewer:
                viewer.cam.lookat[:] = (0, 0, .45)
                viewer.cam.distance = 1.65
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -15
                while viewer.is_running():
                    with viewer.lock():
                        update()
                    viewer.sync()
                    time.sleep(1 / 60)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        worker.join(timeout=2)


if __name__ == '__main__':
    main()
