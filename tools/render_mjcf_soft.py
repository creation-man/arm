#!/usr/bin/env python3
"""纯软件渲染 MJCF 模型（PIL 光栅化，不需要 OpenGL / GPU）。

按 MuJoCo 的 body 位姿把各 STL mesh 组装起来，正交投影 + 画家算法 + 简单光照。
用于无显示环境查看 arm_urdf_6_gripper 模型的真实几何外观。
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
import mujoco
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MJCF = str(ROOT / 'mjcf/arm_urdf_6_gripper.xml')
MESHDIR = ROOT / 'mjcf/meshes_visual'

BODY_MESH = {
    'base_link': ('base_link', (0.72, 0.76, 0.80)),
    'j1_link': ('j1_link', (0.85, 0.15, 0.15)),
    'j2_link': ('j2_link', (0.15, 0.80, 0.15)),
    'j3_link': ('j3_link', (0.15, 0.25, 0.85)),
    'j4_link': ('j4_link', (1.0, 0.50, 0.00)),
    'j5_link': ('j5_link', (0.70, 0.20, 0.85)),
    'j6_jlink': ('j6_jlink', (0.10, 0.80, 0.85)),
    'gripper_right_jaw_link': ('gripper_right_jaw_link', (0.95, 0.85, 0.10)),
    'gripper_left_jaw_link': ('gripper_left_jaw_link', (0.95, 0.85, 0.10)),
}


def quat2mat(q):
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    return T


def load_faces(pose=None, stride=6):
    m = mujoco.MjModel.from_xml_path(MJCF)
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    for name, deg in (pose or {}).items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        d.qpos[m.jnt_qposadr[jid]] = np.radians(deg)
    mujoco.mj_forward(m, d)

    faces, face_colors = [], []
    for bname, (fname, rgb) in BODY_MESH.items():
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        geo = trimesh.load(str(MESHDIR / (fname + '.STL')))
        T = quat2mat(d.xquat[bid])
        T[:3, 3] = d.xpos[bid]
        tri = np.asarray(geo.vertices)[np.asarray(geo.faces)[::stride]]  # (n,3,3)
        tri = tri @ T[:3, :3].T + T[:3, 3]
        faces.append(tri)
        # MJCF rgba 是 0~1 浮点，PIL 需要 0~255
        rgb255 = np.array([int(c * 255) for c in rgb])
        face_colors.append(np.tile(rgb255, (len(tri), 1)))
    return np.concatenate(faces), np.concatenate(face_colors)


def render(pose=None, out='mjcf_model.png', side='front', size=(1000, 900), stride=6):
    tri, colors = load_faces(pose, stride)
    centroid = tri.reshape(-1, 3).mean(axis=0)
    # 相机方向：front = 从 -Y 看；side = 从 +X 看；iso = 斜视角
    if side == 'front':
        view = np.array([0.0, 1.0, 0.0]); up = np.array([0.0, 0.0, 1.0])
    elif side == 'side':
        view = np.array([-1.0, 0.0, 0.0]); up = np.array([0.0, 0.0, 1.0])
    else:
        view = np.array([-0.8, 1.0, 0.55]); view /= np.linalg.norm(view)
        up = np.array([0.0, 0.0, 1.0])
    right = np.cross(view, up); right /= np.linalg.norm(right)
    up2 = np.cross(right, view); up2 /= np.linalg.norm(up2)

    pts = tri.reshape(-1, 3) - centroid
    u = pts @ right; v = pts @ up2
    span_u = u.max() - u.min(); span_v = v.max() - v.min()
    W, H = size
    pad = 60
    scale = min((W - 2 * pad) / span_u, (H - 2 * pad) / span_v)
    su = (u - u.min()) * scale + pad
    sv = H - ((v - v.min()) * scale + pad)

    light = np.array([0.4, -0.6, 0.9]); light /= np.linalg.norm(light)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normals = normals / norms
    shade = np.clip(0.45 + 0.55 * (normals @ light), 0.25, 1.0)

    depth = (tri.reshape(-1, 3) @ view).reshape(-1, 3).mean(axis=1)
    order = np.argsort(-depth)  # 远面先画

    img = Image.new('RGB', size, (250, 250, 250))
    dr = ImageDraw.Draw(img)
    for i in order:
        c = colors[i]
        lit = shade[i]
        col = tuple(int(max(0, min(255, x * lit))) for x in c)
        poly = [(su[i * 3 + k], sv[i * 3 + k]) for k in range(3)]
        dr.polygon(poly, fill=col)
    img.save(out)
    print(f'saved {out}  faces={tri.shape[0]}  side={side}')


if __name__ == '__main__':
    side = sys.argv[1] if len(sys.argv) > 1 else 'iso'
    out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / f'mjcf_model_{side}.png')
    render(side=side, out=out)
