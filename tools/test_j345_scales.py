#!/usr/bin/env python3
"""离线回归：假串口验证 j3/j4 拟合系数与 legacy 的实发力矩。不发任何真实命令。"""
import os, sys, types, time, threading, struct, math, subprocess, re
from pathlib import Path

ROOT=str(Path(__file__).resolve().parents[1])
SCRIPT=ROOT+'/scripts/gravity_comp.py'
PYTHON=sys.executable
HARNESS = r'''
import os, sys, types, time, threading, struct, math
SCRIPT=ROOT+'/scripts/gravity_comp.py'
sys.path.insert(0,ROOT+'/scripts')
sys.path.insert(0,ROOT+'/tools')
frames=[]
class FakePort:
    def __init__(self,*a,**k): self.in_waiting=0
    def write(self,d): frames.append(d); return len(d)
    def flush(self): pass
    def reset_input_buffer(self): pass
    def read(self,n=1): return b''
    def close(self): pass
fs=types.ModuleType('serial'); fs.Serial=FakePort; sys.modules['serial']=fs
ANGLES={'j1':87.6,'j2':0.0,'j3':90.0,'j4':0.0,'j5':0.0,'j6':-10.5}
rp=types.ModuleType('read_position'); rp.read_position=lambda p,n,t:(ANGLES['j%d'%n],0.0)
sys.modules['read_position']=rp
ct=types.ModuleType('capture_torque'); ct.read_property=lambda p,n,a,t:(0.0,0.0); ct.ADDR_TORQUE=38003
sys.modules['capture_torque']=ct
import termios,tty
termios.tcgetattr=lambda fd:[0]*7; termios.tcsetattr=lambda fd,w,a:None; tty.setcbreak=lambda fd:None
rfd,wfd=os.pipe()
def _read(n=1): return os.read(rfd,n).decode('ascii','ignore')
sys.stdin=types.SimpleNamespace(fileno=lambda:rfd, read=_read)
def feeder():
    time.sleep(1.0); os.write(wfd,b'g')
    time.sleep(0.3)
    for _ in range(20): os.write(wfd,b'+'); time.sleep(0.05)
    time.sleep(3.0); os.write(wfd,b'q')
threading.Thread(target=feeder,daemon=True).start()
sys.argv=['gravity_comp.py']+ARGV
src=open(SCRIPT,encoding='utf-8').read()
g={'__name__':'__main__','__file__':SCRIPT}
try: exec(compile(src,SCRIPT,'exec'),g)
except SystemExit: pass
from collections import Counter
cnt=Counter(); torques={}
for fr in frames:
    if len(fr)>=12:
        nid=int.from_bytes(fr[6:8],'big')>>5
        v=struct.unpack('<f',fr[8:12])[0]
        cnt[nid]+=1
        if nid not in torques or abs(v)>abs(torques[nid]): torques[nid]=v
print('RESULT', dict(sorted(cnt.items())), torques.get(3,0.0), torques.get(4,0.0))
'''

# 姿态 j3=90,j4=0,j5=0 → raw_j3=-2.0351, raw_j4=+0.4679
import yaml, mujoco, math
cfg=yaml.safe_load(open(ROOT+'/config/joint_mapping.yaml'))['dr_mirror']
joints={j['name']:j for j in cfg['joints']}
m=mujoco.MjModel.from_xml_path(os.environ.get('GRAVITY_MJCF', ROOT+'/mjcf/arm_urdf_6_gripper.xml'))
d=mujoco.MjData(m)
qdeg={'j1':87.6,'j2':0.0,'j3':90.0,'j4':0.0,'j5':0.0,'j6':-10.5}
for n,a in qdeg.items():
    idx=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)
    d.qpos[int(m.jnt_qposadr[idx])]=math.radians(a)
mujoco.mj_forward(m,d)
raw={n:float(d.qfrc_bias[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)]) for n in qdeg}
id2name={int(joints[n]['id']):n for n in qdeg}
n3,n4=3,4
print('raw_j3=%.4f raw_j4=%.4f  ids=(%d,%d)'%(raw['j3'],raw['j4'],n3,n4))

# j4 分项期望：姿态 φ=90°,j5=0 → -T3=0.46788, -T4=0 → tau_j4 = kf*(-T3)+kw*(-T4)
import sys as _sys
_sys.path.insert(0,ROOT+'/scripts')
import gravity_comp as _gc
C1,C2,C3,C4=(_gc.J2_TERM_COEF[k] for k in ('T1','T2','T3','T4'))
_q=qdeg
_t=math.radians(_q['j2']+_q['j3']); _f=_t-math.radians(_q['j4'])
_m3=-(C3*math.sin(_f)); _m4=-(C4*math.sin(math.radians(_q['j5']))*math.cos(_f))
def j4_exp(terms):
    return terms['kf']*_m3 + terms['kw']*_m4 if terms else 1.235*raw['j4']

CASES=[
 ('default=fit', ['--joints','j3,j4','--hold-others','--auto-enter','--enter-delay','0'], (1.617,_gc.J4_TERMS_DEFAULT)),
 ('--j3-preset legacy', ['--joints','j3,j4','--hold-others','--auto-enter','--enter-delay','0','--j3-preset','legacy'], (1.503,_gc.J4_TERMS_DEFAULT)),
 ('--j4-preset legacy', ['--joints','j3,j4','--hold-others','--auto-enter','--enter-delay','0','--j4-preset','legacy'], (1.617,None)),
 ('both legacy', ['--joints','j3,j4','--hold-others','--auto-enter','--enter-delay','0','--j3-preset','legacy','--j4-preset','legacy'], (1.503,None)),
]
ok_all=True
for name,argv,(k3,terms4) in CASES:
    code='ROOT=%r\nARGV=%r\n'%(ROOT,argv) + HARNESS
    p=subprocess.run([PYTHON,'-c',code],capture_output=True,text=True,timeout=120)
    line=[l for l in p.stdout.splitlines() if l.startswith('RESULT')]
    if not line:
        print(name,'FAIL',p.stdout[-300:],p.stderr[-300:]);ok_all=False;continue
    mm=re.match(r'RESULT (\{.*\}) (-?[0-9.eE+-]+) (-?[0-9.eE+-]+)',line[0])
    ids,t3,t4=mm.group(1),float(mm.group(2)),float(mm.group(3))
    exp3,exp4=k3*raw['j3'],j4_exp(terms4)
    ok=set(eval(ids).keys())=={n3,n4} and abs(t3-exp3)<1e-3 and abs(t4-exp4)<1e-3
    print('%-22s j3 expect%+.4f got%+.4f | j4 expect%+.4f got%+.4f | ids=%s  %s'%(
        name,exp3,t3,exp4,t4,ids,'OK' if ok else 'MISMATCH'))
    ok_all&=ok
print('\nALL OK' if ok_all else '\nSOME FAILED')
