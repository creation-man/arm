#!/usr/bin/env python3
"""离线回归：假串口/假角度/假终端，验证 j2 三种系数来源的实发力矩。
不发任何真实电机命令。"""
import os, sys, types, time, threading, struct, math, subprocess, re
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
SCRIPT = ROOT + '/scripts/gravity_comp.py'
PYTHON = sys.executable

HARNESS = r'''
import os, sys, types, time, threading, struct, math
SCRIPT = ROOT + '/scripts/gravity_comp.py'
sys.path.insert(0, ROOT + '/scripts')
sys.path.insert(0, ROOT + '/tools')
frames = []
class FakePort:
    def __init__(self, *a, **k): self.in_waiting = 0
    def write(self, data): frames.append(data); return len(data)
    def flush(self): pass
    def reset_input_buffer(self): pass
    def read(self, n=1): return b''
    def close(self): pass
fs = types.ModuleType('serial'); fs.Serial = FakePort; sys.modules['serial'] = fs
ANGLES = {'j1': 87.6, 'j2': -81.7, 'j3': -110.8, 'j4': 0.1, 'j5': -1.3, 'j6': -10.5}
rp = types.ModuleType('read_position')
rp.read_position = lambda port, node, timeout: (ANGLES['j%d' % node], 0.0)
sys.modules['read_position'] = rp
ct = types.ModuleType('capture_torque')
ct.read_property = lambda port, node, addr, timeout: (0.0, 0.0)
ct.ADDR_TORQUE = 38003
sys.modules['capture_torque'] = ct
import termios, tty
termios.tcgetattr = lambda fd: [0]*7
termios.tcsetattr = lambda fd, when, attr: None
tty.setcbreak = lambda fd: None
rfd, wfd = os.pipe()
def _read(n=1): return os.read(rfd, n).decode('ascii','ignore')
sys.stdin = types.SimpleNamespace(fileno=lambda: rfd, read=_read)
def feeder():
    time.sleep(1.0); os.write(wfd, b'g')
    time.sleep(0.3)
    for _ in range(20): os.write(wfd, b'+'); time.sleep(0.05)
    time.sleep(3.0); os.write(wfd, b'q')
threading.Thread(target=feeder, daemon=True).start()
sys.argv = ['gravity_comp.py'] + ARGV
src = open(SCRIPT, encoding='utf-8').read()
g = {'__name__': '__main__', '__file__': SCRIPT}
try: exec(compile(src, SCRIPT, 'exec'), g)
except SystemExit: pass
from collections import Counter
cnt = Counter(); torques = []
for fr in frames:
    if len(fr) >= 12:
        cnt[int.from_bytes(fr[6:8],'big') >> 5] += 1
        torques.append(struct.unpack('<f', fr[8:12])[0])
steady = [x for x in torques if abs(x) > 1e-6]
peak = max(steady, key=abs) if steady else 0.0
print('RESULT', dict(sorted(cnt.items())), '%.6f' % peak, '%.6f' % (torques[-1] if torques else 0.0))
'''

j2, j3, j4, j5 = 81.7, -110.8, 0.1, -1.3
t = math.radians(j2 + j3); f = t - math.radians(j4)
T = (-2.10203*math.sin(math.radians(j2)), -1.56797*math.sin(t),
     -0.46788*math.sin(f), 0.17983*math.sin(math.radians(j5))*math.cos(f))
raw = sum(T)

CASES = [
    ('default(no flag)=free', ['--joint','j2','--hold-others','--auto-enter','--enter-delay','0'],
     (1.7303, 1.6450, 1.4520, 2.2564)),
    ('--j2-preset free', ['--joint','j2','--hold-others','--auto-enter','--enter-delay','0','--j2-preset','free'],
     (1.7303, 1.6450, 1.4520, 2.2564)),
    ('--j2-preset fixed', ['--joint','j2','--hold-others','--auto-enter','--enter-delay','0','--j2-preset','fixed'],
     (1.7332, 1.6273, 1.4896, 1.7000)),
    ('--j2-terms override', ['--joint','j2','--hold-others','--auto-enter','--enter-delay','0','--j2-terms','1.85,1.40,1.20,1.10'],
     (1.85, 1.40, 1.20, 1.10)),
]
LEGACY = ('--j2-preset legacy', ['--joint','j2','--hold-others','--auto-enter','--enter-delay','0','--j2-preset','legacy'])

ok_all = True
for name, argv, k in CASES:
    code = f"ROOT = {ROOT!r}\nARGV = {argv!r}\n" + HARNESS
    p = subprocess.run([PYTHON, '-c', code],
                       capture_output=True, text=True, timeout=120)
    line = [l for l in p.stdout.splitlines() if l.startswith('RESULT')]
    if not line:
        print(f'{name:22s} FAIL  {p.stdout[-400:]} {p.stderr[-400:]}'); ok_all = False; continue
    m = re.match(r'RESULT (\{.*\}) (-?[0-9.]+) (-?[0-9.]+)', line[0])
    ids, peak, last = m.group(1), m.group(2), m.group(3)
    expect = -1 * sum(c*t_ for c, t_ in zip(k, T))
    ok = set(eval(ids).keys()) == {2} and abs(float(peak) - expect) < 1e-3
    print(f'{name:22s} expect={expect:+.4f}  got={float(peak):+.4f}  ids={ids}  last={float(last):+.4f}  {"OK" if ok else "MISMATCH"}')
    ok_all &= ok

name, argv = LEGACY
code = f"ROOT = {ROOT!r}\nARGV = {argv!r}\n" + HARNESS
p = subprocess.run([PYTHON, '-c', code], capture_output=True, text=True, timeout=120)
line = [l for l in p.stdout.splitlines() if l.startswith('RESULT')]
if line:
    m = re.match(r'RESULT (\{.*\}) (-?[0-9.]+) (-?[0-9.]+)', line[0])
    ids, peak, last = m.group(1), m.group(2), m.group(3)
    expect = -1 * 1.68 * 0.95 * raw
    ok = abs(float(peak) - expect) < 1e-3 and set(eval(ids).keys()) == {2}
    print(f'{name:22s} expect={expect:+.4f}  got={float(peak):+.4f}  ids={ids}  last={float(last):+.4f}  {"OK" if ok else "MISMATCH"}')
    ok_all &= ok
else:
    print(name, 'FAIL', p.stdout[-300:], p.stderr[-300:]); ok_all = False

print('\nALL OK' if ok_all else '\nSOME FAILED')
