"""Time the CPU codecs using the exact two 32-position feedback sequences."""
from pathlib import Path
import hashlib
import platform
import subprocess
from receiver import fixture

code = Path(__file__).with_suffix('.cpp')
mac = platform.system()=='Darwin'
binary = Path('bin/resonance_host')
binary.parent.mkdir(exist_ok=True)
subprocess.run(['clang++' if mac else 'g++','-std=c++17','-Wall','-Wextra','-O3',
                '-mcpu=apple-m1' if mac else '-mcpu=cortex-a72',code,'-o',binary],check=True)
original = fixture('thales17')
# 16-bit gains, validated scaled 64-bit totals, then the original receiver payload.
data = original[:896*2+896*64*8] + original[-896*64*30//8:]
digest = hashlib.sha256(data).hexdigest()
result = subprocess.run([binary],input=data,stdout=subprocess.PIPE,check=True)
rows = result.stdout.decode('ascii').splitlines()
if len(rows)!=64:
    raise ValueError('incomplete timing data')
header = 'round,position,method,damping_q8,payload_bytes,checked_integers,timed_positions,encode_ns,decode_restore_ns,fixture_sha256'
Path('raw').mkdir(exist_ok=True)
Path('raw/resonance-host.csv').write_text(header+'\n'+''.join(line+','+digest+'\n' for line in rows))
print('Checked and timed eight encoders and decoders over eight rotated rounds.')
