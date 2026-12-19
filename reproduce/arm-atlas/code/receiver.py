"""Pack signed outputs of the two measured datapaths and time an independent C++ receiver."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import numpy as np
from am_spec import BANKS, bank_width, accumulation_width

PRIVATE = Path('private/feedback')


def pack(values, bits):
    # Groups of eight signed integers, least significant bit first with no padding.
    assert values.min() >= -(1 << (bits-1)) and values.max() < (1 << (bits-1))
    mask = (1 << bits)-1
    return b''.join(sum((int(x) & mask) << (j*bits) for j,x in enumerate(group))
                    .to_bytes(bits, 'little') for group in values.reshape(-1,8))


def fixture(mode):
    words = json.loads((PRIVATE/(mode+'.json')).read_bytes())['gains']
    gains = np.frombuffer(np.asarray(words,dtype='<u4').tobytes(),dtype='<u2')
    assert len(gains)==896 and gains.min()>0
    with np.load(PRIVATE/'traces'/(mode+'.npz'),allow_pickle=False) as t:
        y = np.concatenate([t[f'y{i}'] for i in range(8)],axis=1).astype('<i8')
    assert y.shape==(64,896)
    # Exact inverse of a verified row gain, performed outside the timed section.
    raw = y // gains
    assert np.array_equal(raw*gains,y)
    return gains.tobytes()+y.tobytes()+pack(y,bank_width(mode))+pack(raw,accumulation_width(mode))


def main():
    mac = platform.system()=='Darwin'
    binary = Path('bin/receiver')
    binary.parent.mkdir(exist_ok=True)
    subprocess.run(['clang++' if mac else 'g++','-std=c++17','-Wall','-Wextra','-O3',
                    '-mcpu=apple-m1' if mac else '-mcpu=cortex-a72',
                    Path(__file__).with_suffix('.cpp'),'-o',binary],check=True)
    rows = ['mode,round,position,path,bits,gain_bytes,verified_values,frames,ns_per_frame,fixture_sha256']
    for mode in BANKS:
        if mode=='dense4_pack':
            continue
        data = fixture(mode)
        digest = hashlib.sha256(data).hexdigest()
        result = subprocess.run([binary, mode],input=data,stdout=subprocess.PIPE,check=True)
        measured = result.stdout.decode('ascii').splitlines()
        assert len(measured)==16
        rows.extend(item+','+digest for item in measured)
    Path('raw').mkdir(exist_ok=True)
    Path('raw/receiver-host.csv').write_text('\n'.join(rows)+'\n')
    print('Compared packed returns and row gain restoration in 48 timed trials.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    main()
