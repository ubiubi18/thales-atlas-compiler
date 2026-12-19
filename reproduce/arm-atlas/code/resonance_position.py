"""Does the repeatable position component cover the cost of its parameters?"""
from pathlib import Path
import subprocess
import numpy as np
from resonance_capture import MODES, PRIVATE, RAW, SEEDS, accumulation_width, capture, corpus, digest, store


def prediction(method, mean, width):
    t = np.arange(64)
    if method=='table':
        encoded = np.rint(mean).astype('<i4').tobytes()
        restored = np.frombuffer(encoded, dtype='<i4').reshape(64,896)
    elif method=='constant':
        encoded = np.rint(mean.mean(0)).astype('<i4').tobytes()
        restored = np.broadcast_to(np.frombuffer(encoded,dtype='<i4'),mean.shape)
    else:
        if method=='trend':
            u = 2*t/63-1
            basis = np.stack((u,u**2),axis=1)
        else:
            angle = 2*np.pi*t/64
            basis = np.stack((np.cos(angle),np.sin(angle)),axis=1)
        q = np.rint(basis*16384).astype('<i2')
        design = np.column_stack((np.ones(64),q.astype('f8')/16384))
        coeff = np.rint(np.linalg.lstsq(design,mean,rcond=None)[0])
        assert np.abs(coeff).max() < 2**31
        if method=='shifted':
            q = np.roll(q,16,axis=0)
        encoded = q.tobytes()+coeff.astype('<i4').tobytes()
        # The decoder has access only to the serialized parameters.
        phase = np.frombuffer(encoded,dtype='<i2',count=128).reshape(64,2).astype('i8')
        coeff = np.frombuffer(encoded,dtype='<i4',offset=256).reshape(3,896).astype('i8')
        restored = coeff[0]+((phase@coeff[1:]+8192)>>14)
    limit = 1<<(width-1)
    return restored.clip(-limit,limit-1).astype('<i4'), len(encoded)


def main():
    chunks = corpus('test').unfold(0,64,64)
    available = np.arange(len(chunks))
    for key in (5722,6722):
        used = np.random.default_rng(key).choice(available,128,replace=False)
        available = np.setdiff1d(available,used)
    indices = np.random.default_rng(7722).choice(available,128,replace=False)
    windows = chunks[indices]
    fingerprint = digest(windows.numpy().astype('u1'))
    binary = Path('bin/resonance_position')
    binary.parent.mkdir(exist_ok=True)
    subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra',Path(__file__).with_suffix('.cpp'),
                    '-o',binary],check=True)
    results = []
    for mode in MODES:
        bits = accumulation_width(mode)
        for seed in SEEDS:
            _, x = next(capture(mode,seed,{'unseen':windows}))
            assert x.shape==(128,64,896)
            mean = np.fromfile(PRIVATE/f'{mode}-{seed}-validation.i32',
                               dtype='<i4').reshape(64,64,896).mean(0)
            encoded = bytearray(x.tobytes())
            budgets = dict(fixed=0, pack=0, previous=0, echo=0)
            for name in ('constant','harmonic','shifted','trend','table'):
                template, budgets[name] = prediction(name,mean,bits)
                encoded.extend(template.tobytes())
            raw = subprocess.run([binary,str(bits)],input=encoded,stdout=subprocess.PIPE,check=True)
            data_hash = digest(x)
            for (method,params),line in zip(budgets.items(),raw.stdout.splitlines(),strict=True):
                count, tag1 = map(int,line.split())
                positions = len(x)*64
                # One type byte plus private parameters. Each upload frame has
                # an 8-byte envelope and an 8-byte acknowledgement.
                setup = 41024 if bits==30 else 65600
                if params:
                    setup += 1+params+16*((params+1+65534)//65535)
                phase_bytes = positions if params and method!='constant' else 0
                wire = count+positions*(704+80)+phase_bytes
                results.append(dict(mode=mode,seed=seed,method=method,positions=positions,
                                    checked_integers=x.size,parameters=params,setup_bytes=setup,
                                    phase_bytes=phase_bytes,tag1=tag1,payload_bytes=count,wire_bytes=wire,
                                    source_windows_sha256=fingerprint,integer_sha256=data_hash))
            print(mode,seed,'position templates checked',flush=True)
    store(RAW/'resonance-position.csv',results)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use ordinary Python with assertions enabled')
    main()
