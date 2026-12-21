"""Run BC's frozen training, checks and Metal study with the larger model dimensions."""
import argparse
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
import common
from shapes import TAG, D, Q, F, L, Packed
from specialize_case import SHAPES, BC

n, f, layers, q, taps = SHAPES[TAG]
if (n,f,layers,q) != (D,F,L,Q):
    raise ValueError('native and MLX dimensions disagree')
generated = Path('generated').resolve()
if (generated/'case.txt').read_text().strip() != TAG:
    raise ValueError('wrong generated files')
sys.path[:0] = [str(generated),str(BC)]
# Each stage runs in a fresh interpreter. Bind the BC imports before fitting.
common.D = D
import teacher
teacher.LAYERS = taps
import train


def vocabulary():
    # Only the tied vocabulary is needed for fitting and independent draft checks.
    packed = Packed('tied')
    q,s,b = [mx.array(packed.read(common.EMBED+'.'+k)) for k in ('weight','scales','biases')]
    return mx.dequantize(q,s.astype(mx.float32),b.astype(mx.float32),group_size=64,bits=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['teacher','wide','compact','tiny','oracle','metal','check'])
    stage = parser.parse_args().stage
    train.vocabulary = vocabulary
    if stage == 'teacher':
        from shortlist import fit
        fit()
        mx.clear_cache()
        teacher.main()
    elif stage in ('wide','compact','tiny'):
        train.WIDTH = {'wide':640,'compact':256,'tiny':128 if TAG=='a' else 64}[stage]
        train.main()
        if stage != 'wide':
            if Path('learned.u16').read_bytes() != Path('../learned.u16').read_bytes():
                raise ValueError('different vocabulary shortlist')
            mx.clear_cache()
            import compact
            compact.WIDTH = train.WIDTH
            compact.main()
    elif stage == 'oracle':
        import oracle
        oracle.main()
    elif stage == 'check':
        import check_compact
        check_compact.main()
    elif stage == 'metal':
        from gpu import Predictor, read_model
        import stream
        Predictor(read_model()).check()
        mx.clear_cache()
        stream.main()


if __name__ == '__main__':
    main()
