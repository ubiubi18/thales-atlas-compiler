"""Recreate only the AX and BB windows used here, with their original checksums."""
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from inputs import fetch, verify, FILES, WIKI, DATA
from panels import SPECS, private_panel
from common import panel, V


def main():
    encoder = Path('original/tokenizer.json')
    verify(encoder,FILES[encoder.name])
    enc = Tokenizer.from_file(str(encoder))
    for split, expected in WIKI.items():
        path = Path('wiki-'+split+'.parquet')
        fetch(path,DATA+split+'-00000-of-00001.parquet',expected)
        text = '\n'.join(pq.read_table(path)['text'].to_pylist())
        stream = np.asarray(enc.encode(text,add_special_tokens=False).ids,dtype='<u4')
        used = np.zeros(len(stream),bool)
        specs = list(SPECS[split])
        if split=='validation':
            specs.append(('cal',0,16,128,1024))
        for name,start,n,width,stride in specs:
            rows = []
            for offset in range(start,start+n*stride,stride):
                sl = slice(offset,offset+width)
                if used[sl].any() or offset+width>len(stream):
                    raise ValueError('invalid range')
                rows.append(stream[sl])
                used[sl] = True
            sample = np.stack(rows)
            out = Path(name+'.u32')
            if sample.max()>=V or np.unique(sample,axis=0).shape[0]!=n:
                raise ValueError('invalid token window')
            if not out.exists():
                sample.tofile(out)
            reference = panel(name) if name=='cal' else private_panel(name)
            if not np.array_equal(sample,reference):
                raise ValueError('wrong panel '+name)
            print(name,n,width)


if __name__ == '__main__':
    main()
