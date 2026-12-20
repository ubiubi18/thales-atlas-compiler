"""Private WikiText windows for cross-channel Q4 rounding and the BC follow-up."""
from pathlib import Path
import csv
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from inputs import verify, FILES, WIKI
from common import panel, write, digest, V

# (name, first offset, number of windows, width, stride)
SPECS = {
    'validation': [('extra', 110000, 64, 128, 1024), ('probe', 22000, 8, 128, 1024),
                   ('develop', 186000, 24, 48, 1024)],
    'test': [('fresh', 512, 128, 129, 1024), ('speed', 220000, 48, 48, 1024),
             ('confirm', 768, 128, 129, 1024)]
}

ROOT = Path(__file__).parent

def private_panel(name):
    with (ROOT/'results/panels.csv').open() as f:
        item = next(x for x in csv.DictReader(f) if x['panel']==name)
    path = name+'.u32'
    if digest(path) != item['sha256']:
        raise ValueError('input digest mismatch')
    return np.fromfile(path,'<u4').reshape(int(item['windows']),int(item['width']))

def main():
    for name in ('model.safetensors','config.json','tokenizer.json'):
        verify(Path('original') / name, FILES[name])
    enc = Tokenizer.from_file('original/tokenizer.json')
    rows = []
    for split,specs in SPECS.items():
        path = Path('wiki-' + split + '.parquet')
        verify(path, WIKI[split])
        text = '\n'.join(pq.read_table(path)['text'].to_pylist())
        stream = np.asarray(enc.encode(text, add_special_tokens=False).ids, dtype='<u4')
        used = np.zeros(len(stream), bool)
        previous = [('cal',0),('check',70000)] if split == 'validation' else [('test',0),('bench',185000)]
        for old,start in previous:
            for i,window in enumerate(panel(old)):
                pos = start + i*1024
                if not np.array_equal(stream[pos:pos+len(window)],window):
                    raise ValueError('AX window drift')
                used[pos:pos+len(window)] = True
        for name,start,n,width,stride in specs:
            ids = []
            for i in range(n):
                pos = start + i*stride
                if pos+width > len(stream) or used[pos:pos+width].any():
                    raise ValueError('range or overlap')
                used[pos:pos+width] = True
                ids.append(stream[pos:pos+width])
            a = np.stack(ids)
            if np.unique(a,axis=0).shape[0] != n or a.max() >= V:
                raise ValueError('duplicate or invalid window')
            a.tofile(name+'.u32')
            rows.append(dict(panel=name,split=split,start=start,windows=n,width=width,
                             stride=stride,sha256=digest(name+'.u32')))
    write('panels.csv',rows)
    recorded = Path(__file__).parent / 'results/panels.csv'
    if recorded.exists() and recorded.read_bytes() != Path('panels.csv').read_bytes():
        raise ValueError('panel drift')

if __name__ == '__main__':
    main()
