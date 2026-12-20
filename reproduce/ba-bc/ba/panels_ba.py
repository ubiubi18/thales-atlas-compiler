"""Build disjoint private TinyStories query panels for BA."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'av-az' / 'aw'))
from panels import DATA, TOK, TOKEN_SHA, get, vocab

# Keep all 16-token prefixes disjoint, including AW and the prior AY probes.
PANELS = [('fit', 'train', 1000, 640), ('tune', 'train', 4000, 128),
          ('test', 'validation', 6000, 256)]


def main():
    root = Path('source')
    root.mkdir(exist_ok=True)
    _, encode = vocab(get(TOK, root/'tokenizer.bin', TOKEN_SHA).read_bytes())
    seen = set()
    for name in ('cal', 'eval', 'confirm', 'replicate'):
        panel = np.fromfile(Path('aw')/(name+'.u16'), '<u2').reshape(-1, 64)
        seen.update(tuple(r[:16]) for r in panel)
    with open('panels.csv', 'w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['name','split','offset','last','prefixes','length','sha256'])
        for name, split, start, count in PANELS:
            selected = []
            for offset in range(start, start + 2300, 100):
                url = DATA + f'&split={split}&offset={offset}&length=100'
                rows = json.loads(get(url, root/f'{split}-{offset}.json').read_bytes())['rows']
                for i, row in enumerate(rows):
                    if row['row_idx'] != i + offset:
                        raise ValueError('bad row ordering')
                    text = row['row']['text']
                    if not text.isascii():
                        continue
                    ids = tuple(encode(text[:600])[:64])
                    if len(ids) != 64 or ids[:16] in seen:
                        continue
                    seen.add(ids[:16])
                    selected.append(ids)
                    if len(selected) == count:
                        break
                print(name, offset, len(selected), flush=True)
                if len(selected) == count:
                    break
            if len(selected) != count:
                raise ValueError('insufficient distinct prefixes')
            buf = np.asarray(selected, '<u2').tobytes()
            Path(name+'.u16').write_bytes(buf)
            out.writerow([name, split, start, offset+i, count, 64, hashlib.sha256(buf).hexdigest()])
    expected = HERE/'results'/'panels.csv'
    if expected.exists() and expected.read_bytes() != Path('panels.csv').read_bytes():
        raise ValueError('input digest mismatch')


if __name__ == '__main__':
    main()
