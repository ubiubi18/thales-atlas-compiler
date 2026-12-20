"""A new BA panel reserved for the adaptive follow-up."""
import csv
import numpy as np
import hashlib, json
from pathlib import Path
from panels_ba import HERE, get, DATA, TOKEN_SHA, TOK, vocab


def main():
    root = Path('source')
    _, encode = vocab(get(TOK, root/'tokenizer.bin', TOKEN_SHA).read_bytes())
    seen = set()
    for path in ('aw/cal','aw/eval','aw/confirm','aw/replicate','fit','tune','test'):
        panel = np.fromfile(path+'.u16','<u2').reshape(-1,64)
        seen.update(tuple(r[:16]) for r in panel)
    chosen = []
    for offset in range(8400,9200,100):
        url = DATA + f'&split=validation&offset={offset}&length=100'
        rows = json.loads(get(url, root/f'validation-{offset}.json').read_bytes())['rows']
        for i,row in enumerate(rows):
            if row['row_idx'] != offset+i:
                raise ValueError('bad row ordering')
            text = row['row']['text']
            if not text.isascii():
                continue
            ids = tuple(encode(text[:600])[:64])
            if len(ids)==64 and ids[:16] not in seen:
                seen.add(ids[:16])
                chosen.append(ids)
            if len(chosen)==192:
                break
        if len(chosen)==192:
            break
    if len(chosen)!=192:
        raise ValueError('insufficient prefixes')
    data = np.asarray(chosen,'<u2').tobytes()
    Path('follow.u16').write_bytes(data)
    with open('follow.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['name','split','offset','last','prefixes','length','sha256'])
        out.writerow(['follow','validation',8400,offset+i,192,64,hashlib.sha256(data).hexdigest()])
    ref = HERE/'results'/'follow.csv'
    if ref.exists() and ref.read_bytes()!=Path('follow.csv').read_bytes():
        raise ValueError('input digest mismatch')


if __name__ == '__main__':
    main()
