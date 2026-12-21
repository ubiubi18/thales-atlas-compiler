"""External evaluation on Shakespeare's Sonnets, Gutenberg 1041. No fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np

import check_deploy as cpu
import grid_design as design
from grid_study import ROOT, OUT, SPLITS
import language as lm
from restore import expand

SOURCE = 'https://www.gutenberg.org/cache/epub/1041/pg1041.txt'
SHA = '4a3a5466591e30ca93b2c19daeb24770bb08833b57b1616c972b97246e23580f'


def prepare(path, corpus):
    alphabet, _, _ = lm.corpus(corpus)
    text = path.read_bytes()
    if lm.digest(text) != SHA:
        raise ValueError(f'Expected the archived edition of {SOURCE} with SHA256 {SHA}')
    body = text.decode('utf-8-sig').replace('\r\n','\n').split('*** START',1)[1].split('*** END',1)[0]
    sections = re.split(r'(?m)^[IVXLC]+$', body)[1:]
    punctuation = str.maketrans({'’':"'",'‘':"'",'—':'-','(':None,')':None})
    poems = ['\n'.join(line.strip() for line in p.strip().splitlines()).translate(punctuation).encode('ascii')
             for p in sections]
    assert len(poems) == 154 and all(len(p)>lm.C and set(p)<=set(alphabet) for p in poems)
    # A target is eligible only inside its own poem. Exclude every exact
    # context+target shared with any part of Tiny Shakespeare, including tests.
    width = lm.C + 1
    original = corpus.read_bytes()
    candidates = {p[j:j+width] for p in poems for j in range(len(p)-lm.C)}
    matches = candidates.intersection(original[j:j+width] for j in range(len(original)-lm.C))
    raw = b''.join(poems)
    valid = np.zeros(len(raw), dtype=bool)
    offset = 0
    for p in poems:
        valid[offset:offset+len(p)-lm.C] = [p[j:j+width] not in matches for j in range(len(p)-lm.C)]
        offset += len(p)
    n = int(valid.sum())
    tokens = np.frombuffer(raw.translate(bytes.maketrans(alphabet,bytes(range(lm.V)))), 'u1')
    report = dict(source=SOURCE, source_sha256=SHA, poems=len(poems), normalized_sha256=lm.digest(raw),
                  bytes=len(raw), targets=n, excluded_matches=len(raw)-lm.C*len(poems)-n)
    return tokens, valid[:-lm.C], report


def evaluate(lib, archive, tokens, mask):
    logits = cpu.Runner(lib, 2, archive).scores(tokens)
    assert np.array_equal(logits, cpu.Runner(lib, 0, expand(archive)).scores(tokens))
    z = logits[mask].astype(np.float64)/2048
    target = tokens[lm.C:][mask]
    z -= z.max(axis=1, keepdims=True)
    loss = np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(z)),target]
    return dict(correct=int((z.argmax(1)==target).sum()), bpc=float(loss.mean()/np.log(2)),
                scores_sha256=hashlib.sha256(logits[mask]).hexdigest())


def run(corpus, sonnets, directory, names):
    tokens, mask, result = prepare(sonnets, corpus)
    result['models'] = []
    with tempfile.TemporaryDirectory() as work:
        lib = cpu.build(Path(work)/'deploy.dylib')
        for seed in SPLITS['suffix'] + SPLITS['prefix']:
            for name in names:
                stem = directory / f'{name}-{seed}'
                archive = stem.with_suffix('.tz').read_bytes()
                digest = lm.digest(archive)
                assert digest == json.loads(stem.with_suffix('.json').read_bytes())['archive_sha256']
                row = evaluate(lib,archive,tokens,mask)
                result['models'].append(dict(name=name, seed=seed, archive_sha256=digest, **row))
            print(seed, result['targets'], 'targets per model', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=lm.SOURCE)
    parser.add_argument('--sonnets', type=Path, default=ROOT/'data'/'pg1041.txt')
    parser.add_argument('--directory', type=Path, default=OUT)
    args = parser.parse_args()
    result = run(args.corpus, args.sonnets, args.directory, design.FINAL)
    (args.directory/'sonnets.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
