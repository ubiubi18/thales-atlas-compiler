"""Freeze the validation winner before opening the test split."""
import csv, hashlib, re
from pathlib import Path
scores = {}
with open('results/T-selection.csv', 'w') as f:
    out = csv.writer(f, lineterminator='\n')
    out.writerow(['model','bytes','selection_ppl','sha256'])
    for name in ['arm','mix','calibrated','auto']:
        report = Path(name+'.select.log').read_text()
        assert '24 chunks, n_ctx=512' in report
        ppl = float(re.search(r'Final estimate: PPL = ([\d.]+)', report)[1])
        path = Path(name+'.gguf')
        size = path.stat().st_size
        with path.open('rb') as model:
            out.writerow([name,size,ppl,hashlib.file_digest(model,'sha256').hexdigest()])
        if size <= 380_000_000:
            scores[name] = ppl
if min(scores, key=scores.get) != 'auto':
    raise SystemExit('Validation winner changed. Revisit model selection before running the test set.')
