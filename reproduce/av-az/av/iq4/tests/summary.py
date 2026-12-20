from pathlib import Path
import csv
import sys

if not __debug__:
    raise SystemExit('Run without -O')
for phase in ['before','after']:
    with (Path(sys.argv[1])/f'graph-{phase}.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert [int(r['batch']) for r in rows]==list(range(1,13))
    for r in rows:
        n=int(r['batch'])
        assert int(r['outputs'])==512*n
        assert int(r['abs_over_1e_4'])==(512*(n%4) if phase=='before' else 0)
        if phase=='after' or n%4==0:
            assert float(r['max_abs'])<=1e-4 and int(r['top_row_changes'])==0
    print(phase, {k:sum(int(r[k]) for r in rows)
                  for k in ('outputs','bit_diff','abs_over_1e_4','top_row_changes')})
    print('largest absolute difference', max(float(r['max_abs']) for r in rows))
