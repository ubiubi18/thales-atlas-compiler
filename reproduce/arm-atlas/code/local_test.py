"""Small integration test of the actual offline CLI, including reuse of a single worker."""
import json
from pathlib import Path
import subprocess
import sys
from local import display

SCRIPT = Path(__file__).with_name('local.py')


def process(mode, lines, *args):
    # A missing newline in the framed protocol must fail instead of hanging forever.
    run = subprocess.run([sys.executable, '-B', SCRIPT, '--jsonl', '--mode', mode, *args],
                         input=b'\n'.join(lines)+b'\n', capture_output=True, check=True, timeout=360)
    rows = [json.loads(s) for s in run.stdout.splitlines()]
    assert len(rows)==len(lines)
    return rows


def batch(prompts, limit=1):
    return json.dumps(dict(prompts=prompts,max_tokens=limit)).encode()


def main():
    first = batch(['The rain fell\non the street', 'Im Frühling', '春天'],[3,2,1])
    invalid = [b'{',batch(['a'],0),batch(['x']*9),batch(['']),batch(['first']*2,[2]),
               batch([' tea'*280]),batch(['a'],True),b'{"prompts":["\\ud800"]}']
    check = process('shared',[first,*invalid,batch(['Only one'],2),first])
    assert all(list(item)==['error'] for item in check[1:-2])
    assert check[0]['results']==check[-1]['results']
    assert len(check[-2]['results'])==1
    assert check[0]['prefix_tokens']==0
    assert [item['tokens'] for item in check[0]['results']]==[3,2,1]
    assert check[0]['results']==process('stock',[first])[0]['results']
    base='The red fox was looking at the '
    pairs=[batch([base+'tree',base+s], [3,1]) for s in ('lake','house')]
    a,b=process('prefix',pairs)
    assert a['prefix_tokens']==b['prefix_tokens']>0
    assert a['prompt_tokens']==b['prompt_tokens']
    assert a['evaluated_tokens']==a['prompt_tokens']-a['prefix_tokens']
    assert a['results'][0]==b['results'][0]
    assert display('\x1b[0m\nX\u202e')==' [0m X '
    print('PASS: CLI framing, UTF-8, per-request limits, invalid batches, recovery, isolation, stock agreement')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    main()
