"""Run one local Qwen3 completion batch, or read JSON objects from standard input."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unicodedata

MODEL = '7ae21aae2c78d694f09d062935c9907e25e9da45c77a27840226e204686cb68d'


def validate(obj, default):
    if not isinstance(obj, dict) or set(obj)-{'prompts', 'max_tokens'}:
        raise ValueError('expected prompts and optional max_tokens')
    prompts = obj.get('prompts')
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= 8:
        raise ValueError('use one to eight prompts')
    limits = obj.get('max_tokens', default)
    if type(limits) is int:
        limits = [limits]*len(prompts)
    if (not isinstance(limits, list) or len(limits) != len(prompts)
            or not all(type(v) is int and 1 <= v <= 128 for v in limits)):
        raise ValueError('max_tokens must be 1..128, or one such limit per prompt')
    if any(not isinstance(s, str) or not s or len(s.encode('utf-8')) > 16384 for s in prompts):
        raise ValueError('each prompt must contain 1..16384 UTF-8 bytes')
    return [(v, s.encode('utf-8')) for s,v in zip(prompts,limits)]


def request(worker, items):
    worker.stdin.write(f'{len(items)}\n'.encode())
    for limit, data in items:
        worker.stdin.write(f'{limit} {len(data)}\n'.encode()+data+b'\n')
    worker.stdin.flush()
    status = worker.stdout.readline().decode('ascii').strip()
    if status.startswith('ERR '):
        raise ValueError(status[4:])
    fields = status.split()
    if len(fields) != 6 or fields[0] != 'OK':
        raise RuntimeError('worker did not return a valid result')
    results = []
    for _ in items:
        row = worker.stdout.readline().split()
        if len(row) != 3:
            raise RuntimeError('incomplete output header')
        tokens, stopped, size = map(int,row)
        if not 0 <= size <= 128*1024:
            raise RuntimeError('invalid output size')
        data = worker.stdout.read(size)
        if len(data) != size:
            raise RuntimeError('incomplete output text')
        results.append(dict(text=data.decode('utf-8',errors='replace'),
                            tokens=tokens, finish='end' if stopped else 'limit'))
    return dict(prompt_tokens=int(fields[1]), evaluated_tokens=int(fields[2]),
                prefix_tokens=int(fields[3]), prefill_ms=float(fields[4]),
                total_ms=float(fields[5]), results=results)


def display(s):
    # Keep terminal control and bidirectional formatting characters out of the plain CLI.
    return ''.join(' ' if unicodedata.category(c) in ('Cc','Cf') else c for c in s)


def print_answers(result):
    for i,item in enumerate(result['results'],1):
        print(f"[{i}] {display(item['text'])}")


def interactive(worker, limit):
    print('Qwen3-0.6B-Base · offline text completion')
    print('Enter up to eight prefixes, one per line. A blank line runs the batch or exits if empty.')
    while True:
        prompts = []
        for i in range(8):
            try:
                line = input(f'[{i+1}] > ')
            except EOFError:
                line = ''
            if not line:
                break
            prompts.append(line)
        if not prompts:
            break
        try:
            result = request(worker,validate({'prompts':prompts},limit))
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            continue
        print_answers(result)
        print(f"Batch completed in {result['total_ms']:.0f} ms of model time.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prompts', nargs='*')
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--mode', choices=('shared','stock','prefix','cache','cache2'), default='shared',
                        help='cache and cache2 need their own builds. Experimental prefix sharing can change outputs')
    parser.add_argument('--threads', type=int, choices=(2,3,4), default=2,
                        help='CPU threads for cache2 only (default 2)')
    parser.add_argument('--reuse-prefix', action='store_true',
                        help='cache2 only. Retain the previous single prompt in memory for one trusted session')
    io = parser.add_mutually_exclusive_group()
    io.add_argument('--interactive', action='store_true', help='enter batches of prompts in a terminal')
    io.add_argument('--jsonl', action='store_true', help='read local batches until EOF, one JSON object per line')
    parser.add_argument('--work', type=Path, default=Path.cwd(), help='directory containing the batch build')
    opts = parser.parse_args()
    if opts.reuse_prefix and opts.mode != 'cache2':
        parser.error('prefix retention requires --mode cache2')
    if opts.threads != 2 and opts.mode != 'cache2':
        parser.error('select --mode cache2 to change the CPU thread count')
    if opts.mode == 'prefix':
        print('Experimental prefix sharing can change predictions.', file=sys.stderr)
    if (opts.jsonl or opts.interactive) == bool(opts.prompts):
        parser.error('pass prompts or choose --interactive or --jsonl')
    if not 1 <= opts.max_tokens <= 128:
        parser.error('max_tokens must be between 1 and 128')
    if opts.prompts:
        try:
            items = validate({'prompts':opts.prompts}, opts.max_tokens)
        except ValueError as exc:
            parser.error(str(exc))
    root = opts.work.resolve()/'batch'
    build = {'cache':'au','cache2':'au2'}.get(opts.mode)
    binary = root/'bin'/((build or 'local')+'_worker')
    if build and not binary.is_file():
        parser.error(f'prepare the AU backend and run bash kit/code/{build}.sh worker first')
    if not binary.is_file() or not (root/'compact.gguf').is_file():
        parser.error('prepare the AL runtime and run bash kit/code/batch.sh --local first')
    with (root/'compact.gguf').open('rb') as model:
        if hashlib.file_digest(model, 'sha256').hexdigest() != MODEL:
            parser.error('unexpected compact.gguf hash')
    env = os.environ.copy()
    if sys.platform.startswith('linux'):
        env['LD_LIBRARY_PATH'] = str(root/'lib')
    command = [binary,opts.mode]
    if opts.mode == 'cache2':
        command.append(str(opts.threads))
        if opts.reuse_prefix:
            command.append('reuse')
    with subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as worker:
        try:
            if opts.interactive:
                interactive(worker,opts.max_tokens)
            elif opts.jsonl:
                for line in sys.stdin.buffer:
                    try:
                        items = validate(json.loads(line),opts.max_tokens)
                        result = request(worker,items)
                    except (ValueError,RecursionError) as exc:
                        # Keep user-supplied JSON and prompts out of errors.
                        result = {'error':str(exc) if type(exc) is ValueError and
                                  str(exc).startswith(('each prompt','use one','max_tokens','expected prompts'))
                                  else 'invalid JSON batch'}
                    print(json.dumps(result,ensure_ascii=True),flush=True)
            else:
                print_answers(request(worker,items))
        finally:
            worker.stdin.close()
        if worker.wait():
            raise RuntimeError('worker failed')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error))
