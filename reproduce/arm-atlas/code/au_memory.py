"""Measure each worker's peak resident memory in a fresh process on an uneven batch."""
import csv
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from local import request, validate


def probe(mode):
    # This interpreter starts exactly one child, so RUSAGE_CHILDREN belongs to that worker.
    root = Path.cwd()/'batch'
    workers = {'shared':'local_worker','cache-fixed':'au_worker','cache':'au_worker','cache2':'au2_worker'}
    command = [root/'bin'/workers[mode], mode]
    if mode=='cache2':
        command.append('2')
    env = os.environ.copy()
    if sys.platform.startswith('linux'):
        env['LD_LIBRARY_PATH'] = str(root/'lib')
    prompts = ['In a busy harbor the sailors', 'When the fog finally lifted',
               'A melody written for the violin', 'On a map of the night sky',
               'The discovery of a new species', 'A letter from the museum',
               'An old recipe for bread', 'Inside the wooden chest']
    limits = list(range(20,5,-2))
    with subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as worker:
        try:
            request(worker,validate({'prompts':['The garden'],'max_tokens':1},1))
            result = request(worker,validate({'prompts':prompts, 'max_tokens':limits},1))
        finally:
            worker.stdin.close()
        if worker.wait():
            raise RuntimeError('worker failed')
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result['peak_rss_bytes'] = usage.ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    assert [r['tokens'] for r in result['results']] == limits
    # In-memory pipe to the parent only. The public CSV has no text or prompts.
    return result


def main(cache2):
    if cache2:
        modes = ('cache','cache2','cache2','cache','cache2','cache','cache','cache2')
    else:
        modes = ('shared','cache-fixed','cache','cache','cache-fixed','shared')
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['order','mode','requests','input_ids','generated_ids','first_ms','total_ms',
                     'peak_rss_bytes','same_results'])
    expected = None
    for i, mode in enumerate(modes):
        data = subprocess.check_output([sys.executable,'-B',__file__,'--private',mode])
        run = json.loads(data)
        if expected is None:
            expected = run['results']
        assert expected==run['results']
        writer.writerow([i,mode,len(expected),run['prompt_tokens'],sum(r['tokens'] for r in expected),
                         run['prefill_ms'],run['total_ms'],run['peak_rss_bytes'],1])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    if len(sys.argv)==3 and sys.argv[1]=='--private':
        print(json.dumps(probe(sys.argv[2])))
    elif sys.argv[1:] in ([],['--cache2']):
        main(bool(sys.argv[1:]))
    else:
        raise SystemExit('usage: au_memory.py [--cache2]')
