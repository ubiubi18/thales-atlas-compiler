"""A within-prompt crossover for the output projection."""
from contextlib import ExitStack
import hashlib
import subprocess as sp

prompts=[
    'In the old library, the map had been hidden for',
    'The author begins the introduction by explaining why',
    'The difference between a planet and a star is',
    'To calculate the average of three numbers, first',
    'def fibonacci(n):',
    'Am frühen Morgen stand der Zug schon am Bahnsteig und',
    'The following ingredients are needed to make bread: flour,',
    'When the engineers inspected the bridge, they found',
]
with ExitStack() as stack:
    jobs={}
    for name in ['both','head6']:
        p=stack.enter_context(sp.Popen(['./'+name,'auto.gguf'],text=True,
                     stdin=sp.PIPE,stdout=sp.PIPE))
        if p.stdout.readline().strip()!='ready':
            raise RuntimeError(name)
        jobs[name]=p
    for i,prompt in enumerate(prompts):
        expected=None
        order=list(jobs)[::(-1 if i%2 else 1)]
        for j,name in enumerate(order+order[::-1]):
            p=jobs[name]
            p.stdin.write(f'{i} {prompt}\n')
            p.stdin.flush()
            row=p.stdout.readline().rstrip('\n').split('\t')
            if len(row)!=11 or row[:2]!=['gen',str(i)] or int(row[3])<2:
                raise RuntimeError('invalid generation')
            key=(row[2],row[3],hashlib.sha256(row[-1].encode()).hexdigest())
            if expected is not None and key!=expected:
                raise RuntimeError('output differs')
            expected=key
            print(i,j,name,*row[2:-1],key[-1],sep='\t',flush=True)
    for p in jobs.values():
        p.stdin.close()
        if p.wait()!=0:
            raise RuntimeError('shutdown error')
print('end',flush=True)
