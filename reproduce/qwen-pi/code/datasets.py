"""Download pinned evaluation inputs. Emit only local intermediate files."""
from pathlib import Path
from collections import defaultdict
import hashlib,random,subprocess,struct
import pyarrow.parquet as pq

def table(name,source,sha):
    path=Path(name+'.parquet')
    if not path.exists():
        subprocess.run(['curl','-fsSL','--retry','2','-o',str(path),
                        'https://huggingface.co/datasets/'+source+'-00000-of-00001.parquet'],check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('dataset digest')
    return pq.read_table(path).to_pylist()

m='cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/'
dev=table('dev',m+'dev','2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f')
test=table('test',m+'test','74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7')
wiki=table('wiki-test','Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test',
           '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91')
Path('wiki.txt').write_text('\n'.join(item['text'] for item in wiki),encoding='utf-8')
def group(data):
    out=defaultdict(list)
    for i,rec in enumerate(data):out[rec['subject']].append((i,rec))
    return out
def question(rec):
    return rec['question']+''.join(f'\n{letter}. {text}' for letter,text in zip('ABCD',rec['choices']))+'\nAnswer:'
def emit(f,s):
    data=s.encode()
    f.write(struct.pack('<I',len(data))+data)

train,cases=group(dev),group(test)
assert len(test)==14042 and len(cases)==len(train)==57
rng=random.Random(19122026)
with open('mmlu.bin','wb') as f:
    for subject in sorted(cases):
        assert len(train[subject])==5
        prompt='The following are multiple choice questions (with answers) about '+subject.replace('_',' ')+'.\n\n'
        for _,ex in train[subject]:prompt+=question(ex)+' '+'ABCD'[ex['answer']]+'\n\n'
        emit(f,subject);emit(f,prompt)
        for i,ex in rng.sample(cases[subject],20):
            f.write(struct.pack('<II',i,ex['answer']));emit(f,question(ex))
print('57 subjects, 1140 test questions, 285 demonstrations, WikiText-2 test rows',len(wiki))

validation=table('wiki-validation','Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation',
                 '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c')
for name,rows in [('calibration',validation[:1500]),('selection',validation[1600:])]:
    Path(name+'.txt').write_text('\n'.join(item['text'] for item in rows),encoding='utf-8')
