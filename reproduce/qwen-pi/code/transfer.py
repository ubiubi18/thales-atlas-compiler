"""Run one larger model at a time. Weights, logs and captures stay private."""
import csv
import hashlib
from pathlib import Path
import re
import subprocess as sp
import sys
from fetch import fetch

sources = {
    '1.7B': ('90862c4b9d2787eaed51d12237eafdfe7c5f6077',
             '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a', 27),
    '4B': ('bc640142c66e1fdd12af0bd68f40445458f3869b',
           '8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300', 35),
}
exclude='q2_k,q3_k,q4_0,q4_1,q5_0,q5_1,q5_k,iq1_s,iq1_m,iq2_xxs,iq2_xs,iq2_s,iq3_xxs,iq3_s,iq4_xs,iq4_nl'

def run(log,*args):
    print(log,flush=True)
    with open(log,'w') as f:
        sp.run(args,stdout=f,stderr=sp.STDOUT,check=True)
    return Path(log).read_text(errors='replace')

def evaluate(size):
    commit,sha,last=sources[size]
    tag='w'+size
    source=tag+'.gguf'
    fetch(source,f'https://huggingface.co/Qwen/Qwen3-{size}-GGUF/resolve/{commit}/Qwen3-{size}-Q8_0.gguf',sha)
    im=tag+'.importance.gguf'
    run(tag+'.importance.log','lib/llama-imatrix','-m',source,'-f','calibration.txt','-o',im,
        '-ngl','99','-t','4','-c','512','--chunks','32','--no-ppl','--output-frequency','32')
    mix=tag+'.mix.gguf'
    auto=tag+'.auto.gguf'
    quant=['lib/llama-quantize','--allow-requantize','--imatrix',im]
    run(tag+'.mix.log',*quant,source,mix,'Q4_K_M','6')
    # Match the measured control size, with a ceiling of about five bits per weight.
    budget=min(Path(mix).stat().st_size,6_000_000+(Path(source).stat().st_size-6_000_000)*5//8.5)
    run(tag+'.auto.log',*quant,'--target-size',str(int(budget))+'b','--target-scoring','estimated',
        '--target-exclude',exclude,'--tensor-type','token_embd=q4_k',
        '--tensor-type',rf'blk\.{last}\.ffn_gate\.weight=q4_k',
        '--tensor-type',rf'blk\.{last}\.ffn_down\.weight=q6_k',source,auto,'Q4_K','6')
    run(tag+'.capture.log','./extract',auto,tag+'.local')
    with open('results/W-'+size+'.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['model','conversion','bytes','target_bytes','test_windows','ppl','sha256'])
        for name,path in [('source',source),('Q4_K_M',mix),('adaptive',auto)]:
            log=run(tag+'.'+name+'.ppl.log','lib/llama-perplexity','-m',path,'-f','wiki.txt','-c','512',
                    '-b','512','-ub','512','-ngl','99','-t','4','--no-warmup','--chunks','64')
            assert '64 chunks, n_ctx=512' in log
            ppl=float(re.search(r'Final estimate: PPL = ([\d.]+)',log)[1])
            with open(path,'rb') as model:
                writer.writerow([size,name,Path(path).stat().st_size,int(budget) if path==auto else '',
                                 64,ppl,hashlib.file_digest(model,'sha256').hexdigest()])
            f.flush()

if __name__=='__main__':
    evaluate(sys.argv[1])
