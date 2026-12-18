"""Use the original stories15M and the verified input and output ranges from experiment D."""
from pathlib import Path
import subprocess, sys, json, hashlib
root=Path(__file__).resolve().parent.parent
manifest=json.loads((root/'results/embeddings.json').read_text())
def tables(data,cache):
    yield ['stories15M',str(data/'stories15M.bin'),'28','32000','288','F32']
    for r in manifest:
        name='stories110M' if r['model']=='tinyllamas' else r['model']
        path=cache/r['filename']
        with open(path,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=r['sha256']:raise ValueError(str(path))
        yield [name+('-output' if r['role']=='output' else ''),str(path),'0',str(r['rows']),str(r['width']),r['dtype']]
if __name__=='__main__':
    method=sys.argv[1]
    cols={'refine':'model,dense_q8_bytes,factored_zlib6,amplitude_ans,residual_ans,chosen_bytes,savings_pct,median_load_ms,method','blocks':'model,width,high_bits,positions,distinct,repeats,reuse_pct,q8_bytes,indexed_bytes,net_saved_pct',
          'hierarchy':'model,rows,width,dense_bytes,unique_q8_rows,unique_codes,exact_row_bytes,shared_code_bytes,first_pass_bytes,optimized_bytes,storage_savings_pct,decode_ms,best_layout'}
    with open('results/'+method+'.csv','w') as f:
        print(cols[method],file=f,flush=True)
        for args in tables(Path(sys.argv[2]),Path(sys.argv[3])):
            print(args[0],flush=True)
            subprocess.run(['./'+method,*args],stdout=f,check=True)
