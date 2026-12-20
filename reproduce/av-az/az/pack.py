"""Build the same 18 public MXFP4 samples in four formats plus a PTWM bridge."""
from pathlib import Path
import csv, hashlib, importlib.metadata, json, os, struct, subprocess, sys, tempfile
import numpy as np
import torch
from safetensors.torch import save_file
from ptwm.sharding import compress_ptwm_blob
from ptwm.integrations import compress_safetensors_file
from ptwm.classify import ExplicitFlagsClassifier
import zstandard as zstd

REPRO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPRO),str(REPRO.parent)]
import blocks
from fp4 import read_expert

def main():
    if importlib.metadata.version('ptwm')!='1.1.0':raise ValueError('PTWM version')
    torch.set_num_threads(2)
    root=Path('packets')
    root.mkdir(exist_ok=True)
    samples=Path('samples')
    classifier=ExplicitFlagsClassifier.from_flag_strings(['*.weight=packed_values','*.scale=scale_block'])
    published={r['name']:r for r in json.loads((REPRO/'blocks.json').read_text())['full']['samples']}
    records=[]
    with tempfile.TemporaryDirectory() as d:
        work=Path(d)
        exe=work/'blocks'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17',REPRO/'blocks.cpp','-o',exe],check=True)
        for i,(name,raw,_) in enumerate(blocks.full_matrices(samples)):
            _,w,s=read_expert(samples,name)
            rows,stride=w.shape
            if (w.tobytes()+s.tobytes()!=raw or len(raw)!=6266880 or
                s.shape!=(rows,stride//16)):raise ValueError('shape or contents')
            tab=subprocess.check_output([exe,'pack','2'],input=raw)
            if hashlib.sha256(tab).hexdigest()!=published[name]['packet_sha256']:
                raise ValueError('TAB1 packet changed')
            z=zstd.ZstdCompressor(level=3).compress(raw)
            path=work/f'{i}.safetensors'
            dst=work/str(i)
            save_file({name:torch.from_numpy(w),name[:-6]+'scale':torch.from_numpy(s)},path)
            compress_safetensors_file(path,dst,classifier=classifier,method_hint=3,
                                      use_user_cache=False,fast=False)
            frame=(dst/'model.ptwm').read_bytes()
            if sum(p.stat().st_size for p in dst.rglob('*') if p.is_file())!=len(frame):
                raise ValueError('unexpected extra files')
            stream=struct.pack('<4sHHII',b'TA01',1,32,rows,stride)+tab
            record=name+'.tab1',stream,torch.uint8,(len(stream),)
            wrap=compress_ptwm_blob([record],method_hint=5,emit_payload_hash=True,emit_plane_crc=True)
            out=dict(index=i,name=name,rows=rows,stride=stride)
            for ext,data in [('raw',raw),('zst',z),('ptwm',frame),('tab',tab),('wrap',wrap)]:
                (root/f'{i:02}.{ext}').write_bytes(data)
                out[ext]=len(data)
                out[ext+'_sha256']=hashlib.sha256(data).hexdigest()
            records.append(out)
            print(name,len(frame),len(tab),len(wrap),flush=True)
    if len(records)!=18:raise ValueError('sample count')
    with open('packets.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)

if __name__=='__main__':main()
