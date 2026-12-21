"""Lossless reload of the integer weights from each selected execution plan.

Only local, pinned, trusted fixtures are used. The file is ABI-specific. The
first 80 bytes store dimensions and digests, never saved process pointers.
"""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import mmap
from pathlib import Path
import struct
import tempfile
import time
from statistics import median

import numpy as np
from study import OUT, HERE, SEEDS, H, C, V, CORPUS, verified, checksum, split_for
from paired import FITS, engine_source
from grid_study import samples
import native
from native import Plan,table_data
from evaluate import writes

HEADER=struct.Struct('<4s4BII32s32s')
assert HEADER.size==80
POWER=np.array([10,14,16,18],dtype=np.int32)
BASIS=2*np.ones((3,3),dtype=np.int32)-3*np.eye(3,dtype=np.int32)

def compile_for_reload(work,pairs,expected):
    d=Path(work)/str(pairs)
    d.mkdir()
    content=engine_source(pairs)
    assert checksum(content.encode())==expected
    # Patch pointers from the known local ABI only. The serialized fixture
    # contains neither raw addresses nor a caller-selected function pointer.
    code=r"""
static_assert(offsetof(lab::Plan,old)==80);
extern "C" bool bind_plan(void* mem,size_t cap,int bits) {
    if(!mem || cap<sizeof(lab::Plan) || (bits!=10 && bits!=8)) return false;
    auto& p=*new(mem) lab::Plan;
    if(p.nrows<1 || p.nrows>V || p.hot || p.wide || p.slim>1) return false;
    const size_t n=p.nrows*Recent;
    const size_t count=(p.slim ? p.nrows : V);
    const size_t length=sizeof(p)+count*D+n*bits*H/8+(n+1)*sizeof(lab::Metadata);
    if(cap<length) return false;
    auto* emb=reinterpret_cast<Byte*>(&p+1);
    auto* tab=emb+count*D;
    auto* meta=reinterpret_cast<const lab::Metadata*>(tab+n*bits*H/8);
    if(meta[0].begin || cap!=length+meta[n].begin) return false;
    for(size_t j=0;j<n;++j) if(meta[j].begin>meta[j+1].begin) return false;
    for(auto ix:p.index) if(ix.primary>=p.nrows || ix.add>=p.nrows) return false;
    p.model={emb,p.old,p.bias,p.head,p.offset,reinterpret_cast<int16_t*>(tab),nullptr,nullptr,nullptr};
    p.run=bits==10 ? lab::fused<10> : lab::fused<8>;
    return true;
}
"""
    (d/'engine.cpp').write_text(content+code)
    old=native.HERE
    try:
        native.HERE=d
        lib=native.compile_lib(d)
    finally:
        native.HERE=old
    lib.bind_plan.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_int]
    lib.bind_plan.restype=ct.c_bool
    return lib

def parse_header(data):
    magic,p,bits,rank,slim,n,extra,payload_digest,source_digest=HEADER.unpack_from(data)
    assert magic==b'RAM1' and p in (0,4,6) and bits in (8,10) and slim in (0,1)
    assert len(data)==n+extra and rank<=48 and n>HEADER.size
    assert sha256(data[:16]+data[HEADER.size:]).digest()==payload_digest
    return p,bits,rank,slim,n,source_digest

def coordinates(data,p):
    # Read the runtime projections instead of borrowing the source embedding.
    k=(12-p)*16
    at=80+k*H+H*V+(H+V)*4
    alphabet=bytes(data[at:at+V])
    at+=V
    index=np.frombuffer(data,'u1',V*2,at).reshape(V,2)
    at+=2*V
    nrows,hot,wide,slim=struct.unpack_from('4B',data,at)
    assert hot==wide==0 and index.max()<nrows
    at=(at+4+15)//16*16
    count=nrows if slim else V
    proj=np.frombuffer(data,'i1',count*48,at).astype('i4')
    if slim:
        q=proj.reshape(nrows,3,16)
        p0=q[index[:,0]]+np.where(index[:,1,None,None]!=0,q[index[:,1]],0)
    else:
        p0=proj.reshape(3,V,16).transpose(1,0,2)
    x=p0.transpose(0,2,1)@BASIS
    assert not np.any(x%9) and np.abs(x).max()<=16*9
    return (x//9).reshape(V,48),alphabet,index,nrows,at+count*48

def actual_rows(data,n,at,nrows,bits,index):
    # Independent decoder of the signed high byte and optional 2-bit planes.
    count=nrows*4
    width=H*bits//8
    encoded=np.frombuffer(data,'u1',count*width,at).reshape(count,width)
    at+=encoded.size
    records=[struct.unpack_from('<hH',data,at+4*i) for i in range(count+1)]
    at+=4*(count+1)
    assert at+records[-1][1]==n
    x=encoded[:,:H].view('i1').astype('i4')
    if bits==10:
        j=np.arange(H)
        low=encoded[:,H+(j//64)*16+j%16]>>(2*(j//16%4))
        x=x*4+(low&3)
    for i,(base,pos) in enumerate(records[:-1]):
        for a in data[at+pos:at+records[i+1][1]]:
            x[i,a&127]+=(-1 if a&128 else 1)*(1<<bits)
        x[i]=x[i]*(8 if bits==8 else 2)+base
    b=x.reshape(nrows,4,H)
    return b[index[:,0]]+np.where(index[:,1,None,None]!=0,b[index[:,1]],0)

def independent(e):
    # Keep 3-bit X/Y coefficients in the solved portion when possible.
    order=sorted(range(48),key=lambda j:j%3==2)
    cols=[]
    for j in order:
        if np.linalg.matrix_rank(e[:,cols+[j]].astype(float))>len(cols):
            cols.append(j)
    return sorted(cols)

def supplement(e,full):
    keep=independent(e)
    skip=sorted(set(range(48))-set(keep))
    if not skip:
        return 48,b''
    w=np.frombuffer(full,'i1',H*C*48,3193).astype('i4').reshape(H,C,48)[:,12:]
    side=bytearray(sum(1<<j for j in skip).to_bytes(6,'little'))
    for j in skip:
        n=2 if j%3==2 else 3
        v=w[:,:,j]//POWER
        code=(v+6)//4 if n==2 else (v+7)//2
        assert np.all((code>=0)&(code<(1<<n)))
        side+=np.packbits((code[...,None]>>np.arange(n))&1,bitorder='little').tobytes()
    return len(keep),bytes(side)

def untile(data,at,rows,cols):
    x=np.frombuffer(data,'i1',rows*cols,at)
    return x.reshape(rows//32,cols//4,32,4).transpose(0,2,1,3).reshape(rows,cols)

def recover(data):
    """Uses the saved ready bytes only. No path, seed, training set or source weights."""
    p,bits,rank,slim,n,expected=parse_header(data)
    e,alphabet,index,nrows,at=coordinates(data,p)
    rows=actual_rows(data,n,at,nrows,bits,index)
    mask=int.from_bytes(data[n:n+6],'little') if n<len(data) else 0
    known=[j for j in range(48) if mask>>j&1]
    solve=[j for j in range(48) if not mask>>j&1]
    assert len(solve)==rank
    offset=n+(6 if known else 0)
    unscaled=np.zeros((48,4,H),dtype='i4')
    for j in known:
        width=2 if j%3==2 else 3
        length=width*H*4//8
        raw=np.frombuffer(data,'u1',length,offset)
        offset+=length
        code=np.unpackbits(raw,bitorder='little').reshape(H,4,width)@(1<<np.arange(width))
        unscaled[j]=(4*code-6 if width==2 else 2*code-7).T
    assert offset==len(data)
    partial=e@unscaled.reshape(48,-1)
    x,_,observed,_=np.linalg.lstsq(e[:,solve],rows.reshape(V,-1)-partial,rcond=None)
    assert observed==rank
    unscaled[solve]=np.rint(x).astype('i4').reshape(rank,4,H)
    # Floating point only proposes a candidate. Require exact integer equality.
    assert np.array_equal(e@unscaled.reshape(48,-1),rows.reshape(V,-1))
    w=unscaled.transpose(2,1,0)*POWER[None,:,None]
    k=(12-p)*16
    coeff=untile(data,80,H,k).reshape(H,12-p,16).astype('i4')
    loc=[j//2 if j<2*p else j-p for j in range(12)]
    old=(coeff[:,loc,:,None]*BASIS[np.arange(12)%3][None,:,None,:]).reshape(H,-1)
    full=np.c_[old,w.reshape(H,-1)]
    assert full.min()>=-128 and full.max()<=127
    head=80+H*k
    out=untile(data,head,64,H).tobytes()+bytes(data[head+64*H:head+V*H])
    bias=np.frombuffer(data,'<i4',H+V,head+V*H)
    dense=b'TLM1'+bytes([0,V,C,48])+alphabet+e.astype('i1').tobytes()+full.astype('i1').tobytes()
    dense+=bias[:H].astype('<i2').tobytes()+out+bias[H:].astype('<i2').tobytes()
    assert len(dense)==110203 and sha256(dense).digest()==expected
    return dense

def mapped(lib,path,p,bits,n):
    # This one-process benchmark uses pinned, locally constructed files only.
    with path.open('rb') as f:
        buf=mmap.mmap(f.fileno(),n,access=mmap.ACCESS_COPY)
    plan=Plan.__new__(Plan)
    plan.buf,plan.n,plan.path,plan.lib=buf,n,4,lib
    plan.mem=ct.addressof(ct.c_char.from_buffer(buf))
    assert HEADER.unpack_from(buf)[:3]==(b'RAM1',p,bits)
    assert lib.bind_plan(plan.mem,n,bits)
    return plan

def make(lib,label,seed,train,test,directory):
    p=0 if label=='base' else int(label[1])
    bits=8 if label.endswith('q') else 10
    flavor=label.split('_')[-1]
    slim=flavor!='base'
    name=('slim_' if slim else '')+'c'+str(bits)
    entry,archive,packet,dense=verified(label,seed)
    parts=table_data(flavor,train,dense)
    plan=Plan(lib,name,dense,archive,packet,parts)
    n=plan.n
    body=plan.buf[HEADER.size:]
    e=np.frombuffer(dense,'i1',V*48,73).reshape(V,48).astype('i4')
    rank,patch=supplement(e,dense)
    start=struct.pack('<4s4BII',b'RAM1',p,bits,rank,slim,n,len(patch))
    raw=start+sha256(start+body+patch).digest()+sha256(dense).digest()+body+patch
    path=directory/f'{label}-{seed}.ram'
    path.write_bytes(raw)
    del plan,raw,parts,packet,archive,body,e
    stored=path.read_bytes()
    restored=recover(stored)
    assert dense==restored
    del stored,restored,dense
    # The timing below covers warm mapping and pointer rebinding only.
    # The independent reconstruction above separately validated the full file.
    samples_ns=[]
    for _ in range(9):
        ts=time.perf_counter_ns()
        loaded=mapped(lib,path,p,bits,n)
        samples_ns.append(time.perf_counter_ns()-ts)
        loaded.buf.close()
    loaded=mapped(lib,path,p,bits,n)
    scores=loaded.scores(test)
    assert checksum(scores)==entry['logits_sha256']
    resident=loaded.resident()
    loaded.buf.close()
    return dict(model=label,seed=seed,variant=name,rank=rank,ram=n,active_pages=resident//native.PAGE,
                recovery_extra=len(patch),file=n+len(patch),archive=entry['archive_bytes'],
                model_sha256=entry['dense_sha256'],scores_sha256=entry['logits_sha256'],
                scores=scores.size,map_us=median(samples_ns)/1e3)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--example',action='store_true',
                        help='Build and check only r4_d48 seed 801 using the recorded engine digest.')
    args=parser.parse_args()
    directory=OUT/'ready'
    directory.mkdir(exist_ok=True,parents=True)
    records=[]
    if args.example:
        meta=json.loads((HERE/'recorded/validation.json').read_text())['provenance']['combined']
        seeds,labels,pairs=(801,),('r4_d48',),(4,)
    else:
        meta=json.loads((OUT/'paired-verify/meta-paired.json').read_text())
        seeds,labels,pairs=SEEDS,FITS,(0,4,6)
    with tempfile.TemporaryDirectory() as work:
        libs={p:compile_for_reload(work,p,meta['generated'][str(p)]) for p in pairs}
        for seed in seeds:
            _,train,test=samples(CORPUS,split_for(seed))
            for label in labels:
                p=0 if label=='base' else int(label[1])
                rec=make(libs[p],label,seed,train,test,directory)
                records.append(rec)
                print(label,seed,rec['ram'],rec['recovery_extra'],rec['rank'],flush=True)
    if args.example:
        print(json.dumps(records[0],indent=2))
    else:
        writes(OUT/'ready.csv',records)

if __name__=='__main__':
    main()
