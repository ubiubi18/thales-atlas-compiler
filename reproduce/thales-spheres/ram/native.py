"""Build the native cache variants and account for every persistent byte of each one."""
import ctypes as ct
from functools import lru_cache
import mmap
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from study import HERE, ROOT, H, V, C, assignment, checksum
import check_deploy as cpu

P, I, Z = ct.c_void_p,ct.c_int,ct.c_size_t
SCALES=np.array([10,14,16,18],dtype=np.int32)[None,:,None]
PAGE=os.sysconf('SC_PAGE_SIZE')
SYS=ct.CDLL(None,use_errno=True)
SYS.mincore.argtypes=[P,Z,P]
SYS.mincore.restype=I

def compile_lib(tmp):
    # Derive a common sampling loop at build time. Baselines and candidates use
    # the exact same code including RNG, exp, sampling and greedy tie breaks.
    src=(ROOT/'deploy.cpp').read_text()
    gen=src[src.index('extern "C" void continue_text('):src.index('#ifndef DEPLOY_LIBRARY')]
    old='Step f=select_step(m,path);'
    assert gen.count(old)==1
    gen=gen.replace('continue_text','sample_all').replace(old,
        'Step f=path<4 ? select_step(m,path) : lab::as_plan(*m).run;')
    cpp=Path(tmp)/'trial.cpp'
    cpp.write_text('#include "engine.cpp"\n'+gen)
    exe=Path(tmp)/'study.dylib'
    subprocess.run([*cpu.FLAGS,'-I',HERE,'-I',ROOT,'-dynamiclib',cpp,'-o',exe],check=True)
    lib=ct.CDLL(str(exe))
    for fn,t,params in [('plan_size',Z,[I]),('core_bytes',Z,[]),('install',ct.c_bool,[P,Z,P,Z,I]),
                        ('evaluate_plan',None,[P,I,P,I,P]),('scores_local',None,[P,P,I,P]),
                        ('build_local',ct.c_bool,[P,Z,I,P,P,I,P,Z,I,I,I]),
                        ('sample_all',None,[P,I,P,I,I,P,ct.c_uint32])]:
        f=getattr(lib,fn)
        f.argtypes=params
        f.restype=t
    return lib

def table_data(label,train,dense):
    # The integer contribution of a combined token is the sum of exactly
    # two learned rows. Derive both from the archived embeddings.
    order,a,d,hot=assignment(label,train)
    e=np.frombuffer(dense,'i1',V*48,73).reshape(V,48).astype('i4')
    w=np.frombuffer(dense,'i1',H*C*48,3193).reshape(H,C,48)[:,-4:].astype('i4')
    assert np.all(w%SCALES==0)
    bank=e[order[:a.max()+1]]
    if hot<V:
        diff=e[order[hot:][::len(bank)-hot]]-bank[hot]
        assert len(diff)==d.max()+1 and not diff[0].any()
        assert np.array_equal(e,bank[a]+diff[d])
        d=np.where(d>0,d+len(bank)-1,0)
        bank=np.r_[bank,diff[1:]]
    index=np.stack([a,d],axis=1).astype('u1')
    table=(w@bank.T).transpose(2,1,0).copy()
    rebuilt=table[a]+np.where(d[:,None,None]>0,table[d],0)
    # Independent check on all 65 tokens in every position and output channel.
    assert np.array_equal(rebuilt,(e@w.reshape(-1,48).T).reshape(V,H,4).transpose(0,2,1))
    proj=bank.reshape(-1,16,3)@(2*np.ones((3,3),dtype='i4')-3*np.eye(3,dtype='i4'))
    assert np.abs(proj).max()<=127
    return order,e,w,table,index,proj.transpose(0,2,1).astype('i1').tobytes()

def pack_rows(table,bits):
    stride=8 if bits==8 else 2
    assert np.all(table%SCALES==0)
    raw=(table//SCALES).reshape(-1,H)
    # All output weights have the same low bits within a coordinate.
    assert np.all((raw-raw[:,:1])%stride==0)
    r=raw[:,:1]%stride
    data=(raw-r)//stride
    sorted_data=np.sort(data,axis=1)
    limit=1<<(bits-1)
    center=(sorted_data[:,0]+sorted_data[:,-1]+1)//2
    wide=np.where(sorted_data[:,-1]-sorted_data[:,0]>=limit*2)[0]
    for i in wide:
        s=sorted_data[i]
        counts=np.searchsorted(s,s+2*limit)-np.arange(H)
        center[i]=s[counts.argmax()]+limit
    origin=center*stride+r[:,0]
    x=data-center[:,None]
    carry=(x+limit)//(limit*2)
    assert np.max(np.abs(carry))<=1 and np.max(np.abs(origin))<32768
    q=x-carry*(limit*2)
    loc,j=np.nonzero(carry)
    corr=(j+128*(carry[loc,j]<0)).astype('u1')
    assert len(corr)<65536
    meta=np.zeros((len(data)+1,2),'<i2')
    meta[:-1,0]=origin
    meta[1:,1]=np.cumsum(np.count_nonzero(carry,axis=1)).astype('u2').view('i2')
    n=bits-8
    high=(q>>n).astype('i1').view('u1')
    if n:
        per=8//n
        low=(q&((1<<n)-1)).reshape(len(q),-1,per,16)
        shifts=np.arange(per)[None,None,:,None]*n
        packed=(low<<shifts).sum(2).reshape(len(q),-1).astype('u1')
        encoded=np.c_[high,packed]
    else:
        encoded=high
    payload=encoded.tobytes()+meta.tobytes()+corr.tobytes()
    # Read the bytes back to check even rows unused in a particular test split.
    decoded=np.frombuffer(payload,'u1',encoded.size).reshape(encoded.shape)
    m=np.frombuffer(payload,'<i2',meta.size,encoded.size).reshape(meta.shape)
    u=decoded[:,:H].view('i1').astype('i4')<<n
    if n:
        v=decoded[:,H:].reshape(len(q),-1,1,16)
        u|=((v>>shifts)&((1<<n)-1)).reshape(u.shape).astype('i4')
    runs=np.diff(m[:,1].view('u2')).astype(int)
    ends=np.repeat(np.arange(len(u)),runs)
    codes=np.frombuffer(payload,'u1',offset=encoded.size+meta.nbytes)
    u[ends,codes&127]+=np.where(codes&128,-2*limit,2*limit)
    assert np.array_equal(u*stride+m[:-1,0:1],raw)
    return payload,len(corr)

def pack_hybrid(k,packed,table,order,e,w,packet):
    assert len(table)==V and np.max(np.abs(table[:k]))<32768
    hot=table[:k].astype('<i2').tobytes()
    if packed:
        code=np.frombuffer(packet,'u1',8192,17529).reshape(H,4,16)
        cold=code.transpose(1,0,2).tobytes()
    else:
        # Match the production SDOT kernel's four-coefficient blocks.
        cold=w.transpose(1,0,2).reshape(4,H//32,32,12,4).transpose(0,1,3,2,4).astype('i1').tobytes()
    return hot+cold+e[order[k:]].astype('i1').tobytes()

class Plan:
    def __init__(self,lib,name,dense,archive,packet,parts):
        self.lib,self.name=lib,name
        self.carries=0
        self.nrows=0
        if name in cpu.NAMES:
            self.path=cpu.NAMES.index(name)
            self.n=lib.plan_size(self.path)
            self.allocate()
            data=dense if self.path in (0,3) else archive
            assert lib.install(self.mem,self.n,data,len(data),self.path)
            self.nrows=V if self.path>=2 else 0
            return
        self.path=4
        order,e,w,table,index,projection=parts
        slim=name.startswith('slim_')
        name=name.removeprefix('slim_')
        n=len(table)
        hot=wide=0
        if name.startswith(('hot','packed')):
            packed=name.startswith('packed')
            n=int(name[6 if packed else 3:])
            kind=2 if packed else 1
            payload=pack_hybrid(n,packed,table,order,e,w,packet)
        elif name.startswith('c'):
            bits=int(name[1:])
            kind={12:3,10:4,8:5}[bits]
            payload,self.carries=pack_rows(table,bits)
        elif name.startswith(('mix','hint')):
            style,count=name.split('_')
            bits=int(style.lstrip('mixhnt'))
            hot=int(count)
            assert 0<hot<n and np.all((index[:,1]==0)|(index[:,1]>=hot))
            kind={10:9,8:11}[bits]+int(name.startswith('hint'))
            wide=int(np.max(np.abs(table[:hot]))>=32768)
            assert np.all(table[:hot]%(1+wide)==0) and np.max(np.abs(table[:hot]//(1+wide)))<32768
            tail,self.carries=pack_rows(table[hot:],bits)
            payload=(table[:hot]//(1+wide)).astype('<i2').tobytes()+tail
        else:
            assert name in ('shared','ahead')
            divisor=1 if np.max(np.abs(table))<32768 else 2
            assert np.max(np.abs(table//divisor))<32768 and np.all(table%divisor==0)
            kind=(7+int(name=='ahead')) if divisor==2 else (6 if name=='ahead' else 0)
            payload=(table//divisor).astype('<i2').tobytes()
        self.nrows=n
        size=len(payload)
        self.n=lib.core_bytes()+size+(n if slim else V)*48
        if slim:
            assert n==len(table) and len(projection)==n*48
            payload=projection+payload
        self.allocate()
        assert lib.build_local(self.mem,self.n,kind,dense,index.ctypes.data,n,payload,size,hot,wide,slim)

    def allocate(self):
        self.buf=mmap.mmap(-1,self.n,flags=mmap.MAP_PRIVATE|mmap.MAP_ANON)
        self.mem=ct.addressof(ct.c_char.from_buffer(self.buf))
        assert not self.mem%PAGE
    def resident(self):
        pages=(ct.c_ubyte*((self.n+PAGE-1)//PAGE))()
        if SYS.mincore(self.mem,self.n,ct.addressof(pages)):
            raise OSError(ct.get_errno(),'mincore')
        return PAGE*sum(p&1 for p in pages)
    def scores(self,tokens):
        out=np.empty((len(tokens)-C,V),'i4')
        assert tokens.dtype=='u1' and tokens.flags.c_contiguous and tokens.max()<V
        if self.path<4:
            self.lib.evaluate_plan(self.mem,self.path,tokens.ctypes.data,len(out),out.ctypes.data)
        else:
            self.lib.scores_local(self.mem,tokens.ctypes.data,len(out),out.ctypes.data)
        return out
    def generate(self,prompts,out,seed):
        self.lib.sample_all(self.mem,self.path,prompts.ctypes.data,len(prompts),out.shape[1],out.ctypes.data,seed)
