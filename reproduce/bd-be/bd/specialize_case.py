"""Materialize larger AX/BC readers in a private directory. Fail on source drift."""
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[2]
AX = ROOT/'av-az/ax'
BC = ROOT/'ba-bc/bc'
# hidden, feed-forward, layers, queries, tapped layers (one-based)
SHAPES = {'a':(2048,6144,28,2048,(4,16,26)), 'b':(2560,9728,36,4096,(5,21,33))}


def adapt(src, changes):
    text = src.read_text()
    for before, after in changes:
        if text.count(before)!=1:
            raise ValueError(f'{src.name} needs review at {before}')
        text = text.replace(before,after)
    (Path('generated')/src.name).write_text(text)


def make(tag):
    n,f,l,q,layers = SHAPES[tag]
    out = Path('generated')
    out.mkdir(exist_ok=True)
    attention = [('h<8;h++', 'h<KV/H;h++'),('h<16;h++', 'h<Q/H;h++'),
                 ('(h/2)*H', '(h/(Q/KV))*H')]
    # Only the last few layers are eligible for eviction on the 4 GB Linux host.
    release = Path(__file__).with_name('release.inc').read_text()
    adapt(AX/'cpu.hpp', [
        ('Qwen3-0.6B-Base', 'Qwen3 Base'),
        ('N=1024, F=3072, H=128, L=28,', f'N={n}, F={f}, H=128, L={l}, Q={q}, KV=1024,'),
        ('count==(rotated?1292:704) && size>300000000 && size<350000000',
         'count==4+L*(rotated?46:25) && size>900000000 && size<2400000000ULL'),
        ('std::ifstream index;', 'int fd=-1;\n    std::ifstream index;'),
        ('int fd=open(', 'fd=open('),
        ('close(fd);', 'if(!data || data==MAP_FAILED)close(fd);'),
        ('~File(){munmap', '~File(){close(fd);munmap'),
        ('keys[T][N],values[T][N]', 'keys[T][KV],values[T][KV]'),
        ('q.init(f,2*N,N);k.init(f,N,N);v.init(f,N,N);o.init(f,N,2*N);',
         'q.init(f,Q,N);k.init(f,KV,N);v.init(f,KV,N);o.init(f,N,Q);'),
        ('q[2*N],y[2*N]', 'q[Q],y[Q]'),
        ('    void rotate(',release+'\n    void rotate('),
        ('        }\n        if(!readout)', '            release(b);\n        }\n        if(!readout)'),
        *attention])
    adapt(BC/'target.hpp', [
        ('../../av-az/ax/cpu.hpp','cpu.hpp'),
        ('{4,16,26}', '{'+','.join(map(str,layers))+'}'),
        ('Vec x[C],a[C],k[C],v[C];', 'Vec x[C],a[C];\n        std::array<float,KV> k[C],v[C];'),
        ('std::array<float,2*N>', 'std::array<float,Q>'),
        ('k[p].data(),N,b.keys','k[p].data(),KV,b.keys'),
        ('v[p].data(),N,b.values','v[p].data(),KV,b.values'),
        ('            if(checkpoint<3', '            net.release(b);\n            if(checkpoint<3'),
        *attention])
    for name in ('draft.hpp','decode.hpp','check.cpp','profile.cpp'):
        adapt(BC/name, [])
    # Retain BC's 256-wide reader and instantiate it at a sub-MB width too.
    tiny = 128 if tag=='a' else 64
    adapt(BC/'compact.hpp', [
        ('constexpr int Narrow=256;',''),
        ('struct Small {','template<int Narrow> struct NarrowReader {'),
        ('explicit Small(', 'explicit NarrowReader('),
        ('struct CompactView {',
         f'using Small=NarrowReader<256>;\nusing Tiny=NarrowReader<{tiny}>;\nstruct CompactView {{'),
        ('const Small* small;', 'const Small* small;\n    const Tiny* tiny=nullptr;'),
        ('if(small)small->', 'if(tiny)tiny->query(vocab,prev,token,y);\n        else if(small)small->')])
    # Adjust the BC Metal gather and the byte strides of the private oracle records.
    adapt(BC/'gpu.py', [('k<128;', f'k<{n//8};'), ('row*128+', f'row*{n//8}+'),
                        ('row*16+', f'row*{n//64}+'), ('16*20520', f'16*{20*n+40}'),
                        ('count=1024,offset=j*20520+16388',
                         f'count={n},offset=j*{20*n+40}+{16*n+4}')])
    adapt(BC/'check_compact.cpp', [
        ('    Index index(', '    auto tiny=std::make_unique<Tiny>("tiny/corrected.q4");\n    Index index('),
        ('for(const Small* reader:{static_cast<Small*>(nullptr),plain.get(),small.get()}) {',
         'for(const CompactView reader: {CompactView{wide.get(),nullptr}, '
         'CompactView{nullptr,plain.get()}, CompactView{nullptr,small.get()}, '
         'CompactView{nullptr,nullptr,tiny.get()}}) {'),
        ('if(reader)reader->query(m->vocab,state,token,y);\n            else wide->query',
         'reader.query')])
    adapt(BC/'check_compact.py', [
        ('(4132,)',f'({4*n+36},)'),
        ('with open(\'compact/\'+key+\'.q4\',\'rb\') as f:',
         f'width = {tiny} if key=="tiny" else 256\n'
         '    path = "tiny/corrected.q4" if key=="tiny" else "compact/"+key+".q4"\n'
         '    with open(path,"rb") as f:'),
        ('5,D,256)', '5,D,width)'),
        ('D,D,256,D)', 'D,D,width,D)'),
        ('weight(256,5*D),weight(D,256)', 'weight(width,5*D),weight(D,width)'),
        ('reshape(16,3)','reshape(16,4)'),
        ("('wide','plain','corrected')","('wide','plain','corrected','tiny')")])
    (out/'case.txt').write_text(tag+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=SHAPES)
    make(p.parse_args().case)
