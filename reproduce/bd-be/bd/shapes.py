"""Checked Qwen3 Base dimensions and a deterministic, layer-major Q4 layout."""
import json
from pathlib import Path
import struct
import numpy as np
import mlx.core as mx
from mlx_lm.models.qwen3 import ModelArgs, TransformerBlock
from common import EMBED, V, G, digest
from fetch import CASES
from inputs import verify
import layout

ROOT = Path('original')
TAG = Path('case.txt').read_text().strip()
SPEC = CASES[TAG]
verify(ROOT/'config.json', SPEC['files']['config.json'][1])
CFG = json.loads((ROOT/'config.json').read_text())
ARGS = ModelArgs.from_dict(CFG)
L, D, F = ARGS.num_hidden_layers, ARGS.hidden_size, ARGS.intermediate_size
H = ARGS.head_dim
Q, KV = H*ARGS.num_attention_heads, H*ARGS.num_key_value_heads
if (ARGS.vocab_size, H, KV, ARGS.tie_word_embeddings, ARGS.rope_theta, ARGS.rms_norm_eps) != (
        V, 128, 1024, True, 1.e6, 1.e-6):
    raise ValueError('unsupported model')
PROJ = {'self_attn.q_proj':(Q,D), 'self_attn.k_proj':(KV,D),
        'self_attn.v_proj':(KV,D), 'self_attn.o_proj':(D,Q),
        'mlp.gate_proj':(F,D), 'mlp.up_proj':(F,D), 'mlp.down_proj':(D,F)}
NORMS = {'input_layernorm':D, 'post_attention_layernorm':D,
         'self_attn.q_norm':H, 'self_attn.k_norm':H}
FINAL = 'model.norm.weight'
# AX's bounds, dtype and non-overlap checks also cover the larger shapes.
layout.D, layout.F, layout.L, layout.PROJ = D, F, L, PROJ
mx.set_cache_limit(512 << 20)


def prefix(i):
    return f'model.layers.{i}.'


def header(path):
    with path.open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        if not 0 < n < 1_000_000:
            raise ValueError('invalid header length')
        items = json.loads(f.read(n))
    items.pop('__metadata__', None)
    return items, 8+n


class Source:
    """Load BF16 weights one layer at a time, including layers split across shards."""
    def __init__(self):
        self.items = {}
        total = 0
        for name, (size, _) in SPEC['files'].items():
            if not name.endswith('.safetensors'):
                continue
            path = ROOT/name
            items, base = header(path)
            if path.stat().st_size != size:
                raise ValueError('unexpected shard size')
            pos = base
            for key, t in sorted(items.items(), key=lambda p:p[1]['data_offsets'][0]):
                a, b = t['data_offsets']
                count = int(np.prod(t['shape']))
                if (pos != a+base or b-a != 2*count or t['dtype'] != 'BF16'
                        or key in self.items):
                    raise ValueError(key)
                self.items[key] = (path, pos, t['shape'], count)
                pos = b+base
                total += count
            if pos != size:
                raise ValueError('trailing bytes')
        if len(self.items) != 2+L*(len(PROJ)+len(NORMS)) or total != SPEC['parameters']:
            raise ValueError('wrong model')

    def read(self, key, dtype=mx.float16):
        path, pos, shape, count = self.items[key]
        a = np.fromfile(path, dtype='<u2', offset=pos, count=count).reshape(shape)
        return mx.array(a).view(mx.bfloat16).astype(dtype)

    def layer(self, i, dtype=mx.float16):
        block = TransformerBlock(ARGS)
        block.load_weights([(k+'.weight', self.read(prefix(i)+k+'.weight', dtype))
                            for k in (*NORMS, *PROJ)], strict=True)
        block.eval()
        mx.eval(block.parameters())
        return block


def schema(rotate):
    def linear(key, rows, cols, pair):
        yield key+'.weight', 'U32', (rows, cols//8)
        for k in ('scales', 'biases'):
            yield key+'.'+k, 'F16', (rows, cols//G)
        if pair:
            yield key+'.theta', 'F32', (1, cols//2)
            yield key+'.pairs', 'I16', (1, cols)
            yield key+'.channel_scales', 'F16', (1, cols)
    yield from linear(EMBED, V, D, False)
    for i in range(L):
        for k, n in NORMS.items():
            yield prefix(i)+k+'.weight', 'F16', (n,)
        for k, (rows, cols) in PROJ.items():
            yield from linear(prefix(i)+k, rows, cols, rotate)
    yield FINAL, 'F16', (D,)


class Writer:
    """Write Q4 tensors in inference order with bounded memory and a stable header."""
    def __init__(self, name):
        self.name = name
        self.path = Path('cache')/(name+'.safetensors')
        self.path.parent.mkdir(exist_ok=True)
        meta = {}
        pos = 0
        for key, dt, shape in schema(not name.startswith('plain')):
            end = pos+int(np.prod(shape))*(int(dt[1:])//8)
            meta[key] = dict(dtype=dt, shape=shape, data_offsets=[pos,end])
            pos = end
        raw = json.dumps(meta, separators=(',',':')).encode()
        raw += b' '*(-len(raw)%8)
        self.pending = iter(meta.items())
        self.temp = self.path.with_suffix('.partial')
        self.file = self.temp.open('wb', buffering=4 << 20)
        self.file.write(struct.pack('<Q', len(raw))+raw)
        self.total = pos

    def put(self, key, value):
        name, item = next(self.pending)
        a = np.ascontiguousarray(value)
        dt = {'U32':'<u4', 'I16':'<i2', 'F16':'<f2', 'F32':'<f4'}[item['dtype']]
        if key != name or a.shape != item['shape'] or a.dtype != dt:
            raise ValueError((key, a.shape, a.dtype, name, item))
        self.file.write(memoryview(a).cast('B'))

    def finish(self, index=False):
        if next(self.pending, None) is not None:
            raise ValueError('incomplete conversion')
        self.file.close()
        self.temp.replace(self.path)
        sha = digest(self.path)
        if index:
            layout.index(self.name, sha)
        return dict(method=self.name, file_bytes=self.path.stat().st_size,
                    tensor_bytes=self.total, sha256=sha)


class Packed:
    def __init__(self, name):
        self.path = Path('cache')/(name+'.safetensors')
        self.items, self.base = header(self.path)

    def read(self, key):
        t = self.items[key]
        dt = np.dtype({'U32':'<u4', 'I16':'<i2', 'F16':'<f2', 'F32':'<f4'}[t['dtype']])
        a, b = t['data_offsets']
        return np.fromfile(self.path, dtype=dt, offset=a+self.base,
                           count=(b-a)//dt.itemsize).reshape(t['shape'])

    def linear(self, name):
        keys = ('weight', 'scales', 'biases')
        if name+'.theta' in self.items:
            keys += ('theta', 'pairs', 'channel_scales')
        return {name+'.'+k:self.read(name+'.'+k) for k in keys}
