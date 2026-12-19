"""Run the seed-101 Thales byte model over the board protocol and verify the full trace."""
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from am_spec import FRACTION, gain_fraction
from board_data import MAPS, PATHS
from board_host import BoardClient
from board_test import arguments, connect, print_rows
from feedback_math import PROMPTS, quantize, run_sequence

PRIVATE = Path('private/feedback')


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


async def run(args,name):
    with np.load(PRIVATE/'thales17.npz',allow_pickle=False) as archive:
        host = dict(archive)
    resident = json.loads((PRIVATE/'thales17.json').read_bytes())
    gains = [i for w in resident['gains'] for i in (w & 65535, w >> 16)]
    scale_bits = FRACTION['thales17'] + gain_fraction('thales17')
    trace = {'inputs':np.empty((2,32),dtype='u1'), 'logits':np.empty((2,32,256),dtype='<f4')}
    for index,(n,rows) in enumerate(MAPS):
        trace[f'x{index}'] = np.empty((64,n),dtype='i1')
        trace[f'y{index}'] = np.empty((64,rows),dtype='<i8')

    with connect(args,name) as link:
        client = BoardClient(link,name)
        client.identify()
        client.load(resident['weights'],gains)
        if client.identify()!=(1,0):
            raise RuntimeError('image did not arm after upload')

        async def matrix(x,step,index):
            q,scale = quantize(x)
            before = client.compute
            values = client.matrix(index,q.tobytes())
            trace[f'x{index}'][step] = q
            trace[f'y{index}'][step] = values
            result = np.ldexp(np.asarray(values,dtype=np.float32),-scale_bits)*scale
            return result,client.compute-before

        setup = client.wire if not args.port else client.roundtrip_ns
        client.clear_stats()
        start = perf_counter_ns()
        for seq in range(len(PROMPTS)):
            await run_sequence(host,seq,trace,matrix)
        elapsed = perf_counter_ns()-start

    # Read the independent Amaranth capture only after both sequences have ended.
    with np.load(PRIVATE/'traces/thales17.npz',allow_pickle=False) as ref:
        assert set(trace)==set(ref.files)
        for key,a in trace.items():
            b = ref[key]
            if a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
                raise RuntimeError(f'{name} changed {key}')
    assert np.array_equal(trace['inputs'][:,16:],trace['logits'][:,15:31,:].argmax(-1))
    return dict(transport=link.kind,path=name,positions=64,feedback_inputs=32,linear_calls=512,
                sent_bytes=client.sent,received_bytes=client.received,matrix_clocks=client.compute,
                setup_pin_sim_clocks='' if args.port else setup,
                pin_sim_clocks='' if args.port else client.wire,
                serial_setup_ns=setup if args.port else '',host_elapsed_ns=elapsed if args.port else '',
                verified_integers=sum(trace[f'y{i}'].size for i in range(8)),
                verified_logits=trace['logits'].size,input_sha256=digest([trace['inputs']]),
                activation_sha256=digest(trace[f'x{i}'] for i in range(8)),
                integer_sha256=digest(trace[f'y{i}'] for i in range(8)),
                host_logits_sha256=digest([trace['logits']]))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use ordinary Python with assertions enabled')
    parser = arguments(__doc__)
    args = parser.parse_args()
    if args.port and not args.path:
        parser.error('specify --path for hardware')
    paths = (args.path,) if args.path else PATHS
    print_rows([asyncio.run(run(args,name)) for name in paths])
