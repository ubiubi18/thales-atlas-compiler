"""Verify three complete matrix passes on a simulated image or an explicitly named board."""
import argparse
import csv
import hashlib
from pathlib import Path
import struct
import sys
from time import perf_counter_ns
from board_data import MAPS, PATHS, TARGETS, captured, synthetic
from board_host import BoardClient, Port, Simulator, frame, parse


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--path',choices=TARGETS,help='image to test, required for hardware')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--sim-dir',type=Path,default=Path('board-build'))
    group.add_argument('--port',help='explicit device path of a programmed ULX3S')
    return parser


def connect(args, name):
    return Port(args.port) if args.port else Simulator(args.sim_dir/('sim-'+name))


def fault_checks(client, weights, gains, vectors):
    # All checks are made through the clock, RX and TX pins. The test process
    # never forces internal RAM or registers. Hardware runs skip injected errors.
    assert client.identify(fault=1)==(0,0) and client.identify(fault=2)==(0,0)
    client.command(0x10,b'x',expect=3)
    client.command(1,corrupt=True,expect=1)
    client.command(0xfe,expect=2)
    for fault in (3,4):
        packet = frame(1,77,b'')
        reply,_ = client.link.exchange(packet if fault==3 else packet[:4],fault)
        assert not reply and client.identify()==(0,0)
    # A bad load can have overwritten memory. It must disarm execution.
    client.load(weights,gains)
    assert client.identify()==(1,0)
    client.load(weights,gains,corrupt=True)
    assert client.identify()==(0,0)
    client.command(0x10,b'',expect=3)
    client.load(weights,gains)
    client.command(0x11,b'',expect=4)
    client.command(0x10,b'x',expect=2)
    data = vectors[0]*(12 if client.path=='original' else 1)
    client.command(0x10,data,corrupt=True,expect=1)
    assert client.identify()==(1,0)
    # Stop in the middle of a pass. The following full upload must reset both
    # the matrix cursor and the underlying input and scale address counters.
    client.matrix(0,vectors[0])
    assert client.identify()==(1,1)
    client.command(0x10,data,expect=4)
    response,_ = client.link.exchange(frame(1,17,b''))
    for damaged,tag in [(response,18),(response[:-1],17),(response[:-1]+bytes([response[-1]^1]),17)]:
        try:
            parse(damaged,tag)
        except ValueError:
            continue
        raise AssertionError('client accepted an invalid response')


def measurement(client, source, phase, trial, start, outputs, faults=False):
    serial = client.link.kind=='serial'
    return dict(transport=client.link.kind,path=client.path,source=source,phase=phase,trial=trial,
                injection=int(faults),sent_bytes=client.sent,received_bytes=client.received,
                matrix_clocks=client.compute,verified_integers=len(outputs),
                pin_sim_clocks='' if serial else client.wire,
                serial_roundtrip_ns=client.roundtrip_ns if serial else '',
                host_elapsed_ns=(perf_counter_ns()-start) if serial else '',
                result_sha256=hashlib.sha256(struct.pack('<'+'q'*len(outputs),*outputs)).hexdigest()
                              if outputs else '')


def verify(args, path, dataset):
    weights,gains,cases = dataset
    source = 'captured' if args.vectors else 'synthetic'
    rows = []
    with connect(args,path) as link:
        client = BoardClient(link,path)
        if args.fault_checks:
            fault_checks(client,weights,gains,cases[0][0])
        client.clear_stats()
        start = perf_counter_ns()
        client.identify()
        client.load(weights,gains)
        if client.identify()!=(1,0):
            raise RuntimeError('image did not arm after upload')
        rows.append(measurement(client,source,'setup',-1,start,[],args.fault_checks))
        for i in range(args.rounds*len(cases)):
            vectors,expected = cases[i%len(cases)]
            observed = []
            client.clear_stats()
            start = perf_counter_ns()
            for index,vector in enumerate(vectors):
                observed.extend(client.matrix(index,vector))
            row = measurement(client,source,'pass',i,start,observed)
            if observed!=expected or len(observed)!=sum(m for _,m in MAPS):
                raise RuntimeError(f'unexpected row result on pass {i}')
            rows.append(row)
        if client.identify()!=(1,0):
            raise RuntimeError('did not return to the start of the first layer')
    return rows


def print_rows(rows):
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = arguments(__doc__)
    parser.add_argument('--vectors',type=Path,help='private AM bank_thales17.json, default synthetic')
    parser.add_argument('--rounds',type=int,default=1)
    parser.add_argument('--fault-checks',action='store_true',help='simulation only')
    args = parser.parse_args()
    if args.port and (not args.path or args.fault_checks):
        parser.error('specify --path and omit --fault-checks for hardware')
    if not 1<=args.rounds<=100:
        parser.error('--rounds must be between 1 and 100')
    dataset = captured(args.vectors) if args.vectors else synthetic()
    paths = (args.path,) if args.path else PATHS
    print_rows([r for name in paths for r in verify(args,name,dataset)])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use ordinary Python with assertions enabled')
    main()
