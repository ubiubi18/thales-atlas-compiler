"""Audit archived pin simulations, or compare separately recorded physical serial runs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
from statistics import median
from analyze import HOSTS, OUT, ROOT, read, save
from board_build import digest, report_fields
from board_data import MAPS, PATHS, TARGETS, synthetic

CLOCK = 25_000_000


def expected(name):
    width = 30 if name=='receiver' else 46
    delay = {'original':20, 'reuse':21, 'receiver':16}[name]
    # One request and one response header per map, plus two counter bytes.
    return dict(sent_bytes=sum(n*(m//16 if name=='original' else 1)+8 for n,m in MAPS),
                received_bytes=sum(m*width//8 + 10 for _,m in MAPS),
                matrix_clocks=sum(n*m//32 + delay for n,m in MAPS))


def simulation_fields(row):
    assert row['transport']=='cxxrtl'
    assert not row['host_elapsed_ns'] and not row.get('serial_roundtrip_ns') and not row.get('serial_setup_ns')
    assert int(row['pin_sim_clocks']) >= 250*(int(row['sent_bytes'])+int(row['received_bytes']))


def fixture_hashes():
    return [hashlib.sha256(struct.pack('<896q',*values)).hexdigest() for _,values in synthetic()[2]]


def check_replays(host, source):
    rows = read(host,'board-'+source+'.csv')
    assert len(rows)==12
    hashes = fixture_hashes() if source=='synthetic' else None
    clock_counts = {}
    for name in PATHS:
        setup,*passes = [r for r in rows if r['path']==name]
        assert setup['phase']=='setup' and setup['trial']=='-1'
        assert int(setup['injection'])==int(source=='synthetic')
        assert int(setup['sent_bytes'])==24+40960+(0 if name=='receiver' else 1792)
        assert int(setup['received_bytes'])==40 and int(setup['verified_integers'])==0
        assert [int(r['trial']) for r in passes]==[0,1,2]
        for r in [setup,*passes]:
            simulation_fields(r)
            assert r['source']==source
        for r in passes:
            assert r['phase']=='pass' and int(r['verified_integers'])==896
            for key, value in expected(name).items():
                assert int(r[key])==value
        digests = [r['result_sha256'] for r in passes]
        if hashes is None:
            hashes = digests
        assert digests==hashes and all(len(h)==64 for h in hashes)
        assert len({r['pin_sim_clocks'] for r in passes})==1
        clock_counts[name] = (int(setup['pin_sim_clocks']), int(passes[0]['pin_sim_clocks']))
    return clock_counts


def simulations():
    for src in ('synthetic','captured','live'):
        assert read('m1','board-'+src+'.csv')==read('pi4','board-'+src+'.csv')
    reports = json.loads((OUT/'m1/board-reports.json').read_text())
    routes = read('m1','board-routes.csv')
    assert len(routes)==len(reports)==9
    for host in HOSTS:
        rate = 115200 if host=='m1' else 1000000
        assert (OUT/host/'board-pty.info').read_text().strip()==(
            f'PASS local PTY at nominal {rate} with 12 exchanges, 896 matched integers and interrupted reload protection')
        times = check_replays(host,'synthetic')
        assert check_replays(host,'captured')==times
        live = read(host,'board-live.csv')
        assert [r['path'] for r in live]==list(PATHS)
        reference, = [r for r in read(host,'feedback-check.csv') if r['mode']=='thales17']
        for r in live:
            simulation_fields(r)
            name = r['path']
            assert int(r['positions'])==64 and int(r['linear_calls'])==512
            assert int(r['verified_integers'])==57344 and int(r['verified_logits'])==16384
            assert int(r['feedback_inputs'])==32
            assert int(r['setup_pin_sim_clocks'])==times[name][0]
            assert int(r['pin_sim_clocks'])==64*times[name][1]
            for k,v in expected(name).items():
                assert int(r[k])==64*v
            for k in ('input_sha256','activation_sha256','integer_sha256','host_logits_sha256'):
                assert r[k]==reference[k]
    results = []
    for name in PATHS:
        group = [r for r in routes if r['path']==name]
        assert [int(r['seed']) for r in group]==[1,2,3]
        assert len({r['rtlil_sha256'] for r in group})==1
        assert len({(r['multipliers'],r['ram'],r['comb'],r['ff']) for r in group})==1
        for r in group:
            assert r['lpf_sha256']==digest(ROOT/'code/board_pins.lpf')
            for k,v in report_fields(reports[name+'-'+r['seed']]).items():
                assert math.isclose(float(r[k]),v,rel_tol=1e-10)
            if r['seed']=='1':
                assert int(r['bit_bytes'])>0 and len(r['bit_sha256'])==64 and r['pack_roundtrip']=='1'
            else:
                assert not any(r[k] for k in ('bit_bytes','bit_sha256','pack_roundtrip'))
        fmax = [float(r['estimate_mhz']) for r in group]
        setup,ticks = times[name]
        results.append(dict(path=name,**expected(name),setup_pin_clocks=setup,pass_pin_clocks=ticks,
                            setup_sim_ms=1000*setup/CLOCK,pass_sim_ms=1000*ticks/CLOCK,
                            pin_ratio=times['original'][1]/ticks,
                            sim_ms_for_64_with_setup=1000*(setup+64*ticks)/CLOCK,
                            min_estimate_mhz=min(fmax),median_estimate_mhz=median(fmax),
                            max_estimate_mhz=max(fmax),**{k:group[0][k] for k in
                            ('multipliers','ram','comb','ff','bit_bytes','bit_sha256')}))
    save('board-summary',results)
    print('Verified two hosts, 36 replays, 384 model positions and nine constrained routes.')


def verify_images(directory, packed=False):
    prefix = 'packed' if packed else 'board'
    rows = [r for r in read('m1',prefix+'-routes.csv') if r['seed']=='1']
    assert [r['path'] for r in rows]==(['packed'] if packed else list(PATHS))
    for r in rows:
        bit = directory/(r['path']+'-1.bit')
        if bit.stat().st_size != int(r['bit_bytes']) or digest(bit)!=r['bit_sha256']:
            raise ValueError(f'Image does not match the recorded build for {r["path"]}')
        print(bit.name,'matches the recorded seed-1 image')


def serial_runs(files):
    """Report only observations marked as serial by the device client. Never mix with simulation."""
    baseline = fixture_hashes()
    choices = {2: ('receiver','packed'), 3: PATHS, 4: TARGETS}
    if len(files) not in choices:
        raise ValueError('supply the receiver pair, the original three, or all four captures')
    paths = choices[len(files)]
    if 'packed' in paths:
        packed_sizes = [int(r['received_bytes']) for r in read('m1','packed-synthetic.csv')
                        if r['phase']=='pass']
        assert len(packed_sizes)==3
    values = {}
    for file in files:
        with file.open() as f:
            setup,*passes = list(csv.DictReader(f))
        name = setup['path']
        assert name in paths and name not in values
        assert setup['phase']=='setup' and len(passes)>=6 and len(passes)%3==0
        for r in [setup,*passes]:
            assert r['path']==name and r['source']=='synthetic' and r['transport']=='serial'
            assert not r['pin_sim_clocks'] and r['injection']=='0'
            assert 0 < int(r['serial_roundtrip_ns']) <= int(r['host_elapsed_ns'])
        for i,r in enumerate(passes):
            assert int(r['trial'])==i and r['phase']=='pass' and int(r['verified_integers'])==896
            assert r['result_sha256']==baseline[i%3]
            fields = expected('receiver' if name=='packed' else name)
            if name=='packed':
                fields['received_bytes'] = packed_sizes[i%3]
            assert all(int(r[k])==v for k,v in fields.items())
        # Leave one full three-input round out of the steady-state measurement.
        samples = [int(x['host_elapsed_ns'])/1e6 for x in passes[3:]]
        values[name] = (int(setup['host_elapsed_ns'])/1e6, samples)
    assert set(values)==set(paths) and len({len(v[1]) for v in values.values()})==1
    print('path,setup_ms,warm_passes,median_ms,p95_ms,ratio_of_medians')
    for name in paths:
        setup,samples = values[name]
        p95 = sorted(samples)[math.ceil(.95*len(samples))-1]
        print(f'{name},{setup:.3f},{len(samples)},{median(samples):.3f},{p95:.3f},'
              f'{median(values[paths[0]][1])/median(samples):.4f}')


if __name__=='__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    group = arg.add_mutually_exclusive_group()
    group.add_argument('--images',type=Path,help='verify the selected seed-1 configuration digests')
    group.add_argument('--serial',type=Path,nargs='+',help='two, three or four physical synthetic trial CSVs')
    arg.add_argument('--packed',action='store_true',help='check only the packed image with --images')
    args = arg.parse_args()
    if args.packed and not args.images:
        arg.error('--packed requires --images')
    if args.images:
        verify_images(args.images, args.packed)
    elif args.serial:
        serial_runs(args.serial)
    else:
        simulations()
