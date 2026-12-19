"""Run YoWASP in a private workspace. Record final reports, even for timing misses."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from am_spec import CORES, BANKS, accumulation_width, bank_width, weight_width

RTL = Path('rtl')
RAW = Path('raw')


def run(args, log):
    with (RTL/log).open('w') as stream:
        subprocess.run(args, cwd=RTL, stdout=stream, stderr=subprocess.STDOUT, check=True)


def build(mode):
    run(['yowasp-yosys', '-ql', mode+'-synth.log', '-p',
         f'read_rtlil {mode}.il; synth_ecp5 -top core -json {mode}.json -noiopad; stat'],
        mode+'-yosys.log')
    for seed in range(1, 4):
        base = f'{mode}-{seed}'
        run(['yowasp-nextpnr-ecp5', '--85k', '--package', 'CABGA381', '--speed', '6',
             '--out-of-context', '--json', mode+'.json', '--freq', '100',
             '--timing-allow-fail', '--seed', str(seed), '--report', base+'.json'],
            base+'.log')
        values = extract(mode, seed)
        print(mode, seed, values['multipliers'], 'MULT18X18D,',
              round(values['estimated_mhz'], 2), 'MHz', flush=True)


def extract(mode, seed):
    base = f'{mode}-{seed}'
    data = json.loads((RTL/(base+'.json')).read_text())
    assert 'Program finished normally.' in (RTL/(base+'.log')).read_text()
    digest = hashlib.sha256((RTL/(mode+'.il')).read_bytes()).hexdigest()
    name = mode.removeprefix('bank_').removeprefix('pipe_')
    width = bank_width(name) if mode != name else accumulation_width(mode)
    return dict(mode=name, seed=seed, weight_bits=weight_width(name),
                accumulator_bits=width, **measurements(data), rtlil_sha256=digest)


def measurements(data):
    assert set(data['fmax']) == {'clk'}
    timing = data['fmax']['clk']
    resources = data['utilization']
    assert timing['constraint'] == 100
    assert resources['MULT18X18D']['available'] == 156
    worst = data['critical_paths'][0]
    assert worst['from'] == worst['to'] == 'posedge clk'
    delay = sum(item['delay'] for item in worst['path'])
    assert abs(delay - 1000/timing['achieved']) < .005
    return dict(multipliers=resources['MULT18X18D']['used'],
                comb=resources['TRELLIS_COMB']['used'], ff=resources['TRELLIS_FF']['used'],
                ram=resources['DP16KD']['used'], estimated_mhz=timing['achieved'],
                target_mhz=timing['constraint'], critical_ns=delay)


def report(modes, filename):
    rows = [extract(name, seed) for name in modes for seed in range(1, 4)]
    RAW.mkdir(exist_ok=True)
    with (RAW/filename).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    reports = {}
    for mode in modes:
        for seed in range(1, 4):
            stem = f'{mode}-{seed}'
            item = json.loads((RTL/(stem+'.json')).read_text())
            reports[stem.removeprefix('bank_').removeprefix('pipe_')] = item
    (RAW/filename.replace('routes.csv', 'reports.json')).write_text(
        json.dumps(reports, separators=(',', ':'), sort_keys=True)+'\n')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--bank', action='store_true')
    group.add_argument('--pipeline', action='store_true')
    args = parser.parse_args()
    prefix = 'pipe' if args.pipeline else ('bank' if args.bank else '')
    modes = [prefix+'_'+name for name in BANKS] if prefix else CORES
    for name in modes:
        build(name)
    report(modes, ('am-'+prefix+'-' if prefix else 'am-')+'routes.csv')
