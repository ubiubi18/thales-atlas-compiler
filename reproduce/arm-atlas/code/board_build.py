"""Build the default or packed pin simulators or routed ECP5 images in a private scratch directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
from board_data import PATHS

CODE = Path(__file__).resolve().parent
BUILD = Path('board-build').resolve()
RAW = Path('raw')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, log):
    with (BUILD/log).open('wb') as out:
        subprocess.run(args,cwd=BUILD,stdout=out,stderr=subprocess.STDOUT,check=True)


def emit(name):
    from amaranth.back import rtlil
    from board_engine import Board
    dut = Board(name)
    (BUILD/(name+'.il')).write_text(
        rtlil.convert(dut,name='atlas',ports=dut.ports,emit_src=False))


def compile_sim(name, runtime):
    if runtime is None:
        import yowasp_yosys
        runtime = Path(yowasp_yosys.__file__).parent/'share/include/backends/cxxrtl/runtime'
    if not (runtime/'cxxrtl/cxxrtl.h').exists():
        raise FileNotFoundError('CXXRTL runtime headers not found')
    compiler = 'clang++' if platform.system()=='Darwin' else 'g++'
    run([compiler,'-O3','-std=c++17','-I.','-I'+str(runtime.resolve()),
         f'-DATLAS_NETLIST="{name}.cc"', CODE/'board_sim.cpp','-o','sim-'+name],
        name+'-compiler.log')
    print(name,'pin simulator built',flush=True)


def report_fields(report):
    assert len(report['fmax'])==1
    clock,freq = next(iter(report['fmax'].items()))
    assert freq['constraint']==25 and freq['achieved']>=25
    paths = [p for p in report['critical_paths'] if p['from']==p['to']=='posedge '+clock]
    assert len(paths)==1
    delay = sum(r['delay'] for r in paths[0]['path'])
    assert abs(delay - 1000/freq['achieved']) < .005
    used = {k:v['used'] for k,v in report['utilization'].items()}
    assert used['TRELLIS_IO']==3 and used['DCCA']==1
    return dict(target_mhz=25,estimate_mhz=freq['achieved'],critical_ns=delay,
                io=used['TRELLIS_IO'],multipliers=used['MULT18X18D'],ram=used['DP16KD'],
                comb=used['TRELLIS_COMB'],ff=used['TRELLIS_FF'])


def route(name, reports):
    run(['yowasp-yosys','-p',
         f'read_rtlil {name}.il; synth_ecp5 -top atlas -json {name}.json; check -assert'],
        name+'-synth.log')
    records = []
    for seed in range(1,4):
        stem = f'{name}-{seed}'
        run(['yowasp-nextpnr-ecp5','--85k','--package','CABGA381','--speed','6',
             '--json',name+'.json','--freq','25','--lpf','atlas.lpf','--seed',str(seed),
             '--report',stem+'.json','--textcfg',stem+'.config'],stem+'.log')
        log = (BUILD/(stem+'.log')).read_text()
        assert 'Program finished normally.' in log and 'Placed 3 cells based on constraints.' in log
        for pin in ('clk','rx','tx'):
            assert f"pin '{pin}$tr_io' constrained to Bel" in log
        report = json.loads((BUILD/(stem+'.json')).read_text())
        reports[stem] = report
        row = dict(path=name,seed=seed,**report_fields(report),
                   rtlil_sha256=digest(BUILD/(name+'.il')),lpf_sha256=digest(BUILD/'atlas.lpf'),
                   bit_bytes='',bit_sha256='',pack_roundtrip='')
        if seed==1:
            # Always deliver seed 1. No choice based on the fastest estimate.
            run(['yowasp-ecppack',stem+'.config',stem+'.bit','--compress'],stem+'-pack.log')
            run(['yowasp-ecpunpack',stem+'.bit',stem+'.unpacked'],stem+'-unpack.log')
            with (BUILD/(stem+'.unpacked')).open() as f:
                assert f.readline().strip()=='.device LFE5U-85F'
            run(['yowasp-ecppack',stem+'.unpacked',stem+'.rebuilt.bit','--compress'],
                stem+'-repack.log')
            bit = BUILD/(stem+'.bit')
            assert bit.read_bytes()==(BUILD/(stem+'.rebuilt.bit')).read_bytes()
            row.update(bit_bytes=bit.stat().st_size,bit_sha256=digest(bit),pack_roundtrip=1)
        records.append(row)
        print(name,seed,round(row['estimate_mhz'],2),'MHz estimated for 25 MHz clock',flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['sim','compile','route'])
    parser.add_argument('--runtime',type=Path,help='directory containing cxxrtl/cxxrtl.h')
    parser.add_argument('--packed', action='store_true', help='build only the packed return image')
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    rows, reports = [], {}
    if args.action=='route':
        shutil.copyfile(CODE/'board_pins.lpf',BUILD/'atlas.lpf')
    for name in (('packed',) if args.packed else PATHS):
        if args.action!='compile':
            emit(name)
        if args.action=='sim':
            run(['yowasp-yosys','-p',f'read_rtlil {name}.il; hierarchy -top atlas; '
                 f'write_cxxrtl -O6 -g0 {name}.cc'],name+'-model.log')
        if args.action=='route':
            rows.extend(route(name,reports))
        else:
            compile_sim(name,args.runtime)
    if rows:
        prefix = 'packed' if args.packed else 'board'
        with (RAW/f'{prefix}-routes.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        (RAW/f'{prefix}-reports.json').write_text(json.dumps(reports,sort_keys=True,separators=(',',':'))+'\n')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use ordinary Python with assertions enabled')
    main()
