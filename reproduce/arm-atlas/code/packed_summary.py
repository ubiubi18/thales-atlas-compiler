"""Verify the fourth ULX3S image against the original three, without model inputs."""
import json
from statistics import median
from analyze import HOSTS, OUT, ROOT, read, save
from board_build import digest, report_fields
from board_summary import CLOCK, simulation_fields
from board_loader import archived


def check_pins():
    for src in ('synthetic','captured','live'):
        target = read('m1',f'packed-{src}.csv')
        assert target==read('pi4',f'packed-{src}.csv')
        assert len(target)==(1 if src=='live' else 4)
        for host in HOSTS:
            base = [r for r in read(host,f'board-{src}.csv') if r['path']=='receiver']
            for row, original in zip(target,base,strict=True):
                simulation_fields(row)
                assert row['path']=='packed'
                for key in original:
                    if key not in ('path','received_bytes','pin_sim_clocks'):
                        assert row[key]==original[key], key
                saved = int(original['received_bytes'])-int(row['received_bytes'])
                assert saved>=0
                # One more SIZE clock per matrix. Each transmitted byte takes
                # 250 line clocks plus one cycle before the next start bit.
                frames = int(row['verified_integers'])//896
                assert int(row['verified_integers'])==frames*896
                assert int(row['pin_sim_clocks'])==int(original['pin_sim_clocks'])-251*saved+8*frames
                if src=='live':
                    assert frames==64 and int(row['verified_logits'])==16384
                    assert int(row['feedback_inputs'])==32 and int(row['linear_calls'])==512
                elif row['phase']=='setup':
                    assert frames==0 and saved==0
                else:
                    assert frames==1 and len(row['result_sha256'])==64


def check_routes():
    assert (OUT/'m1/packed-checks.info').read_text().strip()==(
        'PASS 99 RTL packets, signed widths 1 through 30 and six malformed packets')
    reports = json.loads((OUT/'m1/packed-reports.json').read_text())
    rows = read('m1','packed-routes.csv')
    assert len(reports)==len(rows)==3
    assert len({r['rtlil_sha256'] for r in rows})==1
    assert len({(r['multipliers'],r['ram'],r['comb'],r['ff']) for r in rows})==1
    for i,r in enumerate(rows,1):
        assert r['path']=='packed' and int(r['seed'])==i
        assert r['lpf_sha256']==digest(ROOT/'code/board_pins.lpf')
        for k,v in report_fields(reports[f'packed-{i}']).items():
            assert float(r[k])==v
        if i==1:
            assert r['pack_roundtrip']=='1'
        else:
            assert not r['bit_sha256'] and not r['bit_bytes'] and not r['pack_roundtrip']
    archived(packed=True)


def main():
    check_pins()
    check_routes()
    devices = read('m1','board-routes.csv') + read('m1','packed-routes.csv')
    timings = read('m1','board-live.csv') + read('m1','packed-live.csv')
    results = []
    for row in timings:
        name = row['path']
        group = [r for r in devices if r['path']==name]
        positions = int(row['positions'])
        assert positions==64
        tx,rx = int(row['sent_bytes']), int(row['received_bytes'])
        if name in ('receiver','packed'):
            method = 'fixed' if name=='receiver' else 'pack'
            for host in HOSTS:
                cpu = [r for r in read(host,'resonance-host.csv') if r['method']==method]
                assert len(cpu)==8 and all(int(r['payload_bytes'])+80*positions==rx for r in cpu)
        clocks = int(row['pin_sim_clocks'])
        setup = int(row['setup_pin_sim_clocks'])
        results.append(dict(path=name,positions=positions,sent=tx,received=rx,wire_per_position=(tx+rx)/positions,
                            core_clocks_per_position=int(row['matrix_clocks'])/positions,
                            pin_clocks=clocks,sim_ms_per_position=1000*clocks/(CLOCK*positions),
                            sim_ms_including_setup=1000*(clocks+setup)/CLOCK,
                            median_estimate_mhz=median(float(r['estimate_mhz']) for r in group),
                            **{k:group[0][k] for k in ('multipliers','ram','comb','ff')}))
    save('packed-summary',results)
    print('Packed response matched both hosts, 12 replays, 128 model positions and three routes.')


if __name__=='__main__':
    main()
