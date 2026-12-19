"""Verify the optional CPU-side row gain, including the unpacking cost and modeled link."""
from statistics import median, geometric_mean
from am_spec import BANKS, accumulation_width, bank_width
from analyze import HOSTS, read, save
from feedback_summary import hash_fields, indexed, routes, routing_summary

ROWS = tuple(mode for mode in BANKS if mode != 'dense4_pack')
WIDTHS = (16, 8, 4, 2)


def host_timings():
    fixtures = {mode: set() for mode in ROWS}
    summary = []
    for host in HOSTS:
        samples = read(host, 'receiver-host.csv')
        assert len(samples) == 48
        for mode in ROWS:
            rows = [r for r in samples if r['mode'] == mode]
            times = {'scaled': [], 'receiver': []}
            for i in range(8):
                pair = [r for r in rows if int(r['round']) == i]
                order = list(times) if i % 2 == 0 else list(reversed(times))
                assert [r['path'] for r in pair] == order
                for pos, r in enumerate(pair):
                    hash_fields(r)
                    fixtures[mode].add(r['fixture_sha256'])
                    assert int(r['position']) == pos
                    assert int(r['verified_values']) == 57344 and int(r['frames']) == 2048
                    remote = r['path'] == 'receiver'
                    assert int(r['bits']) == (accumulation_width(mode) if remote else bank_width(mode))
                    assert int(r['gain_bytes']) == (1792 if remote else 0)
                    assert 0 < float(r['ns_per_frame']) < float('inf')
                    times[r['path']].append(float(r['ns_per_frame']))
            old, new = times.values()
            summary.append(dict(host=host, mode=mode, paired_rounds=len(old),
                                unpack_scaled_ns=median(old), unpack_restore_ns=median(new),
                                median_paired_extra_ns=median(b-a for a,b in zip(old,new)),
                                paired_rate=geometric_mean(a/b for a,b in zip(old,new))))
    assert all(len(s)==1 for s in fixtures.values())
    save('receiver-host',summary)


def check_loop(host):
    data = indexed(read(host, 'receiver-loop.csv'), 'sequence', [0,1], ROWS)
    base = indexed(read(host, 'feedback-loop.csv'), 'sequence', [0,1])
    verified = indexed(read(host, 'feedback-check.csv'), 'seed', [101])
    for (mode, seq), row in data.items():
        hash_fields(row)
        prev = base[mode,seq]
        for field in ('positions','linear_calls','input_pairs_per_position','outputs_per_position',
                      'model_payload_sha256','trajectory_sha256','prompt_bytes','feedback_bytes'):
            assert row[field]==prev[field]
        assert int(row['identical_integers']) == 32*896 and int(row['identical_logits']) == 32*256
        assert row['logits_sha256'] == verified[mode,'101']['host_logits_sha256']
        assert int(row['output_bits_per_position']) == 896 * accumulation_width(mode)
        assert int(row['cycles_per_position']) == int(prev['cycles_per_position'])-8*5
        assert int(row['cycles']) == 32*int(row['cycles_per_position'])
    return data


def costs():
    results = []
    measured = routes('receiver', ROWS)
    replay = indexed(read('m1','am-pipe-rtl.csv'),'trial',range(3))
    original = indexed(read('m1','feedback-loop.csv'),'sequence',[0,1])
    new = {host: check_loop(host) for host in HOSTS}
    for mode in ROWS:
        row = new['m1'][mode,'0']
        resources = routing_summary(measured,mode)
        old_out = int(original[mode,'0']['output_bits_per_position']) // 8
        out = int(row['output_bits_per_position']) // 8
        assert old_out-out == 1792
        cycles = int(row['cycles_per_position'])
        results.append(dict(mode=mode, setup_cycles=int(replay[mode,'0']['setup_cycles'])-448,
                            host_gain_bytes=1792, host_multiplies=896, input_bytes=640,
                            output_bytes=out, old_total_bytes=4096+old_out, total_bytes=640+out,
                            saved_pct=100*(4096+old_out-640-out)/(4096+old_out),
                            serialized_cycles=cycles, estimated_compute_us=cycles/resources['median_mhz'],
                            **resources))
    save('receiver-costs',results)


def link_sweep():
    base = indexed(read('m1','am-pipe-rtl.csv'),'trial',range(3))
    rows = read('m1','feedback-link.csv')
    data = {(r['mode'],r['path'],int(r['bits_per_cycle_each_way'])):r for r in rows}
    assert len(rows)==len(data)==44
    summary = []
    for mode in BANKS:
        original = base[mode,'0']
        paths = ('original','reuse','receiver') if mode in ROWS else ('original','reuse')
        digests = set()
        for width in WIDTHS:
            reference = int(data[mode,'original',width]['cycles_with_return'])
            for path in paths:
                r = data[mode,path,width]
                hash_fields(r)
                digests.add(r['outputs_sha256'])
                assert r['vectors_sha256']==original['vectors_sha256']
                pairs = 2048 if path=='original' else 320
                assert int(r['input_pairs'])==pairs and int(r['checked_values'])==896
                delay = int(original['elapsed_to_last_pair'])-2048 + {'original':0,'reuse':1,'receiver':-4}[path]
                to_output = 2048 + 8*delay + (16//width-1)*pairs
                assert int(r['cycles_to_output'])==to_output
                drain = int(r['extra_drain_cycles'])
                elapsed = int(r['cycles_with_return'])
                peak = int(r['peak_queue_bits'])
                bits = accumulation_width(mode) if path=='receiver' else bank_width(mode)
                assert 0 < peak <= 192*bits
                assert elapsed==to_output+drain and drain>0
                assert elapsed*width>=max(896*bits,pairs*16)
                summary.append(dict(mode=mode, bits_per_cycle_each_way=width, path=path,
                                    cycles_to_output=to_output, extra_drain_cycles=drain,
                                    cycles_with_return=elapsed, peak_queue_bytes=(peak+7)//8,
                                    ratio_to_original=reference/elapsed,
                                    time_saved_pct=100*(reference-elapsed)/reference))
        assert len(digests)==1
    save('receiver-links',summary)
    from receiver_chart import plot
    plot(summary)


if __name__=='__main__':
    costs()
    link_sweep()
    host_timings()
    print('Verified both receiver traces, 9 routes, 44 modeled transfers and 96 CPU timings.')
