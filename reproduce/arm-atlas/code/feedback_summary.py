"""Reconcile both CPU simulations and the ECP5 reports. Only the Python library is required."""
import json
import math
import re
from statistics import median
from am_route import measurements
from am_spec import BANKS, accumulation_width, bank_width, weight_width
from analyze import HOSTS, OUT, read, save


def indexed(rows, key, values, modes=BANKS):
    expected = {(mode, str(value)) for mode in modes for value in values}
    found = {(r['mode'], r[key]): r for r in rows}
    assert set(found) == expected and len(rows) == len(expected)
    return found


def hash_fields(row):
    for key, value in row.items():
        if key.endswith('_sha256'):
            assert re.fullmatch('[0-9a-f]{64}', value)


def routes(prefix, modes=BANKS):
    table = indexed(read('m1', prefix+'-routes.csv'), 'seed', [1, 2, 3], modes)
    reports = json.loads((OUT/'m1'/(prefix+'-reports.json')).read_text())
    assert set(reports) == {f'{mode}-{seed}' for mode, seed in table}
    for (mode, seed), row in table.items():
        hash_fields(row)
        assert int(row['weight_bits']) == weight_width(mode)
        width = accumulation_width(mode) if prefix == 'receiver' else bank_width(mode)
        assert int(row['accumulator_bits']) == width
        for key, value in measurements(reports[f'{mode}-{seed}']).items():
            assert math.isclose(value, float(row[key]), rel_tol=1e-10)
    return table


def routing_summary(rows, mode):
    trials = [rows[mode, str(seed)] for seed in (1, 2, 3)]
    clocks = [float(x['estimated_mhz']) for x in trials]
    assert len({r['rtlil_sha256'] for r in trials}) == 1
    result = dict(median_mhz=median(clocks), min_mhz=min(clocks), max_mhz=max(clocks),
                  meets_100_mhz=sum(x >= 100 for x in clocks))
    for k in ('multipliers', 'ram', 'comb', 'ff'):
        result[k] = median(int(r[k]) for r in trials)
    return result


def verify_host(host):
    old = indexed(read(host, 'am-pipe-rtl.csv'), 'trial', range(3))
    replay = indexed(read(host, 'feedback-rtl.csv'), 'trial', range(3))
    loop = indexed(read(host, 'feedback-loop.csv'), 'sequence', range(2))
    checks = indexed(read(host, 'feedback-check.csv'), 'seed', [101])
    for key, row in replay.items():
        hash_fields(row)
        base = old[key]
        for field in ('vectors_sha256', 'outputs_sha256'):
            assert row[field] == base[field]
        assert int(base['errors']) == 0
        assert int(row['original_pairs']) == int(base['inputs']) == 2048
        assert int(row['input_pairs']) == 320
        assert int(row['verified_lanes']) == int(base['checked_lanes']) == 896
        assert int(row['stalls']) == (38 if key[1] == '2' else 0)
        clean = int(base['elapsed_to_last_pair']) - int(base['bubbles'])
        assert int(row['cycles_to_last_pair']) - int(row['stalls']) == clean + 1
    for (mode, _), row in loop.items():
        hash_fields(row)
        assert int(row['prompt_bytes']) == int(row['feedback_bytes']) == 16
        assert int(row['positions']) == 32 and int(row['linear_calls']) == 256
        assert int(row['input_pairs_per_position']) == 320
        assert int(row['outputs_per_position']) == 896
        assert int(row['output_bits_per_position']) == 896 * bank_width(mode)
        delay = int(replay[mode, '0']['cycles_to_last_pair']) - 2048
        assert int(row['cycles_per_position']) == 2048 + 8 * delay
        assert int(row['cycles']) == 32 * int(row['cycles_per_position'])
        assert row['model_payload_sha256'] == loop[mode, '0']['model_payload_sha256']
    for row in checks.values():
        hash_fields(row)
        for k, n in dict(sequences=2, positions=64, matrices=512, integer_values=57344,
                         integer_errors=0, logits_checked=16384, top1_matches=64,
                         feedback_inputs=32, feedback_matches=32).items():
            assert int(row[k]) == n
        assert 0 <= float(row['rmse']) <= float(row['max_abs_error']) < 2e-5
    return replay, loop, checks


def main():
    before, after = routes('am-pipe'), routes('feedback')
    hosts = {h: verify_host(h) for h in HOSTS}
    replay, loop, checks = hosts['m1']
    assert hosts['pi4'][:2] == (replay, loop)
    costs, verification = [], []
    for mode in BANKS:
        same = {}
        for k in ('input', 'activation', 'integer', 'host_logits'):
            field = k + '_sha256'
            same[k+'_match'] = int(checks[mode, '101'][field] == hosts['pi4'][2][mode, '101'][field])
        assert same['input_match'] == same['activation_match'] == same['integer_match'] == 1
        for host in HOSTS:
            item = hosts[host][2][mode, '101']
            verification.append(dict(host=host, mode=mode, **{k: v for k,v in item.items()
                                      if k not in ('mode', 'seed') and not k.endswith('_sha256')}, **same))
        a, b = routing_summary(before, mode), routing_summary(after, mode)
        row = replay[mode, '0']
        step = loop[mode, '0']
        returned = int(step['output_bits_per_position']) // 8
        former = 2 * int(row['original_pairs'])
        now = 2 * int(row['input_pairs'])
        streaming = int(row['cycles_to_last_pair'])
        waiting = int(step['cycles_per_position'])
        costs.append(dict(mode=mode, old_input_bytes=former, input_bytes=now, output_bytes=returned,
                          input_saved_pct=100*(former-now)/former,
                          total_saved_pct=100*(former-now)/(former+returned),
                          old_replay_cycles=streaming-1, replay_cycles=streaming,
                          serialized_cycles=waiting, serialized_us_at_100_mhz=waiting/100,
                          estimated_compute_us=waiting/b['median_mhz'],
                          **{'old_'+k: v for k,v in a.items()}, **b))
    save('feedback-costs', costs)
    save('feedback-verification', verification)
    print('Reconciled the two simulations, PyTorch checks and 24 original and revised routes.')


if __name__ == '__main__':
    main()
