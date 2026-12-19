"""Audit device results and choose complete-model paths only on the validation split."""
from statistics import median, geometric_mean
from analyze import read, save

METHODS = ('mps', 'dense', 'dense1', 'select', 'project', 'project4')
SEEDS = (101, 211, 307, 419, 523)
MODES = ('thales2', 'even2')
BATCHES = (1, 32, 4, 64)


def verify(split, rounds, training):
    refs = read('m1', f'ar-{split}-inputs.csv')
    keys = {(m, s, b) for m in MODES for s in SEEDS for b in BATCHES}
    assert len(refs) == len(keys)
    assert {(r['mode'], int(r['seed']), int(r['batch'])) for r in refs} == keys
    prompts = {}
    for r in refs:
        b = int(r['batch'])
        assert r['model_sha256'] == training[r['mode'], int(r['seed'])]
        assert len(bytes.fromhex(r['reference_sha256'])) == 32
        assert r['split'] == split
        assert (int(r['steps']), int(r['given'])) == ((32,16) if b in (1,32) else (64,64))
        assert prompts.setdefault(b, r['prompt_sha256']) == r['prompt_sha256']
    assert len(set(prompts.values())) == 4
    records = read('m1', f'ar-{split}.csv')
    assert len(records) == len(keys) * (rounds+1) * len(METHODS)
    results = {}
    for r in records:
        mode, seed, batch = r['mode'], int(r['seed']), int(r['batch'])
        assert r['split'] == split and (mode,seed,batch) in keys
        t, given = (32,16) if batch in (1,32) else (64,64)
        assert int(r['steps']) == t and int(r['given']) == given
        i, order, backend = int(r['round']), int(r['order']), r['backend']
        assert -1 <= i < rounds and 0 <= order < 6
        assert backend == METHODS[([0,1,5,2,4,3][order]+i)%6]
        assert int(r['weight_bytes']) == (345344 if backend in METHODS[:3] else 222528)
        assert int(r['positions']) == batch*t and int(r['checked_logits']) == batch*t*256
        assert int(r['matching_generated']) == batch*(t-given)
        assert int(r['matching_top1']) == int(r['matching_dense_top1']) == batch*t
        assert 0 <= float(r['rmse']) <= float(r['max_abs_error']) < .001
        assert 0 < float(r['gpu_ms']) and 0 < float(r['wall_ms'])
        key = (batch,mode,seed,i,backend)
        assert key not in results
        results[key] = r
    return results, set(prompts.values())


def main():
    training = {(r['mode'], int(r['seed'])):r['sha256']
                for r in read('m1','an-training.csv') if r['step']=='4096'}
    valid, earlier = verify('validation',6,training)
    test, later = verify('test',12,training)
    assert earlier.isdisjoint(later)
    rows, comparisons = [], []
    for b in BATCHES:
        def score(k):
            return geometric_mean(float(valid[b,mode,s,i,k]['wall_ms'])
                                  for mode in MODES for s in SEEDS for i in range(6))
        conventional = min(METHODS[:3],key=score)
        projection = min(METHODS[4:],key=score)
        for group in (*MODES, 'both'):
            modes = MODES if group=='both' else [group]
            samples = [(m,s,i) for m in modes for s in SEEDS for i in range(12)]
            wall = {}
            for method in METHODS:
                observed = [test[b,m,s,i,method] for m,s,i in samples]
                wall[method] = [float(r['wall_ms']) for r in observed]
                rows.append(dict(mode=group, batch=b, method=method, model_bytes=observed[0]['weight_bytes'],
                                 validation_geomean_all_models_ms=score(method),
                                 test_median_wall_ms=median(wall[method]),
                                 test_median_gpu_ms=median(float(r['gpu_ms']) for r in observed),
                                 max_abs_error=max(float(r['max_abs_error']) for r in observed)))
            for contrast, base, candidate in [('validation_choice',conventional,projection),
                                              ('mps_only','mps',projection),
                                              ('same_layout','select','project')]:
                ratios = [a/z for a,z in zip(wall[base],wall[candidate],strict=True)]
                per_model = [geometric_mean(ratios[j:j+12]) for j in range(0,len(samples),12)]
                comparisons.append(dict(mode=group,batch=b,contrast=contrast,base=base,candidate=candidate,
                                        pairs=len(samples),base_ms=median(wall[base]),candidate_ms=median(wall[candidate]),
                                        speedup=geometric_mean(ratios),wins=sum(x>1 for x in ratios),
                                        models=len(per_model),models_faster=sum(x>1 for x in per_model),
                                        low_model=min(per_model),high_model=max(per_model)))
    save('ar-summary',rows)
    save('ar-paired',comparisons)
    print('AR verified 10 checkpoints, 40 cases per split and 4,320 timed GPU runs.')


if __name__ == '__main__':
    main()
