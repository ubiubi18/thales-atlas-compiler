"""Exercise the installed private workers over local JSON lines, without saving any text."""
import argparse
from local_test import batch, process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('cache','cache2'),default='cache')
    parser.add_argument('--threads',type=int,choices=(2,3,4),default=2)
    opts = parser.parse_args()
    mixed = ['A story about', 'Das Licht', '春天', 'A poem about\nthe wind',
             'The first apple', 'Every summer we', 'Blue and green', 'En hiver']
    trials = [batch(mixed, list(range(1,9))), batch(mixed[:1], 3),
              batch(mixed[:4], [2,3,1,1]), batch(mixed[:3], [3,2,4])]
    # A full prompt forces a second prefill and growth before a following short group.
    long_group = batch([' tea'*256,' tea'], [1,2])
    expected = process('stock', [*trials,long_group,trials[1]])
    observed = process(opts.mode, [trials[0], b'{', *trials[1:], batch([' tea'*257]),
                                 long_group, trials[1], trials[0]],'--threads',str(opts.threads))
    assert list(observed[1]) == list(observed[5]) == ['error']
    outputs = [observed[0], *observed[2:5], *observed[6:-1]]
    assert outputs[-2]['evaluated_tokens'] == 257
    assert observed[0]['results'] == observed[-1]['results']
    for actual, ref in zip(outputs, expected, strict=True):
        assert actual['results'] == ref['results']
        assert actual['prefix_tokens'] == 0
        assert actual['evaluated_tokens'] == actual['prompt_tokens'] == ref['prompt_tokens']
    assert [r['tokens'] for r in outputs[0]['results']] == list(range(1,9))
    if opts.mode=='cache2':
        stem = 'A small cottage near the forest'
        question = batch([stem+' has a garden'],3)
        related = batch([stem+' has a roof'],2)
        long = batch([' tea'*69+' or coffee'],3)
        follow = batch([' tea'*69+' and milk'],3)
        grow = batch([' tea'*254+' and'],4)
        checks = [question, related, related, trials[2], related, long, follow, grow, question]
        control = process(opts.mode, checks, '--threads', str(opts.threads))
        resumed = process(opts.mode, checks, '--threads', str(opts.threads), '--reuse-prefix')
        for i,(before,after) in enumerate(zip(control,resumed,strict=True)):
            assert before['results']==after['results']
            assert before['prefix_tokens']==0
            expected_reuse = i in (1,2,6)
            assert (after['prefix_tokens']>0)==expected_reuse
            assert after['prefix_tokens']+after['evaluated_tokens']==before['prompt_tokens']
            assert after['evaluated_tokens']>=1
            if i==6:
                assert after['evaluated_tokens']==64
    print(f'PASS {opts.mode}, {opts.threads} threads, 1/3/4/8 inputs, decreasing batch, '
          '257-token group, UTF-8, recovery and stock agreement')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    main()
