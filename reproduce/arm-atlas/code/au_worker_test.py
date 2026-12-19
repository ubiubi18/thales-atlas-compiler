"""Exercise the installed private workers over local JSON lines, without saving any text."""
from local_test import batch, process


def main():
    mixed = ['A story about', 'Das Licht', '春天', 'A poem about\nthe wind',
             'The first apple', 'Every summer we', 'Blue and green', 'En hiver']
    trials = [batch(mixed, list(range(1,9))), batch(mixed[:1], 3),
              batch(mixed[:4], [2,3,1,1]), batch(mixed[:3], [3,2,4])]
    # A full prompt forces a second prefill and growth before a following short group.
    long_group = batch([' tea'*256,' tea'], [1,2])
    expected = process('stock', [*trials,long_group,trials[1]])
    observed = process('cache', [trials[0], b'{', *trials[1:], batch([' tea'*257]),
                                 long_group, trials[1], trials[0]])
    assert list(observed[1]) == list(observed[5]) == ['error']
    outputs = [observed[0], *observed[2:5], *observed[6:-1]]
    assert outputs[-2]['evaluated_tokens'] == 257
    assert observed[0]['results'] == observed[-1]['results']
    for actual, ref in zip(outputs, expected, strict=True):
        assert actual['results'] == ref['results']
        assert actual['prefix_tokens'] == 0
        assert actual['evaluated_tokens'] == actual['prompt_tokens'] == ref['prompt_tokens']
    assert [r['tokens'] for r in outputs[0]['results']] == list(range(1,9))
    print('PASS cache worker, 1/3/4/8 inputs, decreasing batch, 257-token group, UTF-8, recovery and stock agreement')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    main()
