"""Exact toy checks for the eight unsigned AN axes. Standard library only."""
import ast
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path


def axes():
    module = ast.parse((Path(__file__).parent / '../arm-atlas/code/an_model.py').read_text())
    fn = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == 'angles')
    calls = [node for node in ast.walk(fn) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'tensor']
    call, = calls
    return ast.literal_eval(call.args[0])


def overlap(x, y):
    def dot(u, v):
        return sum(a * b for a, b in zip(u, v, strict=True))
    return Fraction(dot(x, y) ** 2, dot(x, x) * dot(y, y))


def power5(v):
    return [prod(term) for term in product(v, repeat=5)]


def main():
    # A two-column identity and a projection onto its first column illustrate
    # the fractions in Figure 1.3. Tensor products of diagonal matrices keep
    # precisely the nonzero products on their diagonals.
    good, other = (1, 1), (1, 0)
    scores = [Fraction(sum(power5(v)), 32) for v in [other, other, other, good, other]]
    print('Five diagonal products:', [str(x) for x in scores])
    assert scores[3] == 1 and sum(scores) - 1 == Fraction(1, 8)
    directions = axes()
    assert len(directions) == 8
    for i, x in enumerate(directions):
        before = [overlap(x, y) for y in directions]
        after = [overlap(power5(x), power5(y)) for y in directions]
        assert after == [a**5 for a in before]
        assert before[i] == 1 and all(a < 1 for j, a in enumerate(before) if j != i)
        r = 1
        while sum(a**r for a in before) - 1 > Fraction(1, 8):
            r += 1
        print(f'{x}: other overlap sum at 5 = {float(sum(after)-1):.6f}, '
              f'first power at or below 1/8 = {r}')
    print('At the horizontal axis')
    for v in directions[:5]:
        s = overlap((1, 0), v)
        print(f'{v}: {s} -> {float(s**5):.9f}')


if __name__ == '__main__':
    main()
