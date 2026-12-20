"""Compile flags and paired measurement order for the native generation control."""
import numpy as np

cc = ["clang++", "-std=c++17", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Werror", "-dynamiclib"]


def interleave(models,measure,reps,rng):
    # A randomized order and its reverse make one paired observation.
    rows=[]
    for _ in range(reps):
        order=list(range(len(models)))
        rng.shuffle(order)
        sums=np.zeros(len(order))
        for i in order+order[::-1]:
            sums[i] += measure(models[i])
        rows.append(sums/2)
    return np.array(rows)
