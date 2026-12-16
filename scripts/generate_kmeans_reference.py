#!/usr/bin/env python3
#
#  generate_kmeans_reference.py
#  snicholls-core
#
#  Copyright 2010-2026 Saxon Herschel Nicholls
#
#  Writes the SciPy reference data in tests/stats/kmeans_test.cpp: the points, the starts SciPy's kmeans draws for
#  each restart (recorded by replaying its generator), and its result. Needs SciPy 1.18.1 and NumPy 2.5.5; not run
#  by CTest (core's checks need no third-party Python). Paste its output over the block in the test.
#
import numpy as np
from scipy.cluster.vq import kmeans
from scipy.cluster.vq._vq_impl import _kmeans
r = np.random.default_rng(20261216)
# three 2-D blobs, 30 points, plus a 3-D set of 24
pts2 = np.vstack([r.normal(c, 0.6, size=(10, 2)) for c in ([0, 0], [4, 1], [1, 5])])
pts3 = np.vstack([r.normal(c, 0.8, size=(8, 3)) for c in ([0, 0, 0], [3, 3, 0], [0, 3, 3])])
def emit(name, a):
    print(f"constexpr std::array<pt{a.shape[1]}, {len(a)}> {name}{{{{")
    for p in a: print("    pt%d{{%s}}," % (a.shape[1], ", ".join(repr(float(x)) for x in p)))
    print("}};")
def run(name, obs, k, it, seed):
    book, d = kmeans(obs, k, iter=it, rng=seed)
    g = np.random.default_rng(seed)
    starts = [g.choice(len(obs), size=k, replace=False) for _ in range(it)]
    dists = [_kmeans(obs, obs[s])[1] for s in starts]
    assert min(dists) == d, (dists, d)
    print(f"// {name}: scipy.cluster.vq.kmeans(obs, {k}, iter={it}, rng={seed})")
    print(f"constexpr std::array<std::array<std::size_t, {k}>, {it}> {name}_starts{{{{")
    for s in starts: print("    {%s}," % ", ".join(str(int(i)) for i in s))
    print("}};")
    print(f"constexpr double {name}_distortion = {float(d)!r};")
    print(f"constexpr std::size_t {name}_k = {len(book)};")
    emit(f"{name}_centroids", book)
emit("blobs2", pts2); emit("blobs3", pts3)
run("scipy2", pts2, 3, 6, 7)
run("scipy3", pts3, 4, 5, 11)
f = np.array([[1.9,2.3],[1.5,2.5],[0.8,0.6],[0.4,1.8],[1.0,1.0]])
b, d = _kmeans(f, f[[0, 2]]); print("// docstring", b.tolist(), repr(float(d)))
b, d = _kmeans(f, np.array([[1.9,2.3],[0.8,0.6],[100.,100.]])); print("// empty", b.tolist(), repr(float(d)))
