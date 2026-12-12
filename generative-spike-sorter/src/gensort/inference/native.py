"""Frozen PCA and native worker. Only training snippets cross the process boundary."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


BACKEND = 'isosplit5_0_2_3'
THREADS = dict(PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
PIN = {
    'extension': 'b4c9d836a3f33338f6c7f47a8ab30eae2e9d75c135966855e1ef0b08e2fdfa17',
    'wrapper': '5bce7c1a341cfa2d38a667c1b5ab2aeca32b7a6d3b2c4bd7f99032cf35eda738',
    'header': 'c0a81dfd2e93eef7023d274cc1ebc1eb514550bf17c1bb64a9a6a4d6913123c9',
    'source': '8e7ef20bae2292629f15c1e0b99b4a6a6f698222a097ce8280371817a8a0b202',
}


def pca(x):
    mean = x.mean(axis=0)
    z = x - mean
    values, vectors = np.linalg.eigh(z.T @ z / (len(x)-1))
    values, vectors = values[::-1], vectors[:, ::-1]
    tol = values[0]*1.e-10
    rank = np.count_nonzero(values > tol)
    # Avoid promoting a long tail of noise to unit variance after a spectral break.
    for j in range(1, min(8, rank)):
        if values[j-1] > 10*values[j] and values[j-1]-values[j] > tol:
            rank = j
            break
    basis, groups = [], []
    i = 0
    while i < rank and len(basis) < 8:
        end = i+1
        while end < rank and values[i]-values[end] <= tol:
            end += 1
        groups.append((i, end))
        space = vectors[:, i:end]
        if end == i+1:
            basis.append(space[:, 0])
        else:
            # Project coordinate axes via the full tied subspace, even across PC 8.
            for row in space:
                v = space @ row
                for _ in range(2):
                    for prev in basis[i:]:
                        v -= (prev @ v)*prev
                norm = np.linalg.norm(v)
                if norm > 1e-10:
                    basis.append(v/norm)
                if len(basis) == min(end, 8):
                    break
        i = end
    if not basis:
        return None
    axes = np.stack(basis, axis=1)
    axes *= np.sign(axes[np.argmax(abs(axes), axis=0), np.arange(len(basis))])
    scores = z @ axes
    factor = np.linalg.cholesky(scores.T @ scores / (len(z)-1))
    features = np.linalg.solve(factor, scores.T).T
    return dict(mean=mean, basis=axes, groups=np.asarray(groups), spectrum=values,
                factor=factor, features=features)


def run(x, destination):
    import isosplit5
    import isosplit5_interface
    wrapper = Path(isosplit5.__file__)
    src = wrapper.parents[1] / 'src'
    files = dict(extension=Path(isosplit5_interface.__file__), wrapper=wrapper,
                 header=src/'isosplit5.h', source=src/'isosplit5.cpp')
    if {k: sha256(p.read_bytes()).hexdigest() for k, p in files.items()} != PIN:
        raise ValueError('unqualified native build or defaults')
    result = pca(x)
    if result is None:
        np.savez(destination, status='zero_rank')
        return
    f = result['features']
    if not np.isfinite(f).all():
        raise ValueError('nonfinite scores')
    if len(np.unique(f, axis=0)) < len(f):
        np.savez(destination, status='duplicate_scores', **result)
        return
    labels = isosplit5.isosplit5(np.asfortranarray(f.T))
    if labels.dtype != np.int32 or labels.shape != (len(x),) or np.any((labels <= 0) | (labels > len(x))):
        raise ValueError('invalid native label vector')
    ids = {}
    canonical = np.array([ids.setdefault(k, len(ids)) for k in labels], dtype='<i4')
    np.savez(destination, status='clustered', labels=canonical, **result)


if __name__ == '__main__':
    run(np.load(sys.argv[1], allow_pickle=False), sys.argv[2])
