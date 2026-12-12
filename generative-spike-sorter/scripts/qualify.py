"""P1 qualification on features only. Each cluster call launches a fresh process."""
from hashlib import sha256
import json
from importlib.metadata import version
import numpy as np
from gensort.inference import cluster
from gensort.inference.native import PIN, THREADS, BACKEND


def digest(x):
    return sha256(x.tobytes(order='C')).hexdigest()


def qualify():
    if version('isosplit5') != '0.2.3':
        raise RuntimeError('wrong native package version')
    rng = np.random.default_rng(20261212)
    x = rng.normal(size=(3,600)).T
    x[:300] -= 4
    x[300:] += 4
    order = rng.permutation(len(x))
    single = rng.normal(size=(400, 3))
    unequal = np.vstack((single-5, single[:120]+5))
    rank = single[:,:1]
    cases = {'two': (x,2), 'one': (single,1), 'unequal': (unequal,2),
             'rank': (np.c_[rank,rank*2],1), 'near': (np.c_[rank,rank*2+1e-8*single[:,1:2]],1),
             'ties': (np.vstack([np.eye(3),-np.eye(3)]).repeat(10,axis=0),'unsupported_initializer'),
             'duplicate': (np.repeat(x, 2, axis=0),'unsupported_initializer'),
             'zero': (np.ones((32,3)), 'zero_rank')}
    evidence = {}
    for name, (values, expected) in cases.items():
        def measure(rows, keys):
            info = cluster(rows, keys)
            return dict(status=info['status'], reason=info.get('reason'),
                        counts=np.bincount(info.get('labels', [])).tolist() if 'labels' in info else [],
                        hashes={k: digest(v) for k,v in info.items() if isinstance(v,np.ndarray)})
        record = measure(values, list(range(len(values))))
        evidence[name] = record
        if name == 'two':
            frozen = {'labels': 'baf75d2666421e855d797a1ce73885e8ec00dc81b6bb55de697b141d549a2b9e',
                      'features': '6dc9f90864365ae5f9f135acd1b227315567ee218b0185c37445c73c2cd7fb8e',
                      'basis': 'c7c81a7dc26833f0f91c10eccb31bb68e87c4415c96862d10a5cc342e3b17e52'}
            if not frozen.items() <= record['hashes'].items():
                raise RuntimeError(('P1-v2 fingerprint changed', record))
            for i in range(9):
                perm = order if i % 2 == 0 else np.arange(len(values))
                if measure(values[perm], perm.tolist()) != record:
                    raise RuntimeError('row order or fresh process mismatch')
        if isinstance(expected, int):
            if len(record['counts']) != expected:
                raise RuntimeError((name, record))
        elif record['status'] != expected or (name in ('duplicate','ties') and record['reason'] != 'duplicate_scores'):
            raise RuntimeError((name, record))
    return dict(initializer_id=BACKEND, threads=THREADS, files=PIN, cases=evidence, fresh_two=10,
                layout='features,samples float64 Fortran', initial_labels='native first-three parcel split',
                isocut_threshold=1., min_cluster_size=10, K_init=200, refine_clusters=False,
                max_iterations_per_pass=500, final_reassign=False, radius_factor=.95, seed=None)


if __name__ == '__main__':
    print(json.dumps(qualify(), indent=2))
