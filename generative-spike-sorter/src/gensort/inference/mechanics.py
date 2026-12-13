"""Metadata-supplied deformation modes in a body frame, not learned geometry."""
import numpy as np


def graph(groups,edges):
    """Contact Laplacian; edge precisions are regularizers in 1/(s um²)."""
    n = len(groups)
    lap = np.zeros((n,n))
    seen = set()
    for i,j,w in edges:
        if (not 0<=i<n or not 0<=j<n or i==j or groups[i]!=groups[j] or not np.isfinite(w)
                or w<0 or (min(i,j),max(i,j)) in seen):
            raise ValueError('invalid, repeated or cross-group mechanical edge')
        seen.add((min(i,j),max(i,j)))
        lap[i,i] += w
        lap[j,j] += w
        lap[i,j] = lap[j,i] = -w
    return lap


def deformation(positions_um,groups,edges,allowed):
    """Allow only explicitly specified nonrigid modes on one connected body each.

    No projecting out forbidden components to produce a different deformation.
    A caller may concatenate translations and pad the resulting precision by zeros.
    """
    n = len(groups)
    if (positions_um.shape!=(n,3) or allowed.ndim!=3 or allowed.shape[:2]!=(n,3)
            or not allowed.shape[2] or not np.isfinite(positions_um).all() or not np.isfinite(allowed).all()):
        raise ValueError('body coordinates and finite allowed modes required')
    lap = graph(groups,edges)
    modes = allowed.astype(np.float64,copy=True)
    for column in modes.transpose(2,0,1):
        bodies = {g for g,v in zip(groups,column) if v.any()}
        if len(bodies)!=1:
            raise ValueError('each deformation belongs to one group')
        ix = np.asarray(groups)==bodies.pop()
        if np.linalg.matrix_rank(lap[np.ix_(ix,ix)])!=ix.sum()-1:
            raise ValueError('unsupported disconnected body')
        xyz = positions_um[ix]-positions_um[ix].mean(axis=0)
        column /= np.linalg.norm(column)
        if (np.linalg.norm(column[ix].sum(axis=0))>1e-10 or
                np.linalg.norm(np.cross(xyz,column[ix]).sum(axis=0))>1e-10*max(1.,np.linalg.norm(xyz))):
            raise ValueError('mode contains rigid translation or infinitesimal rotation')
    if np.linalg.matrix_rank(modes.reshape(3*n,-1))!=modes.shape[-1]:
        raise ValueError('redundant modes')
    return modes,np.einsum('icm,ij,jcn->mn',modes,lap,modes)
