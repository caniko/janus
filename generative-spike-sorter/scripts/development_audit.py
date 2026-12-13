"""Development only. No paired annotations are passed to discovery or noise fitting."""
from dataclasses import replace
import json
import h5py
import numpy as np
import torch

from frozen_comparison import paired_voltage, TARGET
from real_qualification import dandi, gin, spike_band
from gensort.inference import discover
from gensort.inference.explicit import background
from gensort.objective import fit_noise


def alignment():
    b = paired_voltage()
    fs = b.clock.rate_hz
    with h5py.File(TARGET) as f:
        raw = f['acquisition/ElectricalSeries']
        start = float(raw['starting_time'][()])
        rate = float(raw['starting_time'].attrs['rate'])
        times = f['units/spike_times'][:]
    pos = (times-b.clock.origin_s)*fs-b.start
    y = b.raw/(np.median(abs(b.raw),axis=0)/.67448975)
    center = round(fs*.020)
    rows = np.rint(pos).astype(int)[:,None]+np.arange(-center,center+1)
    control = round(fs*.040)
    if rows.min()<0 or rows.max()+control>=len(y):
        raise ValueError('incomplete STA support')

    def summary(windows):
        sta = windows.mean(axis=0)
        peak = np.argmax(abs(sta),axis=0)
        return dict(n=len(windows),peak_lag_us=((peak-center)*1e6/fs).tolist(),
                    peak_robust_sd=abs(sta).max(axis=0).tolist(),
                    above_5sd=int((abs(windows[:,center-3:center+4]).max(axis=(1,2))>=5).sum()))

    signal = y[rows]
    return dict(raw_origin=start,raw_rate=rate,analysis_rate=fs,analysis_first_index=b.start,
                first_last_s=[float(times.min()),float(times.max())],
                maximum_grid_error_raw_samples=float(abs((times-start)*rate-np.rint((times-start)*rate)).max()),
                signal=summary(signal),halves=[summary(piece) for piece in np.array_split(signal,2)],
                shifted_control_40ms=summary(y[rows+control]),
                note='STA in robust channel SD within +/-20 ms. Count uses absolute voltage within +/-0.2 ms, not innovation triggers. No timestamp correction.')


def noise_audit(source, *, rotated=False):
    # Split acquisition first: neither zero-phase filtering nor AR history crosses partitions.
    n = int(3*source.clock.rate_hz)
    if len(source.raw)<2*n:
        raise ValueError('requires six seconds of contiguous development voltage')
    def band(start):
        sl = slice(start,start+n)
        return spike_band(replace(source,start=source.start+start,raw=source.raw[sl],valid=source.valid[sl]))
    train,held = band(0),band(n)
    clean = np.ones(len(train.raw),bool)
    for group in dict.fromkeys(train.group_ids):
        ix = [i for i,g in enumerate(train.group_ids) if g==group]
        local = replace(train,raw=train.raw[:,ix],valid=train.valid[:,ix],group_ids=(group,)*len(ix),
                        channel_ids=tuple(train.channel_ids[i] for i in ix),gain_uv=(1.,)*len(ix),offset_uv=(0.,)*len(ix))
        clean &= background(train,discover(local,align_extrema=True).candidates)
    report = {}
    y = torch.from_numpy(held.raw)
    models = [(order,order,None) for order in (0,1,2,4,8)]
    if rotated:
        # Dense cross-lag maps Q.T diag(phi_j) Q. Orthogonal Q preserves
        # likelihood volume; train and orient eigenvectors before seeing held data.
        x = train.raw[clean]
        q = np.linalg.eigh(x.T@x)[1].T
        q *= np.sign(q[np.arange(len(q)),abs(q).argmax(axis=1)])[:,None]
        models = [(str(i),i,None) for i in (4,8)]+[('rotated8',8,q)]
    for key,order,coordinates in models:
        model,nrows = fit_noise(train.raw,train.valid,clean,order=order,coordinates=coordinates)
        obj = model.condition(held.valid)
        diag = obj.diagnostics(y)
        corr = np.array(diag['lag_moments_normalized'])
        off = ~np.eye(len(held.channel_ids),dtype=bool)
        report[key] = dict(rows=nrows,nll_per_scalar=float((obj.normalization+.5*next(obj.whiten(y)).square().sum())/obj.scored),
                             max_temporal=float(abs(corr[1:,~off]).max()),max_cross_lag=float(abs(corr[1:,off]).max()),
                             max_spatial=float(abs(corr[0,off]).max()),variance=diag['variance'],psd_bands=diag['psd_bands'],
                             status=diag['status'])
    return dict(segment=train.clock.segment_id,rate=train.clock.rate_hz,held_start_s=held.clock.seconds(held.start),
                held_voltage_rms_uv=np.sqrt(np.mean(held.raw**2,axis=0)).tolist(),orders=report)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = dict(gin=noise_audit(list(gin())[-1]),montague=noise_audit(dandi()),m26=alignment())
    print(json.dumps(out,allow_nan=False))
