"""Development diagnostic, never a topology update or a source-count estimate."""
import numpy as np


def _axis(x):
    # Global least-squares two-bin cut on the dominant spatial contrast.
    z = x-x.mean(axis=0)
    axis = np.linalg.eigh(z.T@z)[1][:,-1]
    axis *= np.sign(axis[abs(axis).argmax()])
    s = np.sort(z@axis)
    n = np.arange(1,len(s))
    savings = len(s)*np.cumsum(s)[:-1]**2/(n*(len(s)-n))
    savings[s[1:]==s[:-1]] = -1.
    j = int(savings.argmax())
    return axis,float(x.mean(axis=0)@axis+.5*(s[j]+s[j+1]))


def _cosine(a,b):
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/norm) if norm else 0.


def _features(times, amplitude, witness, rate):
    # A common gain must not define a second spatial footprint. Regress
    # sub-sample phase and recent firing history out of the proposed split.
    phase = times-np.floor(times+.5)
    isi = np.diff(times,prepend=-np.inf)*1000/rate
    design = np.column_stack((np.ones(len(times)),amplitude,amplitude*phase,
                              amplitude*phase**2,amplitude*(isi<=10)))
    direction = witness/np.maximum(np.linalg.norm(witness,axis=1,keepdims=True),1e-12)
    return design,direction,isi


def screen(windows,rate,*,continuous=False):
    """One fit window and two independent replications, each in acquisition order.

    Rows: local fractional samples, positive gains, witness spatial projections,
    response-only innovations flattened in time-major order. All detection,
    alignment and assignment must be blind to the response channels.
    With continuous=True, both models allow a linear response to the
    gain-scaled spatial direction. Test only the additional discrete step.
    """
    if len(windows)!=3 or not np.isfinite(rate) or rate<=0:
        raise ValueError('require train and two replication windows')
    report = dict(events=[len(w[0]) for w in windows],decision='insufficient_support')
    for t,a,x,y in windows:
        if (t.ndim!=1 or a.shape!=t.shape or x.ndim!=2 or y.ndim!=2 or len(x)!=len(t) or len(y)!=len(t)
                or x.shape[1]!=windows[0][2].shape[1] or y.shape[1]!=windows[0][3].shape[1]
                or not x.shape[1] or not y.shape[1] or not all(np.isfinite(v).all() for v in (t,a,x,y))
                or np.any(a<=0) or np.any(np.diff(t)<0)):
            raise ValueError('invalid train or snippet support')
    if len(windows[0][0])<40:
        return report
    d,x,_ = _features(*windows[0][:3],rate)
    nuisance = np.linalg.lstsq(d,x,rcond=None)[0]
    axis,cut = _axis(x-d@nuisance)
    folds = []
    report['windows'] = folds
    for i,(times,amp,witness,response) in enumerate(windows):
        design,features,isi = _features(times,amp,witness,rate)
        state = (features-design@nuisance)@axis>cut
        if continuous:
            # Scale the direction itself: multiplying the residual by gain
            # would introduce gain-squared nuisance terms into the predictor.
            design = np.column_stack((design,amp[:,None]*features))
        support = [int((state==s).sum()) for s in (False,True)]
        short = isi[1:]<1.
        fold = dict(support=support,sub_ms=int(short.sum()),
                    cross_state_sub_ms=int(np.sum(short & (state[1:]!=state[:-1]))),
                    burst_count=int(((isi>=2)&(isi<=10)).sum()))
        folds.append(fold)
        if min(support)<(20 if i==0 else 8):
            if i==0:
                return report
            continue
        delta = features[state].mean(0)-features[~state].mean(0)
        if i==0:
            z = np.column_stack((design,amp*state))
            direction = delta
            single = np.linalg.lstsq(design,response,rcond=None)[0]
            split = np.linalg.lstsq(z,response,rcond=None)[0]
            # Charge for the extra response vector and the spatial cut.
            report['complexity'] = float(.5*(response.shape[1]+len(axis)+1)*np.log(len(times)))
        base = response-design@single
        energy = float(.5*(base*base).sum())
        common = response-design@split[:-1]
        change = amp[:,None]*split[-1]
        row_gain = np.sum(change*(common-.5*change),axis=1)
        offset = energy-float(.5*(common*common).sum())
        improvement = float(offset+state@row_gain)
        fold.update(gain=improvement,witness_cosine=_cosine(direction,delta),
                    gain_vs_zero=float(.5*(response*response).sum()-energy+improvement),
                    best_shifted_gain=float(offset+max(np.roll(state,k)@row_gain for k in range(1,17))))
    if all('gain' in f for f in folds):
        repeat = all(f['gain']>max(0.,f['best_shifted_gain']) and f['witness_cosine']>0
                     and f['gain_vs_zero']>0 for f in folds[1:])
        report['decision'] = ('repeatable_contrast' if repeat and folds[0]['gain']>report['complexity']
                              else 'not_replicated')
    return report
