"""One-segment Phy view. Row indices are a projection, never canonical event time."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from .contracts import parse,payload


def _hash(path):
    with path.open('rb') as f:
        h = sha256()
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
        return h.hexdigest()


def export_phy(directory,block,bank,events,alternatives,positions_um):
    """Export calibrated float32 µV traces, unwhitened templates and precise sidecars."""
    path = Path(directory)
    clock = block.clock
    d = len(block.channel_ids)
    if (block.start or block.stop!=clock.length or clock.rate_hz is None or not block.valid.all()
            or block.operator_id!='measured_uv' or positions_um.shape!=(d,2) or not np.isfinite(positions_um).all()):
        raise ValueError('one measured regular valid segment and documented positions required')
    keys = sorted(bank)
    units = [bank[k][0] for k in keys]
    if not keys or any(u.key!=k or u.support_channel_ids!=block.channel_ids for u,k in zip(units,keys)):
        raise ValueError('template keys or contact order mismatch')
    rows = sorted(events,key=lambda e:(e.sample_index,e.fractional_offset,e.event_id))
    native = payload(units,rows)
    parse(native,(clock,),dict(zip(block.channel_ids,block.group_ids)))
    lookup = {k:i for i,k in enumerate(keys)}
    ids = np.array([lookup[e.key] for e in rows],dtype='<i4')
    if set(ids)!=set(range(len(keys))):
        raise ValueError('export only active templates')
    c = np.stack([bank[k][1] for k in keys])
    if c.ndim!=3 or c.shape[2]!=d or not np.isfinite(c).all():
        raise ValueError('invalid common coefficient grid')
    a = np.pad(c,((0,0),(1,1),(0,0)))
    templates = ((a[:,:-2]+4*c+a[:,2:])/6)*np.array([u.baseline_amplitude_uv for u in units])[:,None,None]
    flat = templates.reshape(len(keys),-1)
    flat = flat/np.linalg.norm(flat,axis=1,keepdims=True)
    arrays = dict(spike_times=np.array([e.sample_index for e in rows],dtype='<i8'),spike_clusters=ids,
                  spike_templates=ids,amplitudes=np.array([e.amplitude_rel for e in rows],dtype='<f4'),
                  templates=templates.astype('<f4'),channel_map=np.arange(d,dtype='<i4'),
                  channel_positions=positions_um.astype('<f4'),whitening_mat=np.eye(d,dtype='<f4'),
                  whitening_mat_inv=np.eye(d,dtype='<f4'),similar_templates=(flat @ flat.T).astype('<f4'))
    if any(not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError('unrepresentable arrays')
    native.update(alternatives=alternatives,channels=block.channel_ids,rate_hz=clock.rate_hz,
                  segment_id=clock.segment_id,clock_id=clock.clock_id,origin_s=clock.origin_s)
    data = json.dumps(native,allow_nan=False,sort_keys=True)
    path.mkdir()
    (path/'native.json').write_text(data)
    (path/'params.py').write_text(f"dat_path = 'traces.dat'\nn_channels_dat = {d}\ndtype = 'float32'\noffset = 0\nsample_rate = {float(clock.rate_hz)}\nhp_filtered = False\n")
    block.voltage().astype('<f4').tofile(path/'traces.dat')
    for name,value in arrays.items():
        np.save(path/(name+'.npy'),value,allow_pickle=False)
    seal = {p.name:_hash(p) for p in sorted(path.iterdir()) if p.name!='spike_clusters.npy'}
    (path/'source.json').write_text(json.dumps(seal,sort_keys=True))
    return _hash(path/'source.json')


def _check(document,sc,sealed):
    for step in (document if isinstance(document,list) else [document]):
        if (set(step)-{'format_version','unit_ids','manual_labels','label_definitions','merges','splits','removed'}
                or step.get('format_version')!='2'):
            raise ValueError('unsupported history, notes or rescue edit')
        for name,allowed in [('merges',{'unit_ids','new_unit_id'}),('splits',{'unit_id','mode','indices','labels','new_unit_ids'}),
                             ('manual_labels',{'unit_id','labels'})]:
            if any(set(row)-allowed for row in step.get(name,[])):
                raise ValueError('unsupported operation fields')
        if sealed and any(step.get(k) for k in ('merges','splits','removed')):
            raise ValueError('sealed assignments cannot replay structural edits')
        sc.validate_curation_dict(step)


def import_phy(directory,source_hash,*,sealed,document=None):
    """Apply the same SI operations to native ordinals and integer samples.

    Ordinals preserve the exported tie order even after merge then split. Reject
    any discrepancy in trains or stale template/row identity before publishing.
    """
    import spikeinterface as si
    import spikeinterface.curation as sc
    if si.__version__!='0.106.0':
        raise ValueError('curation implementation not qualified')
    path = Path(directory)
    if _hash(path/'source.json')!=source_hash:
        raise ValueError('source version mismatch')
    for name,h in json.loads((path/'source.json').read_text()).items():
        if _hash(path/name)!=h:
            raise ValueError('source rows or template version changed')
    native = json.loads((path/'native.json').read_text())
    times,original,assign = [np.load(path/(name+'.npy'),allow_pickle=False).reshape(-1)
                             for name in ('spike_times','spike_templates','spike_clusters')]
    if assign.dtype.kind not in 'iu' or assign.shape!=times.shape or np.any(assign<0):
        raise ValueError('invalid edited assignments')
    if not sealed and not np.array_equal(assign,original):
        raise ValueError('standalone history requires untouched assignments')
    if document is None:
        document = json.loads((path/'curation.json').read_text())
    _check(document,sc,sealed)
    # A sealed Sorrel history can still label emptied merge sources. Pass
    # the explicit domain to SI without manufacturing spikes for those IDs.
    initial = document[0] if isinstance(document,list) else document
    domain = initial['unit_ids']
    if (not set(assign)<=set(domain) or any(type(k)!=int or k<0 for k in domain)
            or (not sealed and set(assign)!=set(domain))):
        raise ValueError('curation ID domain mismatch')
    def apply(samples):
        sorting = si.NumpySorting.from_samples_and_labels(samples,assign,native['rate_hz'],unit_ids=np.array(domain))
        return sc.apply_curation(sorting,document,censor_ms=None)
    actual = apply(times)
    ordered = apply(np.arange(len(times)))
    mapping = [None]*len(times)
    summaries = {}
    for key in ordered.unit_ids:
        indices = ordered.get_unit_spike_train(key)
        if not len(indices):
            continue
        if not np.array_equal(times[indices],actual.get_unit_spike_train(key)):
            raise ValueError('curation order does not match native rows')
        for i in indices:
            if mapping[i] is not None:
                raise ValueError('duplicated split index')
            mapping[i] = int(key)
        precise = [native['events'][i]['time_seconds'] for i in indices]
        summaries[str(key)] = dict(count=len(precise),sub_ms_isi=int((np.diff(precise)<.001).sum()),
                                   parents=sorted(set(map(int,original[indices]))))
    return dict(source_hash=source_hash,mode='sealed' if sealed else 'standalone',history=document,
                assignments=[dict(event_id=e['event_id'],cluster=k) for e,k in zip(native['events'],mapping,strict=True)],
                units=summaries,empty_unit_ids=[int(k) for k in ordered.unit_ids if str(k) not in summaries],native=native)
