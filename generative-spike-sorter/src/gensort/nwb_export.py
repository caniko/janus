"""Point estimates in NWB Units, lossless versioned records in processing/gensort."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import tempfile
import numpy as np

from .contracts import parse,payload


def _rows(module,name,records):
    from hdmf.common import DynamicTable
    if not records:
        return
    table = DynamicTable(name=name,description='gensort schema-v2 records, UTF-8 JSON per row')
    module.add(table)
    table.add_column(name='schema_version',description='Native schema')
    table.add_column(name='record_json',description='Original native record, no probability conversion')
    for r in records:
        table.add_row(schema_version=2,record_json=json.dumps(r,sort_keys=True,allow_nan=False))


def _intervals(block,cols):
    c = block.clock
    valid = block.valid[:,cols].all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False,valid,False]))
    for lo,hi in edges.reshape(-1,2):
        start = c.seconds(int(lo))
        if hi<c.length:
            end = c.seconds(int(hi))
        elif c.rate_hz:
            end = c.origin_s+c.length/c.rate_hz
        else:
            end = float(np.nextafter(c.seconds(c.length-1),np.inf))
        yield start,end


def export_nwb(path,*,identifier,reference,blocks,units,events,sources,alternatives=(),unresolved=()):
    """One common source-clock reference, nonoverlapping whole continuous segments.

    Calibrated measured data is stored as µV floats with conversion 1e-6 to V.
    No cross-clock alignment or electrode coordinate inference is performed.
    """
    from pynwb import NWBFile,NWBHDF5IO,validate
    from pynwb.ecephys import ElectricalSeries
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if (not blocks or reference.utcoffset() is None or not sources or
            any(not s['locator'] or not re.fullmatch('[a-f0-9]{64}',s['sha256']) for s in sources)):
        raise ValueError('timestamp reference, complete segments and source hashes required')
    first = blocks[0]
    channels = first.channel_ids
    groups = dict(zip(channels,first.group_ids))
    units,events = parse(payload(units,events),tuple(b.clock for b in blocks),groups)
    file = NWBFile('Measured voltage and conditional point estimates',identifier,reference,timestamps_reference_time=reference)
    module = file.create_processing_module('gensort','Versioned native records including unresolved hypotheses')
    device = file.create_device('acquisition')
    electrodes = {g:file.create_electrode_group(g,'Acquisition group','unknown',device) for g in dict.fromkeys(first.group_ids)}
    file.add_electrode_column(name='source_channel_id',description='Native channel ID')
    for i,k in enumerate(channels):
        file.add_electrode(id=i,location='unknown',group=electrodes[groups[k]],source_channel_id=k)
    segments,exclusions = [],[]
    end = -np.inf
    for i,b in enumerate(blocks):
        c = b.clock
        if (b.start or b.stop!=c.length or b.channel_ids!=channels or b.group_ids!=first.group_ids or
                c.clock_id!=first.clock.clock_id or c.seconds(0)<end or b.operator_id!='measured_uv'):
            raise ValueError('unaligned, incomplete or overlapping segments')
        end = c.origin_s+c.length/c.rate_hz if c.rate_hz else np.nextafter(c.seconds(c.length-1),np.inf)
        timing = dict(starting_time=float(c.origin_s),rate=float(c.rate_hz)) if c.rate_hz else dict(timestamps=c.timestamps)
        name = f'voltage_{i}'
        region = file.create_electrode_table_region(region=list(range(len(channels))),description='Native acquisition order')
        file.add_acquisition(ElectricalSeries(name=name,data=b.voltage(),electrodes=region,conversion=1e-6,**timing))
        segments.append(dict(series=name,clock_id=c.clock_id,segment_id=c.segment_id,gain_uv=b.gain_uv,offset_uv=b.offset_uv))
        for col,k in enumerate(channels):
            edges = np.flatnonzero(np.diff(np.r_[False,~b.valid[:,col],False]))
            for a,z in edges.reshape(-1,2):
                exclusions.append(dict(channel_id=k,segment_id=c.segment_id,start=int(a),stop=int(z)))
    if units:
        file.add_unit_column(name='source_unit_id',description='Stable native ID; versions in processing/gensort')
    for i,k in enumerate(sorted({u.unit_id for u in units})):
        support = {x for u in units if u.unit_id==k for x in u.support_channel_ids}
        cols = [j for j,x in enumerate(channels) if x in support]
        intervals = [pair for b in blocks for pair in _intervals(b,cols)]
        times = sorted(e.time_seconds for e in events if e.unit_id==k)
        if not intervals or any(not any(a<=t<z for a,z in intervals) for t in times):
            raise ValueError('point estimate outside observed support')
        file.add_unit(id=i,source_unit_id=k,spike_times=np.asarray(times,float),obs_intervals=np.asarray(intervals))
    for name,rows in [('sources',sources),('segments',segments),('exclusions',exclusions),
                      ('native_units',[asdict(u) for u in units]),('events',[asdict(e) for e in events]),
                      ('alternatives',alternatives),('unresolved',unresolved)]:
        _rows(module,name,rows)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp)/'sorting.nwb'
        with NWBHDF5IO(str(candidate),'w') as stream:
            stream.write(file)
        errors = validate(path=str(candidate))
        if errors:
            raise ValueError(errors)
        os.link(candidate,path)


def native_tables(file):
    module = file.processing['gensort']
    tables = {}
    for name in module.data_interfaces:
        table = module.get(name)
        if not np.all(table['schema_version'][:]==2):
            raise ValueError('unknown native schema')
        tables[name] = [json.loads(row) for row in table['record_json'][:]]
    return tables
