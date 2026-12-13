"""Retrospective train correspondence only. No inputs from here return to fitting."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from candidate_trace import coverage_count


def compare(key,first,second):
    data = Path(first).read_bytes()
    if data!=Path(second).read_bytes():
        raise ValueError('mixing predictions differ between processes')
    audit = json.loads(data)
    results = json.loads(Path('verification/paired_range_result.json').read_text())['measurement'][key]
    raw = Path(f'runs/{key}-range-1.json').read_bytes()
    if sha256(raw).hexdigest()!=results['seal']:
        raise ValueError('original prediction seal mismatch')
    original = json.loads(raw)
    if original['key']!=key or len(audit['windows'])!=3:
        raise ValueError('wrong recording or window count')
    intervals = [(round(w['start']*15000),w['frames']) for w in audit['windows']]
    if intervals!=[(150,149700),(150150,149700),(300150,149700)]:
        raise ValueError('unexpected analysis grid')
    candidates = {}
    for group in audit['groups']:
        for uid,row in group['units'].items():
            positions = row.pop('positions')
            if not uid.startswith(key+'-0:') or len(positions)!=3 or list(map(len,positions))!=row['events']:
                raise ValueError('wrong train or position count')
            candidates[uid] = positions
    links = {}
    for arm in ('innovation','overlap'):
        # Prior count-max reference mapping is used only to name the train
        # of interest. Match against every new train, not a chosen unit ID.
        uid, = results[arm]['scores']['mapping'].values()
        original_times = original['trace'][arm]['stages']['final'][uid]
        scores = {}
        for other,positions in candidates.items():
            windows = []
            for i,(start,n) in enumerate(intervals):
                times = [t for t in original_times if start<=t<start+n]
                new = [t+start-150 for t in positions[i]]
                hits = coverage_count(times,new,3.)
                windows.append(dict(original=len(times),new=len(new),matches=hits))
            hits = sum(w['matches'] for w in windows[1:])
            union = sum(w['original']+w['new'] for w in windows[1:])-hits
            scores[other] = dict(windows=windows,held_jaccard=hits/union if union else None)
        best = min(scores,key=lambda k:(-(scores[k]['held_jaccard'] or 0.),k)) if scores else None
        if best and not scores[best]['held_jaccard']:
            best = None
        links[arm] = dict(original=uid,best=best,scores=scores)
    return dict(audit=audit,sha256=sha256(data).hexdigest(),original_sha256=results['seal'],links=links)


if __name__=='__main__':
    print(json.dumps(compare(*sys.argv[1:]),allow_nan=False))
