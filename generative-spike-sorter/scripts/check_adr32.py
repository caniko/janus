"""Check ADR-32 opened-panel score receipts. Never load recordings or authorize staging.

Use the manifest_sha256, cells and controls of two ownership reports (a metadata
projection suffices). Per cell retain reference_sha256 and scores for production,
lupin, mountainsort5 and kilosort4: reference, mapped_events, tp and sha256.
Keep controls.noise and controls.montague. Supply two official opened ingest
receipts separately, with reference_sha256 and sha256 in each official score.
Only an approved ADR-33 short_input_resolution for the official pin can
qualify. The previous diagnostic and defaults profiles cannot substitute.

--evidence is an attestation, not a signature: report_sha256 (ordered pair of
input file digests), candidate_diff_sha256, cpu_threads (per replay), metric
(the planning exit_bar.metric), tests {passed,failed,skipped,errors}, parity
{identity,hybrid,neighborhood,shared_transient} as [matched,total], and review
{model,effort,diff_sha256,verdict}. Missing evidence blocks the opened exit.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .kiasort_handoff import ingest_kiasort as ingest
else:
    from kiasort_handoff import ingest_kiasort as ingest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ingest.OPENED
LOCAL = ('production', 'lupin', 'mountainsort5', 'kilosort4')
PARITY = {'identity': 34, 'hybrid': 8, 'neighborhood': 14, 'shared_transient': 300}
NOISE = ({f'{seed}:noise' for seed in (505151, 544303, 583337, 622417, 661513)}
         | {f'{kind}:{seed}' for kind in ('white', 'common', 'transient') for seed in (0, 80917)})


def _read(path):
    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=ingest.unique, parse_float=Fraction,
                      parse_constant=Fraction), sha256(data).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value)


def _counts(row, name):
    if not isinstance(row, dict):
        raise ValueError(f'{name}: expected score object')
    ref, mapped, tp = row.get('reference'), row.get('mapped_events'), row.get('tp')
    if (any(type(x) is not int or x < 0 for x in (ref, mapped, tp)) or not ref
            or tp > min(ref, mapped)
            or any(k in row and (type(row[k]) is not int or row[k] != expected)
                   for k, expected in (('fp', mapped-tp), ('fn', ref-tp)))):
        raise ValueError(f'{name}: inconsistent primary counts')
    return 2*tp, ref+mapped


def compare(scores, identifiable, arms):
    """Use primary counts only. The wider same-mapping diagnostic never votes."""
    counts = {}
    for key, rows in scores.items():
        counts[key] = {arm: _counts(rows[arm], f'{key}/{arm}') for arm in arms}
        if len({rows[arm]['reference'] for arm in arms}) != 1:
            raise ValueError(f'{key}: different reference counts')
    f1 = {k: {arm: Fraction(*pair) for arm, pair in row.items()} for k, row in counts.items()}
    blockers = []
    pooled = {}
    for name, keys in [('all', scores), ('identifiable', identifiable)]:
        pool = {arm: Fraction(sum(counts[k][arm][0] for k in keys),
                              sum(counts[k][arm][1] for k in keys)) for arm in arms}
        pooled[name] = {arm: str(x) for arm, x in pool.items()}
        for arm in arms[1:]:
            if pool['production'] <= pool[arm]:
                blockers.append(f'pooled.{name}.{arm}')
    means = {arm: sum(f1[k][arm] for k in identifiable) / len(identifiable) for arm in arms}
    floor = max(Fraction(3, 4), max(means[a] for a in arms[1:]) + Fraction(1, 20))
    best = {k: max(row[a] for a in arms[1:]) for k, row in f1.items()}
    deficit = {k: x - f1[k]['production'] for k, x in best.items()}
    wins = [k for k in identifiable if deficit[k] <= Fraction(3, 100)]
    catastrophes = [k for k in scores if best[k] >= Fraction(1, 2) and deficit[k] >= Fraction(1, 5)]
    if means['production'] < floor:
        blockers.append('identifiable_mean')
    if 3*len(wins) < 2*len(identifiable):
        blockers.append('within_three')
    if catastrophes:
        blockers.append('catastrophes')
    return dict(pooled=pooled, means={a: str(x) for a, x in means.items()}, mean_floor=str(floor),
                within_three=wins, catastrophes=catastrophes, blockers=blockers)


def _official(receipts, policy, manifest, assets):
    if not receipts:
        return None
    ingest.require_approved(policy)
    keys = {asset['key'] for asset in assets}
    if len(receipts) != 2:
        raise ValueError('need two official replays')
    empty_digest = sha256(b'{}').hexdigest()
    replay_ids = []
    for run in receipts:
        if (not isinstance(run, dict) or run.get('mode') != 'opened'
                or run.get('manifest_sha256') != manifest or run.get('kiasort_commit') != policy['pin']
                or not _digest(run.get('trains_sha256')) or not _digest(run.get('archive_sha256'))
                or any(not isinstance(run.get(field), dict) or run[field].keys() != keys
                       for field in ('scores', 'receipts'))):
            raise ValueError('wrong official panel, revision or prediction digest')
        for asset in assets:
            key = asset['key']
            receipt = run['receipts'][key]
            ingest.verify_metadata(receipt, asset)
            score = run['scores'][key]
            _counts(score, f'{key}/kiasort')
            if score.get('reference_sha256') != ingest.REFERENCES[key][1]:
                raise ValueError(f'{key}: official reference digest mismatch')
            if not _digest(score.get('sha256')):
                raise ValueError(f'{key}: missing official prediction digest')
            empty = 'zero_units' in receipt or 'cropped_out_units' in receipt
            if (empty != (score['sha256'] == empty_digest)
                    or (empty and (score['mapped_events'] != 0 or score.get('mapping') is not None
                                   or any(type(score.get(k)) is not int or score[k] != 0
                                          for k in ('trains', 'events'))))
                    or score['mapped_events'] > receipt['writer']['spike_idx']):
                raise ValueError(f'{key}: official prediction and writer receipt disagree')
        replay_ids.append(ingest.replay_id(run['receipts']))
    first, second = receipts
    if (first['trains_sha256'] != second['trains_sha256'] or first['scores'] != second['scores']
            or any(first['receipts'][k].get(v) != second['receipts'][k].get(v)
                   for k in keys for v in (*ingest.VERSIONS, 'writer', 'zero_units', 'cropped_out_units'))):
        raise ValueError('different official replays')
    if replay_ids[0] == replay_ids[1] or first['archive_sha256'] == second['archive_sha256']:
        raise ValueError('need two fresh official replays')
    return first['scores']


def _controls(controls, blockers):
    noise = controls.get('noise', {})
    if noise.keys() != NOISE or any(type(r['production']) is not int or r['production'] != 0 for r in noise.values()):
        blockers.append('noise')
    for key in ('730217', '730219'):
        row = controls.get('montague', {}).get(key, {}).get('production', {})
        for field, floor in [('f1', Fraction(89, 100)), ('burst', Fraction(97, 100))]:
            value = row.get(field)
            if type(value) not in (int, Fraction) or not floor <= value <= 1:
                blockers.append(f'montague.{key}.{field}')


def _evidence(data, digests, metric, blockers):
    if not data:
        blockers.append('missing_evidence')
        return
    if (len(digests) != 2 or data['report_sha256'] != digests or data['metric'] != metric
            or data['cpu_threads'] != [1, 1] or any(type(n) is not int for n in data['cpu_threads'])):
        blockers.append('replay_protocol')
    tests = data['tests']
    if (type(tests['passed']) is not int or tests['passed'] < 162
            or any(type(tests[k]) is not int or tests[k] != 0 for k in ('failed', 'skipped', 'errors'))):
        blockers.append('tests')
    for name, count in PARITY.items():
        pair = data['parity'].get(name)
        if pair != [count, count] or any(type(n) is not int for n in pair):
            blockers.append(f'parity.{name}')
    review = data['review']
    if (not _digest(data['candidate_diff_sha256']) or review['diff_sha256'] != data['candidate_diff_sha256']
            or review['model'] != 'Gemini 4 Neon' or review['effort'] != 'high'
            or review['verdict'] != 'VERDICT: APPROVE'):
        blockers.append('literal_diff_review')


def check(reports, official, evidence):
    state, _ = _read(ROOT / 'planning/state.json')
    policy = state['pre_seal_v6']
    assets, manifest = _read(MANIFEST)
    keys = {asset['key'] for asset in assets}
    identifiable = policy['identifiable']
    if (len(keys) != 16 or len(assets) != 16 or keys != ingest.REFERENCES.keys()
            or [a['key'] for a in assets] != policy['opened_dev']
            or len(identifiable) != 11 or len(set(identifiable)) != 11
            or keys - set(identifiable) != set(policy['unidentifiable']) or len(policy['unidentifiable']) != 5):
        raise ValueError('inconsistent ADR-32 panel')
    replay = []
    digests = []
    for path in reports:
        report, digest = _read(path)
        digests.append(digest)
        if (not isinstance(report, dict) or report.get('manifest_sha256') != manifest
                or not isinstance(report.get('cells'), dict) or report['cells'].keys() != keys):
            raise ValueError('expected the fixed opened 16-recording manifest and all cells')
        signature = {}
        for key, cell in report['cells'].items():
            if not isinstance(cell, dict) or cell.get('reference_sha256') != ingest.REFERENCES[key][1]:
                raise ValueError(f'{key}: reference digest differs from the official panel')
            for arm in LOCAL:
                score = cell.get('scores', {}).get(arm)
                if not isinstance(score, dict) or not _digest(score.get('sha256')):
                    raise ValueError(f'{key}/{arm}: missing prediction digest')
                counts = _counts(score, f'{key}/{arm}')
                signature[key, arm] = (score['sha256'], score['reference'], counts)
        # JSON false compares equal to 0 in Python. Check the control types
        # independently so a malformed first run cannot borrow the second's pass.
        control_blockers = []
        _controls(report.get('controls', {}), control_blockers)
        replay.append((signature, report.get('controls'), control_blockers))
    if len(reports) == 2 and (reports[0].samefile(reports[1]) or replay[0] != replay[1]):
        raise ValueError('need two separate matching prediction replays')
    kiasort = _official([_read(p)[0] for p in official], state['release_policy']['kiasort'], manifest, assets)
    scores = {k: cell['scores'] for k, cell in report['cells'].items()}
    arms = LOCAL
    if kiasort is not None:
        if official[0].samefile(official[1]):
            raise ValueError('need two separate official replays')
        arms += ('kiasort',)
        for k in scores:
            scores[k]['kiasort'] = kiasort[k]
    result = compare(scores, identifiable, arms)
    blockers = result['blockers']
    if kiasort is None:
        blockers.append('official_kiasort')
    if len(replay) != 2:
        blockers.append('second_replay')
    blockers.extend(control_blockers)
    _evidence(_read(evidence)[0] if evidence else None, digests, policy['exit_bar']['metric'], blockers)
    result.update(opened_pass=not blockers, sealed_v6=policy['status'],
                  verified_independent=policy['verified_independent'], ship=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('report', type=Path)
    parser.add_argument('--repeat', type=Path)
    parser.add_argument('--kiasort', nargs=2, type=Path, default=[], metavar=('FIRST', 'SECOND'))
    parser.add_argument('--evidence', type=Path)
    args = parser.parse_args(argv)
    try:
        result = check([args.report, args.repeat] if args.repeat else [args.report], args.kiasort, args.evidence)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        parser.error(f'invalid ADR-32 receipt: {exc}')
    print(json.dumps(result, indent=2))
    return 0 if result['opened_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
