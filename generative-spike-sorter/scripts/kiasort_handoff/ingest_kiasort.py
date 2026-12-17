"""Verify official exports. Sealed mode stages predictions only; it cannot score."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .export_kiasort import writer_rows
else:
    from export_kiasort import writer_rows

ROOT = Path(__file__).resolve().parents[2]
OPENED = Path(__file__).with_name('opened_16_manifest.json')
PIN = '5df7aa089a72d5d83049d316ee6ddaca516893e9'
PROFILE = 'adr33_30_chunks'
CHUNKS = 30
MIN_RELEASE = '2024b'
VERSIONS = ('matlab_version', 'umap_version', 'python_version')
RECEIPT_FIELDS = {'key', 'source_sha256', 'xyz_sha256', 'sample_rate_hz', 'kiasort_commit',
                  'kiasort_git_sha', 'profile', 'overrides', 'reference_access', 'wall_seconds',
                  'writer', 'replay_id', *VERSIONS}
ARCHIVE_FIELDS = RECEIPT_FIELDS | {'trains'}
EMPTY_SHA256 = sha256(b'').hexdigest()
QUALIFICATION = ROOT.parent / '.work/qualification'
# Local-only bindings, never sent to MATLAB. Hash contiguous 15 kHz tick arrays.
REFERENCES = {
    'm108': ('2026-12-14-bio-v3', '44f401c5acab6f5e923ec2b0a62a3e8b75a237cbd3f07c118fa94a7c68af4864'),
    'm57': ('2026-12-14-bio-v3', 'e88b434e509a9a1362d315efe3d3c4424607ca07add252edf4933f2c005a7dff'),
    'm14': ('2026-12-14-bio-v3', 'edc2112b836e6d1402d098f1fe21dfae23ab831635a062a96be33922f14c99c9'),
    'm113': ('2026-12-14-bio-v3', '178feeea25828ee7e1817340305de37ea4509275993c41a7c144e75a10663ff0'),
    'm139': ('2026-12-14-bio-v3', '01d5f62ec8edc128802be63b5ae84730321bc4a64ec7001f6892cbd94de0d727'),
    'm15': ('2026-12-14-recall-v4', '6cababd86f940c972c8a1f44d18e6ab46c8bd831853a16540513dd18884ddec5'),
    'm52': ('2026-12-14-recall-v4', '973d4cd3996570a39f06ee3c81c00fbb8b21997c2fae8e2b38033805c3cfeba1'),
    'boyden419': ('2026-12-14-recall-v4', '353f1938987b25312facadd5f0de31430b91172d54ed6974307785388cae9c14'),
    'kampff9': ('2026-12-15-autopsy-v4', 'e0a7ef84d3e10618a066e07eba6f5a0c654815873e8988641bc93ee7f50f6e49'),
    'kampff14': ('2026-12-15-autopsy-v4', 'c8bbae1f41b0c51c580a4035c00e60b98f2f083f7e3ef73add3af80db62d2619'),
    'boyden509': ('2026-12-15-autopsy-v4', '63a8688167c249613ba44a7c598835af000248a72419121b45a28e8e74538f86'),
    'boyden513': ('2026-12-15-autopsy-v4', 'f502296f220f622741283c13e3c84dda3ff1535f2985cf4fbbcb3caaf096b2f2'),
    'boyden915': ('2026-12-15-janus-v6', 'bf8d5911e2da4c7a118ba73a26bb63244aa312ef22b5f01681aa5ad4addffacf'),
    'boyden1103': ('2026-12-15-janus-v6', '0551089abbdf6b1a58f522717507463fe1d4d3ff5e5a8563caac30dac3cd2f04'),
    'boyden531': ('2026-12-15-janus-v6', '8e52cfd0459a6be711317f29b584465d37d19e6e81e924b534f405cafa35c9d2'),
    'boyden624': ('2026-12-15-janus-v6', '183321c43417db8cd694f98cdc4542b9e57e7237080d8355f9a4ddd221d62bf9'),
}


def reference(key, root=QUALIFICATION):
    import numpy as np
    folder, digest = REFERENCES[key]
    ticks = np.load(root / folder / f'{key}-opened.npy', allow_pickle=False)
    if sha256(ticks).hexdigest() != digest:
        raise ValueError(f'{key}: changed reference')
    return ticks


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON field')
    return result


def _read_index(path):
    # Bind the receipt to the exact bytes that were parsed, not a second read.
    data = path.read_bytes()
    rows = json.loads(data, object_pairs_hook=unique)
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected nonempty JSON array')
    if any(not isinstance(row, dict) or not isinstance(row.get('key'), str)
           or not row['key'].strip() for row in rows):
        raise ValueError('expected recording objects with nonempty keys')
    return unique([(row['key'], row) for row in rows]), sha256(data).hexdigest()


def indexed(path):
    return _read_index(path)[0]


def require_approved(policy):
    """ADR-33 covers only the fixed opened panel, including its ADR-32 replay check."""
    registration = policy.get('short_input_resolution')
    expected = dict(decision='ADR-33', status='approved', pin=PIN, profile=PROFILE,
                    numSampleChunks=CHUNKS, minimum_matlab='R' + MIN_RELEASE,
                    upstream_issue='https://github.com/banaiek/KIASORT/issues/3')
    if (policy['pin'] != PIN or registration != expected or type(registration['numSampleChunks']) is not int):
        raise ValueError('no approved ADR-33 short-input resolution registered for this pin')


def _approved_sealed_manifest(policy, panel):
    """Return the manifest digest authorized for this v6 protocol, never by ADR-33."""
    if panel.get('status') != 'UNFROZEN':
        raise ValueError('sealed v6 is frozen unless explicitly UNFROZEN')
    approval = policy.get('sealed_authorization')
    panel_id = panel.get('panel_id')
    protocol = panel.get('protocol_sha256')
    if (not isinstance(approval, dict) or approval.get('status') != 'approved'
            or not isinstance(approval.get('decision'), str)
            or not re.fullmatch(r'ADR-[1-9][0-9]*', approval['decision'])
            or approval['decision'] == 'ADR-33'
            or policy.get('pin') != PIN or approval.get('pin') != PIN
            or approval.get('profile') != PROFILE
            or not isinstance(panel_id, str) or not panel_id.strip() or approval.get('panel_id') != panel_id
            or not isinstance(protocol, str) or not re.fullmatch('[a-f0-9]{64}', protocol)
            or approval.get('protocol_sha256') != protocol):
        raise ValueError('explicit sealed-panel KIASORT approval required; ADR-33 is opened-only')
    return approval.get('manifest_sha256')


def _canonical_sha256(value):
    return isinstance(value, str) and bool(re.fullmatch('[a-f0-9]{64}', value))


def _supported_matlab(version):
    match = re.fullmatch(r'\d+(?:\.\d+)+ \(R(\d{4}[ab])\)(?: Update \d+)?', version)
    return match and match[1] >= MIN_RELEASE


def replay_id(rows):
    ids = {row['replay_id'] for row in rows.values()}
    if len(ids) != 1:
        raise ValueError('mixed replay IDs')
    return ids.pop()


def verify_metadata(row, asset, *, archive=False):
    """Validate the official receipt independently of its exported trains."""
    key = asset['key']
    overrides = dict(numChannels=asset['channels'], samplingFrequency=30000, dataType='int16',
                     useGPU=False, parallelProcessing=False, umapSeed=0, numSampleChunks=CHUNKS)
    if not isinstance(row, dict):
        raise ValueError(f'{key}: expected official receipt object')
    fields = ARCHIVE_FIELDS if archive else RECEIPT_FIELDS
    if 'zero_units' in row:
        fields = fields | {'zero_units'}
    elif not archive and 'cropped_out_units' in row:
        if type(row['cropped_out_units']) is not int or row['cropped_out_units'] <= 0:
            raise ValueError(f'{key}: expected a positive count of cropped units')
        fields = fields | {'cropped_out_units'}
    if row.keys() != fields:
        raise ValueError(f'{key}: expected official receipt fields')
    wall = row['wall_seconds']
    if (row['key'] != key
            or not _canonical_sha256(asset.get('source_sha256'))
            or not _canonical_sha256(asset.get('xyz_sha256'))
            or row['source_sha256'] != asset['source_sha256']
            or row['xyz_sha256'] != asset['xyz_sha256'] or asset['slice'] != [0, 900000]
            or type(row['sample_rate_hz']) is not int or row['sample_rate_hz'] != 30000
            or asset['sample_rate_hz'] != 30000
            or row['kiasort_commit'] != PIN or row['kiasort_git_sha'] != PIN
            or row['profile'] != PROFILE or row['overrides'] != overrides
            or not isinstance(row['replay_id'], str)
            or not re.fullmatch(r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}', row['replay_id'])
            or any(type(row['overrides'][k]) is not type(v) for k, v in overrides.items())
            or row['reference_access'] is not False or type(wall) not in (int, float, Fraction)
            or not math.isfinite(wall) or wall <= 0
            or any(not isinstance(row[k], str) or not row[k].strip() for k in VERSIONS)
            or not _supported_matlab(row['matlab_version'])):
        raise ValueError(f'{key}: nonqualifying receipt')
    count = writer_rows(row)
    if 'zero_units' not in row:
        if not count or row.get('cropped_out_units', 0) > count:
            raise ValueError(f'{key}: predictions contradict writer counts')
        return
    proof = row['zero_units']
    if not isinstance(proof, dict) or type(proof.get('rows')) is not int or proof['rows'] != count:
        raise ValueError(f'{key}: invalid zero-unit count')
    if proof == {'kind': 'writer_empty', 'rows': 0}:
        return
    hashes = ('spike_idx_sha256', 'unifiedLabels_sha256')
    if (proof.keys() != {'kind', 'rows', *hashes} or proof['kind'] != 'hdf5'
            or any(not isinstance(proof[k], str) or not re.fullmatch('[a-f0-9]{64}', proof[k])
                   or (proof[k] == EMPTY_SHA256) != (count == 0) for k in hashes)):
        raise ValueError(f'{key}: invalid zero-unit evidence')


def verify(row, asset):
    verify_metadata(row, asset, archive=True)
    key = asset['key']
    if not isinstance(row['trains'], dict):
        raise ValueError(f'{key}: expected trains object')
    # Test the raw output, not trains remaining after the scoring crop.
    if (not row['trains']) != ('zero_units' in row):
        raise ValueError(f'{key}: zero-unit evidence must accompany exactly an empty export')
    trains = {}
    for unit, samples in row['trains'].items():
        if (not re.fullmatch(r'u(?:0|[1-9][0-9]*)', unit) or not isinstance(samples, list) or not samples
                or any(type(t) is not int or not 0 <= t < 900000 for t in samples)
                or any(a >= b for a, b in zip(samples, samples[1:]))):
            raise ValueError(f'{key}/{unit}: expected strictly increasing zero-based samples')
        ticks = [t/2 for t in samples if 300 <= t < 899700]
        if ticks:
            trains[unit] = ticks
    if sum(map(len, row['trains'].values())) > row['writer']['spike_idx']:
        raise ValueError(f'{key}: more predictions than writer rows')
    return trains


def ingest(args):
    opened, manifest_digest = _read_index(OPENED)
    state = json.loads((ROOT / 'planning/state.json').read_bytes(), object_pairs_hook=unique)
    policy = state['release_policy']['kiasort']
    if args.mode == 'sealed':
        approved_digest = _approved_sealed_manifest(policy, state['pre_seal_v6'])
        if not args.manifest or not args.out:
            raise ValueError('sealed mode requires separate --manifest and new --out')
        assets, manifest_digest = _read_index(args.manifest)
        if manifest_digest != approved_digest:
            raise ValueError('sealed manifest does not match KIASORT approval')
        for record in (*opened.values(), *assets.values()):
            if not _canonical_sha256(record.get('source_sha256')) or not _canonical_sha256(record.get('xyz_sha256')):
                raise ValueError('expected canonical lowercase SHA-256 digests in manifest')
        seen = {a['source_sha256'] for a in opened.values()}
        if opened.keys() & assets.keys() or any(a['source_sha256'] in seen for a in assets.values()):
            raise ValueError('opened asset in sealed manifest')
    else:
        if args.manifest or opened.keys() != REFERENCES.keys():
            raise ValueError('opened mode requires the fixed 16-recording manifest')
        require_approved(policy)
        assets = opened
    rows, archive_digest = _read_index(args.archive)
    if rows.keys() != assets.keys():
        raise ValueError('missing or extra recordings')
    predictions = {k: verify(rows[k], a) for k, a in assets.items()}
    replay_id(rows)
    digest = sha256(json.dumps({k: r['trains'] for k, r in rows.items()}, sort_keys=True).encode()).hexdigest()
    result = dict(mode=args.mode, kiasort_commit=PIN, trains_sha256=digest,
                  archive_sha256=archive_digest, manifest_sha256=manifest_digest,
                  receipts={k: {n: v for n, v in r.items() if n != 'trains'} for k, r in rows.items()})
    for key, trains in predictions.items():
        if not trains and rows[key]['trains']:
            result['receipts'][key]['cropped_out_units'] = len(rows[key]['trains'])
    if args.mode == 'sealed':
        result['ticks_15khz'] = predictions
    else:
        sys.path.insert(0, str(ROOT / 'scripts'))
        sys.path.insert(0, str(ROOT / 'src'))
        from paired_v5 import metrics  # autopsy_v4.score, including same-map 0.5 ms
        result['scores'] = {k: dict(metrics(reference(k), ts), reference_sha256=REFERENCES[k][1])
                            for k, ts in predictions.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--mode', choices=['opened', 'sealed'], default='opened')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    try:
        result = ingest(args)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(f'invalid KIASORT handoff: {exc}')
    path = args.out or ROOT / 'verification/opened_kiasort_v6.json'
    with path.open('x', encoding='utf-8') as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    print(path, result['trains_sha256'])


if __name__ == '__main__':
    main()
