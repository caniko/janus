"""Exercise janus-refit/v1 across the process boundary, including stream framing."""
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time
import unittest

import numpy as np

from gensort.bundle import export_bundle, reconstruct_voltage
from scripts.generate_sorrel_fixture import RATE, make_fixture


ROOT = Path(__file__).resolve().parents[1]
CLI = ('gensort', 'refit-serve')
MODULE = ('gensort.refit_rpc',)
HEALTH = dict(protocol='janus-refit/v1', bundle_schema='janus-bundle/v1', single_thread_deterministic=True)
WINDOW = dict(segment_id=1, t_start=244, t_stop=255)
LIMIT = math.floor(.200 * RATE)
TIMEOUT = 30


class RefitRpcTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(dir=ROOT)
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        fits, (first, second) = make_fixture()
        cls.env = dict(os.environ, TMPDIR=str(cls.work))
        cls.env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT / 'src'), cls.env.get('PYTHONPATH'))))
        # Put the over-limit tick inside segment 0, independent of the segment-end check.
        pad = ((0, LIMIT + 1 - len(first.raw)), (0, 0))
        first = replace(first, clock=replace(first.clock, length=LIMIT + 1), raw=np.pad(first.raw, pad),
                        valid=np.pad(first.valid, pad, constant_values=True))
        cls.root = export_bundle(fits, (first, second), cls.work / 'bundle')
        columns = {p.stem: np.load(p) for p in (cls.root / 'events').glob('*.npy')}
        cls.left, cls.right = ({k: v[i].item() for k, v in columns.items()} for i in
                               np.flatnonzero((columns['segment_id'] == 1) & (columns['sample_index'] >= 248)))
        sources = json.loads((cls.root / 'event_ids.json').read_bytes())
        cls.last_id = max(e['event_id'] for e in sources)  # Includes alternative-only events.
        margin = len(fits[1].coefficients[0]) // 2 + 2
        cls.prediction, cls.residual = reconstruct_voltage(cls.root, 1, WINDOW['t_start'] - margin,
                                                          WINDOW['t_stop'] + margin)

    @contextmanager
    def server(self, entry, *args, **shutdown):
        # Relative paths keep sockaddr_un short even in a deeply nested checkout.
        path = self.work / ('cli' if entry == CLI else 'rpc')
        network = '--socket' in args
        cmd = [sys.executable, '-m', *entry, self.root, *args]
        if network:
            cmd.append(path.name)
        with TemporaryFile(dir=self.work) as log, subprocess.Popen(
                cmd, cwd=self.work, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log) as proc, ExitStack() as stack:
            try:
                if network:
                    client = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                    client.settimeout(TIMEOUT)
                    deadline = time.monotonic() + TIMEOUT
                    while True:
                        try:
                            client.connect(os.path.relpath(path))
                            break
                        except (FileNotFoundError, ConnectionRefusedError):
                            if proc.poll() is not None or time.monotonic() >= deadline:
                                raise
                            time.sleep(.02)
                    self.reader = client
                    self.writer = stack.enter_context(client.makefile('wb'))
                else:
                    self.reader = proc.stdout
                    self.writer = proc.stdin
                yield
                result = self.call('janus.shutdown', **shutdown)
                self.assertEqual(result, {'ok': True})
                self.assertIs(result['ok'], True)
                self.assertEqual(proc.wait(timeout=TIMEOUT), 0)
                self.assertEqual(proc.stdout.read(), b'')
                if network:
                    self.assertEqual(client.recv(1), b'')
                    self.assertFalse(path.exists())
            except Exception as exc:
                log.seek(0)
                exc.add_note(log.read().decode('utf-8', errors='replace'))
                raise
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=TIMEOUT)

    def exchange(self, line, request_id, error=None):
        self.writer.write(line + b'\n')
        self.writer.flush()
        # A buffered readline after select could still block forever on a partial line.
        deadline = time.monotonic() + TIMEOUT
        raw = bytearray()
        while b'\n' not in raw:
            ready, _, _ = select.select([self.reader], [], [], max(0, deadline - time.monotonic()))
            self.assertTrue(ready, 'no complete response while input remained open')
            chunk = os.read(self.reader.fileno(), 65536)
            self.assertTrue(chunk, 'EOF before complete response')
            raw.extend(chunk)
        self.assertEqual(raw.index(b'\n'), len(raw) - 1)
        reply = json.loads(raw.decode('utf-8'))
        self.assertEqual(reply['jsonrpc'], '2.0')
        self.assertEqual(reply['id'], request_id)
        self.assertIs(type(reply['id']), type(request_id))
        if error is None:
            self.assertNotIn('error', reply)
            return reply['result']
        self.assertNotIn('result', reply)
        self.assertEqual(reply['error']['code'], error)
        self.assertIsInstance(reply['error']['message'], str)
        self.assertTrue(reply['error']['message'])

    def call(self, method, request_id=1, error=None, **fields):
        request = dict(jsonrpc='2.0', id=request_id, method=method, **fields)
        return self.exchange(json.dumps(request, ensure_ascii=False, allow_nan=False).encode(), request_id, error)

    def refit(self, **options):
        return self.call('janus.refit_window', params=dict(WINDOW, **options))

    def test_transport_flags_are_mutually_exclusive(self):
        for entry in (CLI, MODULE):
            with self.subTest(entry=entry):
                cmd = [sys.executable, '-m', *entry, self.root, '--stdio', '--socket', 's']
                proc = subprocess.run(cmd, cwd=self.work, env=self.env, input=b'', capture_output=True,
                                      timeout=TIMEOUT)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertEqual(proc.stdout, b'')
                self.assertIn(b'--socket', proc.stderr)
                self.assertIn(b'--stdio', proc.stderr)

    def test_eof_does_not_execute_an_unterminated_frame(self):
        cmd = [sys.executable, '-m', *MODULE, self.root, '--stdio']
        proc = subprocess.run(cmd, cwd=self.work, env=self.env, capture_output=True, timeout=TIMEOUT,
                              input=b'{"jsonrpc":"2.0","id":9,"method":"janus.shutdown"}')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.count(b'\n'), 1)
        reply = json.loads(proc.stdout)
        self.assertIsNone(reply['id'])
        self.assertEqual(reply['error']['code'], -32700)

    def test_stdio_and_unix_socket_repeat_parity(self):
        reference = None
        for entry in (CLI, MODULE):
            for mode in ('--stdio', '--socket'):
                with self.subTest(entry=entry, mode=mode), self.server(entry, mode, params={}):
                    health = self.call('janus.health', request_id='épreuve', params={})
                    self.assertEqual(health, HEALTH)
                    self.assertIs(health['single_thread_deterministic'], True)
                    patch = self.refit()
                    self.assertEqual(self.call('janus.refit_window', request_id=2**53 + 1, params=WINDOW), patch)
                    if reference is None:
                        self.check_pair_patch(patch)
                        reference = patch
                    else:
                        self.assertEqual(patch, reference)
                    replay = self.refit(current_events=patch['new_events'], active_unit_idxs=[])
                    self.assertEqual(replay['residual_l2_before'], patch['residual_l2_after'])
                    self.assertEqual(replay['replaced_event_ids'], [])
                    self.assertEqual(replay['new_events'], [])
                    self.assertEqual(replay['alternatives'], [])

    def check_pair_patch(self, patch):
        self.assertIsInstance(patch['refit_id'], str)
        self.assertTrue(patch['refit_id'])
        payload = {k: patch[k] for k in ('replaced_event_ids', 'new_events', 'alternatives',
                                         'residual_l2_before', 'residual_l2_after')}
        raw = json.dumps(dict(WINDOW, **payload), sort_keys=True, separators=(',', ':'), allow_nan=False)
        self.assertEqual(patch['patch_sha256'], sha256(raw.encode()).hexdigest())
        for key in ('residual_l2_before', 'residual_l2_after'):
            self.assertIsInstance(patch[key], float)
            self.assertGreaterEqual(patch[key], 0.)
        self.assertAlmostEqual(patch['residual_l2_before'], np.linalg.norm(self.residual), places=11)
        self.assertEqual(patch['replaced_event_ids'], sorted([self.left['event_id'], self.right['event_id']]))
        events = patch['new_events']
        self.assertEqual([e['sample_index'] for e in events], [248, 251])
        ids = {e['event_id'] for e in events}
        self.assertEqual(len(ids), 2)
        self.assertGreater(min(ids), self.last_id)
        for e, original in zip(events, (self.left, self.right), strict=True):
            for field in ('segment_id', 'sample_index', 'unit_idx', 'template_version_idx', 'event_id'):
                self.assertIs(type(e[field]), int)
                if field != 'event_id':
                    self.assertEqual(e[field], original[field])
            self.assertTrue(-.5 <= e['fractional_offset'] < .5)
            self.assertGreater(e['amplitude_rel'], 0.)
        trials = patch['alternatives']
        self.assertEqual(set(min(trials, key=lambda a: a['score'])['seed_ids']), ids)
        for i, trial in enumerate(trials):
            self.assertEqual(trial['alt_idx'], i)
            self.assertIs(trial['replayable'], True)
            self.assertGreaterEqual(trial['loss_delta'], 0.)
            self.assertEqual([e['event_id'] for e in trial['events']], trial['seed_ids'])

    def test_default_stdio_framing_errors_and_recovery(self):
        with self.server(CLI):
            for line in (b'{', b'{} {}', b'{"jsonrpc":"2.0","jsonrpc":"2.0"}',
                         b'{"jsonrpc":"2.0","method":"janus.health","id":"\xff"}'):
                with self.subTest(line=line):
                    self.exchange(line, None, -32700)
            for number in (b'NaN', b'Infinity', b'-Infinity', b'1e9999', b'-1e9999'):
                with self.subTest(number=number):
                    self.exchange(b'{"jsonrpc":"2.0","id":2,"method":"janus.refit_window",'
                                  b'"params":{"current_events":[{"amplitude_rel":' + number + b'}]}}', None, -32700)
            for invalid in (None, 42, [], [{}], {}, {'method': 'janus.health'}, {'jsonrpc': '2.0'},
                            dict(jsonrpc=2.0, method='janus.health'), dict(jsonrpc='1.0', method='janus.health'),
                            dict(jsonrpc='2.0', method=False), dict(jsonrpc='2.0', method='janus.health', id=True),
                            dict(jsonrpc='2.0', method='janus.health', id=[])):
                with self.subTest(invalid=invalid):
                    self.exchange(json.dumps(invalid).encode(), None, -32600)
            for method in ('health', 'janus.refit', 'janus.SHUTDOWN'):
                self.call(method, request_id='unknown', error=-32601)
            for method in ('janus.health', 'janus.shutdown'):
                for params in ([], False, {'force': True}):
                    self.call(method, params=params, error=-32602)
            # Notifications do not enqueue a response; an explicit null ID does.
            self.writer.write(b'{"jsonrpc":"2.0","method":"janus.health"}\n')
            self.assertEqual(self.call('janus.health', request_id=None, params=None), HEALTH)
            self.assertEqual(self.call('janus.health'), HEALTH)
            voltage = self.root / 'segments' / 'seg_0001.f32'
            hidden = voltage.rename(self.work / 'offline')
            try:
                self.call('janus.refit_window', request_id=73, params=WINDOW, error=-32603)
            finally:
                hidden.rename(voltage)
            self.check_pair_patch(self.refit())

    def test_default_module_stdio_invalid_params_and_limits(self):
        pin = dict(event_id=self.left['event_id'], unit_idx=self.left['unit_idx'])
        hint = dict(sample_index=251, unit_idx=self.right['unit_idx'])
        with self.server(MODULE, params=None):
            self.assertEqual(self.call('janus.health'), HEALTH)
            self.call('janus.refit_window', error=-32602)
            missing = [{k: v for k, v in WINDOW.items() if k != key} for key in WINDOW]
            for params in (None, [], 'window', {}, *missing):
                self.call('janus.refit_window', params=params, error=-32602)
            for key, values in {
                'segment_id': (True, 1., -1, 2, 2**32), 't_start': (False, 244., -1, 255, 256),
                't_stop': ('255', 255., 449), 'component_id': (True, -1, 0, 999),
                'min_next_event_id': (None, True, -1, 1.5, 2**63 - 1),
                'pinned_events': (None, {}, [1], [{}], [pin, pin], [dict(pin, unit_idx=hint['unit_idx'])]),
                'forbidden_event_ids': (None, 1, [False], [-1], [999], [pin['event_id']] * 2),
                'active_unit_idxs': (False, [True], [-1], [999], [0, 0]),
                'rescue_hints': (None, {}, [0], [{}], [hint, hint], [dict(hint, sample_index=243)],
                                 [dict(hint, sample_index=255)], [dict(hint, unit_idx=999)],
                                 [dict(hint, channel_hint=4)], [dict(hint, channel_hint=False)]),
                'current_events': (None, {}, [1], [{}], [self.left, self.left], [dict(self.left, segment_id=0)],
                                   [dict(e, component_id=0) for e in (self.left, self.right)],
                                   [dict(self.left, sample_index=448)], [dict(self.left, fractional_offset=.5)],
                                   [dict(self.left, amplitude_rel=0)], [dict(self.left, template_version_idx=999)]),
                'active_unit_ids': ([0],), 'block_override': (None,),
            }.items():
                for value in values:
                    with self.subTest(key=key, value=value):
                        self.call('janus.refit_window', params=dict(WINDOW, **{key: value}), error=-32602)
            for options in (dict(pinned_events=[pin], forbidden_event_ids=[pin['event_id']]),
                            dict(active_unit_idxs=[pin['unit_idx']], rescue_hints=[hint]),
                            dict(rescue_hints=[hint], _promotion_version_idx=self.right['template_version_idx']),
                            dict(segment_id=0, t_start=0, t_stop=LIMIT + 1)):
                self.call('janus.refit_window', params=dict(WINDOW, **options), error=-32602)
            at_limit = self.refit(segment_id=0, t_start=1, t_stop=LIMIT + 1, current_events=[])
            self.assertEqual(at_limit['new_events'], [])
            self.assertEqual(at_limit['residual_l2_before'], at_limit['residual_l2_after'])
            self.check_pair_patch(self.refit(active_unit_idxs=None, component_id=None))

    def test_current_state_constraints_rescue_and_id_floors(self):
        left, right = self.left, self.right
        pin = dict(event_id=left['event_id'], unit_idx=left['unit_idx'])
        with self.server(MODULE, '--stdio'):
            pinned = self.refit(pinned_events=[pin])
            self.assertEqual(pinned, self.refit(active_unit_idxs=[right['unit_idx']]))
            self.assertEqual(pinned['replaced_event_ids'], [right['event_id']])
            banned = self.refit(t_start=70, component_id=left['component_id'], pinned_events=[pin],
                                forbidden_event_ids=[right['event_id']])
            self.assertEqual(banned['replaced_event_ids'], [right['event_id']])
            self.assertEqual(banned['new_events'], [])
            self.assertGreater(banned['residual_l2_after'], banned['residual_l2_before'])
            floor = 2**53 + 1
            bounded = self.refit(t_start=248, t_stop=251, min_next_event_id=floor)
            self.assertEqual(bounded['replaced_event_ids'], [left['event_id']])
            event, = bounded['new_events']
            self.assertGreater(event['event_id'], floor)
            self.assertTrue(248 <= event['sample_index'] < 251)
            empty = self.refit(current_events=[])
            self.assertEqual(empty['replaced_event_ids'], [])
            self.assertAlmostEqual(empty['residual_l2_before'], np.linalg.norm(self.prediction + self.residual),
                                   places=11)
            for channel in ({}, {'channel_hint': None}, {'channel_hint': 3}):
                hint = dict(sample_index=251, unit_idx=right['unit_idx'], **channel)
                rescued = self.refit(current_events=[dict(left, event_id=floor)], rescue_hints=[hint],
                                     active_unit_idxs=[right['unit_idx']])
                self.assertEqual(rescued['replaced_event_ids'], [])
                event, = rescued['new_events']
                self.assertGreater(event['event_id'], floor)
                self.assertEqual((event['sample_index'], event['unit_idx']), (251, right['unit_idx']))
                self.assertLess(rescued['residual_l2_after'], rescued['residual_l2_before'])
