"""Offline range contract for the pinned public recording; no network or asset bytes."""
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import dandi_supplement as dandi


def response(start=0, status=206, etag=dandi.ETAG, size=dandi.PAGE):
    headers = {'ETag': f'"{etag}"', 'Content-Length': str(dandi.PAGE),
               'Content-Range': f'bytes {start}-{start+dandi.PAGE-1}/{dandi.SIZE}'}
    body = BytesIO(bytes([start // dandi.PAGE]) * size)
    return SimpleNamespace(status_code=status, headers=headers, raw=body)


class Ranges(unittest.TestCase):
    def test_cross_page_reuse_and_eviction(self):
        session = Mock()
        session.get.side_effect = [nullcontext(response(i*dandi.PAGE)) for i in (0, 1, 2)]
        with patch.object(dandi, 'CACHE_PAGES', 2), patch.object(dandi, 'BUDGET', 3*dandi.PAGE), \
                dandi._Asset(session) as stream:
            stream.seek(dandi.PAGE-1)
            self.assertEqual(stream.read(2), b'\x00\x01')
            stream.seek(0)
            self.assertEqual(stream.read(1), b'\x00')
            stream.seek(2*dandi.PAGE)
            self.assertEqual(stream.read(1), b'\x02')
            stream.seek(dandi.PAGE)
            with self.assertRaisesRegex(OSError, 'budget'):
                stream.read(1)
            self.assertEqual((stream.hits, stream.fetched), (1, 3*dandi.PAGE))
        self.assertEqual(session.get.call_count, 3)

    def test_reject_full_denied_shifted_or_changed_before_body(self):
        for r in (response(status=200), response(status=403), response(dandi.PAGE), response(etag='new')):
            session = Mock()
            session.get.return_value = nullcontext(r)
            with self.subTest(headers=r.headers, status=r.status_code), dandi._Asset(session) as stream:
                with self.assertRaises(OSError):
                    stream.read(1)
                self.assertEqual(r.raw.tell(), 0)

    def test_truncated_page_is_not_cached(self):
        session = Mock()
        session.get.side_effect = [nullcontext(response(size=2)), nullcontext(response())]
        with dandi._Asset(session) as stream:
            with self.assertRaisesRegex(OSError, 'truncated'):
                stream.read(4)
            self.assertEqual(stream.read(4), bytes(4))
            self.assertEqual(stream.fetched, dandi.PAGE+2)
