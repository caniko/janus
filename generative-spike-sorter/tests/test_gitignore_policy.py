"""Keep real recording paths ignored while synthetic reader fixtures stay visible."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("git"), "Git is required to exercise ignore semantics")
class GitIgnorePolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gensort-ignore-")
        self.root = Path(self.temporary.name)
        shutil.copyfile(ROOT / ".gitignore", self.root / ".gitignore")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True, capture_output=True)

    def tearDown(self):
        self.temporary.cleanup()

    def is_ignored(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic ignore-policy probe; not a recording")
        result = subprocess.run(["git", "check-ignore", "--quiet", "--no-index", relative], cwd=self.root, capture_output=True)
        self.assertIn(result.returncode, (0, 1), result.stderr.decode())
        return result.returncode == 0

    def test_recording_extensions_outside_fixtures_are_ignored(self):
        for extension in ("ncs", "ntt", "nev", "nvt", "nse", "nst", "nwb", "dat", "oebin", "bin", "h5", "hdf5"):
            with self.subTest(extension=extension):
                self.assertTrue(self.is_ignored("session/recording." + extension))
        self.assertTrue(self.is_ignored("session/recording.zarr/0/0"))

    def test_nested_synthetic_fixtures_are_visible(self):
        for relative in ("tests/fixtures/neuralynx/tiny.ncs", "tests/fixtures/open_ephys/continuous.dat", "tests/fixtures/open_ephys/structure.oebin", "tests/fixtures/nwb/tiny.nwb", "tests/fixtures/data/nested/tiny.h5", "tests/fixtures/store.zarr/group/0/0"):
            with self.subTest(path=relative):
                self.assertFalse(self.is_ignored(relative))

    def test_private_data_runs_and_fixture_caches_remain_ignored(self):
        for relative in ("data/gate_a/clock.json", "runs/demo/events.npz", "checkpoints/state.json", "tests/fixtures/__pycache__/helper.cpython-312.pyc"):
            with self.subTest(path=relative):
                self.assertTrue(self.is_ignored(relative))


if __name__ == "__main__":
    unittest.main()
