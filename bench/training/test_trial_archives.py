"""Exercise the no-download and missing-file paths in a clean checkout."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from trial_archives import manifest, restore


class ArchiveTests(unittest.TestCase):
    def test_manifest_matches_consumers(self):
        self.assertEqual(set(manifest()), {
            "action_trials.json.gz", "observation_trials.json.gz", "transport_trials.json.gz"
        })

    def test_corruption_does_not_replace_existing_data_or_install_a_partial_set(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as src:
            dest = Path(root)
            (Path(src) / "first").write_bytes(b"ok")
            (dest / "second").write_bytes(b"invalid")
            digest = sha256(b"ok").hexdigest()
            with patch("trial_archives.manifest", return_value={"first": digest, "second": digest}):
                with self.assertRaises(FileNotFoundError):
                    restore(directory=dest)
                with self.assertRaises(ValueError):
                    restore(src, dest)
                self.assertFalse((dest / "first").exists())
                self.assertEqual((dest / "second").read_bytes(), b"invalid")
                (dest / "second").write_bytes(b"ok")
                restore(src, dest)
                restore(directory=dest)
                self.assertEqual((dest / "first").read_bytes(), b"ok")
