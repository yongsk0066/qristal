import io
import unittest
from contextlib import redirect_stdout

from audit_splits import compare


class AuditSplitTest(unittest.TestCase):
    def test_basenames_are_local_but_content_is_global(self):
        train = ("fit", [("frame", "a", "b")])
        with redirect_stdout(io.StringIO()):
            compare([train, ("test", [("frame", "c", "d")])])
            for other in [("second", "a", "c"), ("second", "c", "b")]:
                with self.assertRaisesRegex(ValueError, "Shared image or payload"):
                    compare([train, ("test", [other])])

    def test_siblings_share_payloads_but_never_images(self):
        with redirect_stdout(io.StringIO()):
            compare([("one", [("frame", "a", "b"), ("crop", "c", "b")])])
            with self.assertRaisesRegex(ValueError, "Duplicate images"):
                compare([("one", [("frame", "a", "b"), ("crop", "a", "b")])])
