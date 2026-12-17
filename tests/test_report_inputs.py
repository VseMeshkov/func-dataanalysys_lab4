"""Check the report can run from a checkout without model checkpoints."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.report_inputs import verify_inputs


class ReportInputTests(unittest.TestCase):
    def test_optional_weights_and_required_predictions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            hashes = {
                "cnn.pt": sha256(b"weights").hexdigest(),
                "predictions.json": sha256(b"[]").hexdigest(),
            }
            with self.assertRaises(FileNotFoundError):
                verify_inputs(hashes, root)
            predictions = root / "predictions.json"
            predictions.write_bytes(b"[]")
            verify_inputs(hashes, root)
            checkpoint = root / "cnn.pt"
            checkpoint.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "cnn.pt"):
                verify_inputs(hashes, root)
            checkpoint.write_bytes(b"weights")
            predictions.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "predictions.json"):
                verify_inputs(hashes, root)
