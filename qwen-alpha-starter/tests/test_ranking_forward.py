from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qwen_alpha.rankic import _code_revision, _digest
from qwen_alpha.ranking_forward import _checked_lock, _open_holdout


class ForwardRankingTests(unittest.TestCase):
    def test_frozen_lock_rejects_a_changed_input_or_protocol(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lock_path = root / "lock.json"
            extension = root / "extension.csv"
            extension.write_bytes(b"first input\n")
            protocol = {"phase": "forward_confirmation", "code_sha256": _code_revision(),
                        "source": {"extension_sha256": sha256(extension.read_bytes()).hexdigest()}}
            lock = {"locked": protocol, "sha256": _digest(protocol)}
            lock_path.write_text(json.dumps(lock), encoding="utf-8")
            self.assertEqual(_checked_lock(lock_path, extension), lock)
            extension.write_bytes(b"a different price file\n")
            with self.assertRaisesRegex(ValueError, "frozen PriceUSD input"):
                _checked_lock(lock_path, extension)
            protocol["phase"] = "validation"
            lock_path.write_text(json.dumps(lock), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen version"):
                _checked_lock(lock_path, extension)

    def test_holdout_records_only_one_open_in_a_result_directory(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            output = Path(directory)
            _open_holdout(output, "first-lock")
            with self.assertRaises(FileExistsError):
                _open_holdout(output, "second-lock")
            events = [json.loads(line) for line in (output / "holdout_access.jsonl").read_text().splitlines()]
            self.assertEqual([(row["event"], row["lock_sha256"]) for row in events], [("opened", "first-lock")])


if __name__ == "__main__":
    unittest.main()
