import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from worldrep.common.io import identity
from worldrep.common.io import read_json
from worldrep.common.io import write_json
from worldrep.common.io import file_lock
from worldrep.common.partition import partition
from worldrep.common.runtime import offline_mode


class CommonContracts(unittest.TestCase):
    def test_offline_flags_share_the_same_runtime_rule(self):
        keys = ("WORLDREP_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        for key in keys:
            for value in ("1", "TRUE", "yes", "0", "false", ""):
                with self.subTest(key=key, value=value):
                    with patch.dict(os.environ, {key: value}, clear=True):
                        self.assertEqual(offline_mode(), value.lower() in ("1", "true", "yes"))
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(offline_mode())

    def test_partitions_cover_once_with_uneven_global_batch(self):
        for n in range(15):
            for workers in range(1, 8):
                rows = [
                    list(range(n))[partition(n, rank, workers)]
                    for rank in range(workers)
                ]
                self.assertEqual(sum(rows, []), list(range(n)))
                self.assertLessEqual(max(map(len, rows)) - min(map(len, rows)), 1)

    def test_identity_ignores_dictionary_insertion_order(self):
        self.assertEqual(identity({"b": 2, "a": 1}), identity({"a": 1, "b": 2}))

    def test_atomic_record_and_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            with file_lock(p / "worker.lock"):
                write_json(p / "state.json", {"completed": [1, 3], "score": 0.5})
            self.assertEqual(
                read_json(p / "state.json"), {"completed": [1, 3], "score": 0.5}
            )


if __name__ == "__main__":
    unittest.main()
