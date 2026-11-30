import json
import tempfile
import unittest
from pathlib import Path
from neuroevolution.lineage_audit import load_records, validate_lineage


def founder(identifier="a"):
    return {"id": identifier, "generation": 0, "parent_ids": [], "genome": {}, "mutations": []}


class LineageAuditTests(unittest.TestCase):
    def test_valid_ancestry_round_trip(self):
        records = [founder(), {"id": "b", "generation": 1, "parent_ids": ["a"], "genome": {}, "mutations": []}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lineage.json"
            path.write_text(json.dumps(records), encoding="utf-8")
            self.assertEqual(validate_lineage(load_records(path)), [])

    def test_missing_parent(self):
        records = [{"id": "b", "generation": 1, "parent_ids": ["missing"], "genome": {}, "mutations": []}]
        self.assertTrue(any("missing parent" in error for error in validate_lineage(records)))

    def test_duplicate(self):
        self.assertTrue(any("duplicate" in error for error in validate_lineage([founder(), founder()])))

    def test_generation_order(self):
        records = [founder(), {"id": "b", "generation": 0, "parent_ids": ["a"], "genome": {}, "mutations": []}]
        self.assertTrue(validate_lineage(records))

    def test_cycle(self):
        records = [
            {"id": "a", "generation": 2, "parent_ids": ["b"], "genome": {}, "mutations": []},
            {"id": "b", "generation": 1, "parent_ids": ["a"], "genome": {}, "mutations": []},
        ]
        self.assertTrue(any("cycle" in error for error in validate_lineage(records)))


if __name__ == "__main__":
    unittest.main()
