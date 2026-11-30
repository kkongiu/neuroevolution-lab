import unittest
from neuroevolution.experiment_manifest import validate_manifest

class ExperimentManifestTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate_manifest({"experiment_id":"r-test","commit_sha":"abc","config":{},"seeds":[1,2],"outputs":[],"schema_version":1,"baseline_id":"r-base","commands":["python -m unittest"]}), [])
    def test_missing_evidence(self):
        errors = validate_manifest({"experiment_id":"r-test","config":{},"seeds":[1],"outputs":[]})
        self.assertTrue(any("commit_sha" in e for e in errors))
    def test_reject_empty_seeds(self):
        errors = validate_manifest({"experiment_id":"r-test","commit_sha":"abc","config":{},"seeds":[],"outputs":[],"schema_version":1,"baseline_id":"r-base","commands":[]})
        self.assertTrue(any("seeds" in e for e in errors))
