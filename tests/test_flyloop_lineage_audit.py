import unittest
from neuroevolution.flyloop_lineage_audit import validate_flyloop_episode

def episode():
    return {"records":[
        {"id":"A-0","generation":0,"parents":[],"genome":"f0","born":-30},
        {"id":"A-1","generation":0,"parents":[],"genome":"f1","born":-30},
        {"id":"C-0","generation":1,"parents":["A-0","A-1"],"genome":"c0","born":2}
    ],"births":[{"child":"C-0","generation":1,"parents":["A-0","A-1"],"time":2,"event":{"child_hash":"c0"}}]}

class FlyloopLineageAuditTests(unittest.TestCase):
    def test_actual_episode_shape(self):
        self.assertEqual(validate_flyloop_episode(episode()), [])
    def test_detect_parent_mismatch(self):
        e=episode();e["births"][0]["parents"]=["A-1","A-0"]
        self.assertTrue(any("parent mismatch" in x for x in validate_flyloop_episode(e)))
    def test_detect_genome_mismatch(self):
        e=episode();e["births"][0]["event"]["child_hash"]="wrong"
        self.assertTrue(any("genome hash mismatch" in x for x in validate_flyloop_episode(e)))
