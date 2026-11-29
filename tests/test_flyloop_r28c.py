import unittest
from neuroevolution import flyloop_r28c as s

class SelectionTests(unittest.TestCase):
    def test_rank_priorities(self):
        base=dict(survival=1.,repeated=1.,damage=0.,energy=50.,cost=100.)
        for changes in (dict(survival=.75,energy=100.),dict(repeated=.75,energy=100.),
                        dict(damage=.1,energy=100.),dict(energy=49.,cost=1.),dict(cost=101.)):
            self.assertLess(s.rank_key(base),s.rank_key(dict(base,**changes)))
    def test_founders(self):
        a=s.initial(2803)
        self.assertEqual(a,s.initial(2803))
        self.assertEqual(len(a),48)
        self.assertEqual(len({x.individual_id for x in a}),48)
        self.assertTrue(set(s.TRAIN).isdisjoint(s.HOLDOUT))
    def test_reproduction(self):
        a=s.initial(2803)
        scores={x.genome.fingerprint:dict(survival=1.,repeated=1.,damage=0.,energy=float(i),cost=100.) for i,x in enumerate(a)}
        top=s.ranked(a,scores)[:12]
        for mode in s.MODES:
            children,events=s.reproduce(a,scores,mode,2803,1)
            self.assertEqual((children,events),s.reproduce(a,scores,mode,2803,1))
            self.assertEqual(len(children),48)
            if mode!='neutral_mutation':
                self.assertEqual([x.genome for x in children[:12]],[x.genome for x in top])
            if mode=='selected_clone':
                self.assertTrue(all(x.genome in tuple(p.genome for p in top) for x in children))
        altered={k:dict(v,energy=-v['energy']) for k,v in scores.items()}
        self.assertEqual(s.reproduce(a,scores,'neutral_mutation',2803,1),s.reproduce(a,altered,'neutral_mutation',2803,1))
