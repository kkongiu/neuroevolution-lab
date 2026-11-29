import unittest
from neuroevolution import flyloop_r29c as s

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

    def test_suites(self):
        self.assertEqual(len(s.TRAIN),12)
        self.assertEqual(len(s.HOLDOUT),12)
        self.assertTrue({c[0] for c in s.TRAIN}.isdisjoint({c[0] for c in s.HOLDOUT}))
        self.assertEqual([c[2:] for c in s.TRAIN],[c[2:] for c in s.HOLDOUT])
        self.assertEqual({(c[4],c[5]) for c in s.TRAIN if c[3]==2},
            {(g,t) for g in s.food.ANGLES for t in s.food.TIMINGS})
        self.assertEqual({c[3] for c in s.TRAIN},{1,2,4,8})
    def test_satiety_founders(self):
        a=s.initial(2803)
        self.assertEqual(sum(x.genome.satiety_enabled for x in a),32)
        self.assertEqual(sum(x.genome.satiety_enabled and x.genome.satiety_threshold==35. for x in a),16)
        self.assertEqual(sum(x.genome.satiety_enabled and x.genome.satiety_sensitivity==.06 for x in a),16)
        self.assertEqual(len({x.genome.neural for x in a}),24)
    def test_live_evaluation_and_cache(self):
        a=s.initial(2803)[:1]
        contexts=s.TRAIN[:1]
        cache={}
        first=s.evaluate(a,contexts,cache)
        self.assertEqual(first,s.evaluate(a,contexts,cache))
        self.assertEqual(len(cache),1)
        self.assertEqual(s.describe(a,first)['distinct'],1)
        r=s.life(a[0].genome,s.TRAIN[2])
        self.assertEqual(len(r['plan']),20)
        self.assertEqual(sum(q for _,_,q in r['plan']),240.)
        self.assertEqual(len({p for _,p,_ in r['plan']}),2)
