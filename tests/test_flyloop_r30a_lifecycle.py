import math,unittest
from neuroevolution import flyloop_r30a_lifecycle as r

class LifecycleTests(unittest.TestCase):
    def test_placement(self):
        bank=r.m.genetics.founders()
        a=r.m.Organism(bank[0],r.m.ReproductiveGenes(),(10.,10.),90.,40.)
        b=r.m.Organism(bank[1],r.m.ReproductiveGenes(),(10.7,10.),90.,40.)
        _,_,c,_=r.m.reproduce(a,b,3001,0)
        p,h=r.placement(c,a,b,[a,b])
        self.assertTrue(all(math.dist(p,o.position)>=.6-1e-10 for o in (a,b)))
        self.assertEqual((p,h),r.placement(c,a,b,[b,a]))
    def test_live_lifecycle(self):
        a=r.episode(35100,48200,5,'pheromone',horizon=200)
        self.assertEqual(a,r.episode(35100,48200,5,'pheromone',horizon=200))
        self.assertEqual(len(a['records']),len(a['births'])+2)
        self.assertEqual(a['meals'],sum(o['meals'] for o in a['records']))
        self.assertTrue(all(not b['event']['mutations'] for b in a['births']))
        self.assertAlmostEqual(180.-a['cost']+a['gain']-6*len(a['births']),a['energy'])
        by_id={o['id']:o for o in a['records']}
        for b in a['births']:
            self.assertEqual(by_id[b['child']]['born'],b['time'])
            self.assertTrue(all(b['time']-by_id[p]['born']>=30.-1e-9 for p in b['parents']))
    def test_newborn_state(self):
        x=r.m.genetics.founders()[0]
        a=r.Agent(x,48200,0,(10.,10.),0.,24.,r.m.ReproductiveGenes(),10.)
        self.assertEqual(a.state(10.).age,0.)
        self.assertFalse(r.m.available(a.state(39.9)))
        a.w.body.energy=90.
        self.assertTrue(r.m.available(a.state(40.)))
