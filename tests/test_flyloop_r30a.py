import unittest
from dataclasses import replace,asdict
from neuroevolution import flyloop_r30a as r

class ReproductionTests(unittest.TestCase):
    def setUp(self):
        a,b,c=r.genetics.founders()[:3]
        self.a=r.Organism(a,r.ReproductiveGenes(),(0.,0.),80.,40.)
        self.b=r.Organism(b,r.ReproductiveGenes(investment=16.),(.65,0.),85.,40.)
        self.c=r.Organism(c,r.ReproductiveGenes(),(.7,0.),90.,40.)
    def test_bench(self):
        rows=r.bench(3000)
        self.assertEqual(sum(x['births'] for x in rows.values()),2)
    def test_local_reciprocal_choice(self):
        a,b,c=self.a,self.b,self.c
        self.assertEqual(r.choices((a,b,c)),(tuple(sorted((b.id,c.id))),))
        self.assertEqual(r.choices((c,b,a)),r.choices((a,b,c)))
        self.assertFalse(r.choices((a,replace(b,genes=replace(b.genes,emission=0.)))))
    def test_energy_and_donors(self):
        a,b,c,e=r.reproduce(self.a,self.b,3000,0)
        self.assertAlmostEqual(a.energy+b.energy+c.energy+2*r.OVERHEAD,165.)
        self.assertEqual(c.energy,28.)
        parents=sorted((self.a,self.b),key=lambda o:o.id)
        for k,d in e['reproductive_donors'].items():
            self.assertEqual(getattr(c.genes,k),getattr(parents[d].genes,k))
        self.assertEqual(e['mutations'],[])
        self.assertFalse(r.available(c))
        self.assertEqual((a,b,c,e),r.reproduce(self.b,self.a,3000,0))
    def test_sensor(self):
        import math
        forward,back=r.sectors(self.a,(self.b,),0.,(0.,math.pi))
        self.assertGreater(forward,back)
        self.assertEqual(r.sectors(self.a,(self.a,),0.,(0.,)),(0.,))
        self.assertEqual(r.signal(self.a,replace(self.b,position=(7.,0.))),0.)
    def test_no_self_or_repeat(self):
        self.assertFalse(r.compatible(self.a,self.a))
        with self.assertRaises(ValueError):r.mating_step((self.a,self.a),3000)
        out,events=r.mating_step((self.a,self.b),3000)
        self.assertEqual(len(events),1)
        self.assertEqual(r.mating_step(out,3000,1)[1],[])
    def test_boundaries(self):
        self.assertTrue(r.available(replace(self.a,age=r.MATURITY,energy=55.)))
        self.assertFalse(r.available(replace(self.a,age=r.MATURITY,energy=54.99)))
        self.assertFalse(r.compatible(self.a,replace(self.b,position=(r.CONTACT+.001,0.))))
        self.assertTrue(r.compatible(self.a,replace(self.b,position=(r.CONTACT,0.))))
