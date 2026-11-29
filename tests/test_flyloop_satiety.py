import unittest,json
from dataclasses import replace
from neuroevolution import flyloop_satiety as s, flyloop_r28b as g

class SatietyTests(unittest.TestCase):
    def test_function(self):
        x=s.genotype(35100,'turn','middle')
        self.assertEqual(s.dna.motivation(x,50.),.5)
        self.assertGreater(s.dna.motivation(x,10.),.99)
        self.assertLess(s.dna.motivation(x,90.),.01)
        self.assertEqual(s.dna.activity(x,(1.,-1.),50.),(.5,-.5))
    def test_off(self):
        x=s.genotype(35100,'turn','off')
        self.assertEqual(s.dna.activity(x,(.3,-.7),90.),(.3,-.7))
        s.episode(35100,'turn',45100,0,10.,'off')
    def test_schema(self):
        x=s.genotype(35100,'turn','off')
        old=json.loads(x.encode());old['schema']=1
        for name in ('satiety_enabled','satiety_threshold','satiety_sensitivity'):old.pop(name)
        self.assertEqual(s.dna.Genome.decode(json.dumps(old)),x)
        y=s.genotype(35100,'turn','middle')
        self.assertEqual(s.dna.Genome.decode(y.encode()),y)
        for kw in ({'satiety_threshold':0.},{'satiety_sensitivity':.5},{'satiety_enabled':1}):
            with self.assertRaises(ValueError):replace(y,**kw)
    def test_heritability(self):
        a=g.Individual('a',0,(),s.genotype(35100,'turn','middle'))
        b=g.Individual('b',0,(),s.genotype(42100,'constant','gradual'))
        c,e=g.birth(a,None,generation=1,index=0,seed=2,mode='clone',policy=g.OFF)
        self.assertEqual(c.genome,a.genome);g.verify(a,None,c,e)
        c,e=g.birth(a,b,generation=1,index=1,seed=2,policy=g.OFF)
        g.verify(a,b,c,e)
        for name in ('satiety_threshold','satiety_sensitivity','satiety_enabled'):
            self.assertIn(name,e['donors']['loci'])
        c,e=g.birth(a,b,generation=1,index=2,seed=2,policy=g.MutationPolicy(1.,1.,0.,0.))
        g.verify(a,b,c,e)
        self.assertFalse(c.genome.satiety_enabled)
