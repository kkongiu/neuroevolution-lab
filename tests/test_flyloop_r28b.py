import unittest,random
from dataclasses import replace
from neuroevolution import flyloop_r28b as g

class InheritanceTests(unittest.TestCase):
    def setUp(self):
        self.a=g.Individual('a',0,(),g.dna.founder(35106,'turn',False))
        self.b=g.Individual('b',0,(),g.dna.founder(42100,'constant',True))
    def test_clone(self):
        c,e=g.birth(self.a,None,generation=1,index=0,seed=1,policy=g.OFF,mode='clone')
        self.assertEqual(c.genome,self.a.genome)
        self.assertNotEqual(c.individual_id,self.a.individual_id)
        self.assertEqual(e['mutations'],[])
        g.verify(self.a,None,c,e)
    def test_crossover(self):
        for mode in ('whole','modules'):
            for i in range(10):
                c,e=g.birth(self.a,self.b,generation=1,index=i,seed=42,policy=g.OFF,mode=mode)
                g.verify(self.a,self.b,c,e)
                if mode=='whole':
                    self.assertIn(c.genome.neural,(self.a.genome.neural,self.b.genome.neural))
                self.assertEqual(c.parents,('a','b'))
                self.assertEqual(g.birth(self.a,self.b,generation=1,index=i,seed=42,policy=g.OFF,mode=mode),(c,e))
    def test_mutation(self):
        before=(self.a.genome.encode(),self.b.genome.encode())
        policy=g.MutationPolicy(1.,1.,1.,.025)
        c,e=g.birth(self.a,self.b,generation=1,index=0,seed=9,policy=policy,mode='modules')
        g.verify(self.a,self.b,c,e)
        self.assertGreaterEqual(len(e['mutations']),g.dna.WEIGHT_COUNT+3)
        self.assertEqual(before,(self.a.genome.encode(),self.b.genome.encode()))
        self.assertNotEqual(c.genome.fingerprint,self.a.genome.fingerprint)
        self.assertNotEqual(c.genome.fingerprint,self.b.genome.fingerprint)
    def test_blocks_partition(self):
        self.assertEqual(sorted(i for block in g.BLOCKS for i in block),list(range(g.dna.WEIGHT_COUNT)))
    def test_bounds(self):
        for i in range(30):
            c,e=g.birth(self.a,self.b,generation=1,index=i,seed=3,policy=g.MutationPolicy(1.,1.,.1,.025),mode='whole')
            for locus,(lo,hi,_) in g.CONTINUOUS.items():
                self.assertTrue(lo<=getattr(c.genome,locus)<=hi)
            g.verify(self.a,self.b,c,e)
    def test_fresh_brain(self):
        c,e=g.birth(self.a,self.b,generation=1,index=0,seed=7)
        a=g.dna.brain(c.genome);b=g.dna.brain(c.genome)
        a.h[0]=1.
        self.assertEqual(b.h[0],0.)
        self.assertEqual(a.weights,b.weights)
    def test_invalid(self):
        for kwargs in ({'generation':0,'index':0,'mode':'whole'},{'generation':1,'index':-1,'mode':'whole'},{'generation':1,'index':0,'mode':'clone'}):
            with self.assertRaises(ValueError):g.birth(self.a,self.b,seed=3,**kwargs)
        with self.assertRaises(ValueError):g.MutationPolicy(1.1)
    def test_identifiers(self):
        a,_=g.birth(self.a,self.b,generation=1,index=0,seed=3)
        b,_=g.birth(self.a,self.b,generation=1,index=1,seed=3)
        self.assertNotEqual(a.individual_id,b.individual_id)
    def test_audit_rejects_tampering(self):
        c,e=g.birth(self.a,self.b,generation=1,index=0,seed=3,policy=g.OFF)
        e['child_hash']='invalid'
        with self.assertRaises(AssertionError):g.verify(self.a,self.b,c,e)
