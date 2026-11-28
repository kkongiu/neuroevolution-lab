import unittest
from dataclasses import replace
from neuroevolution import flyloop_r28a as g

class GenomeTests(unittest.TestCase):
    def test_coefficients(self):
        for seed in g.aquarium.SEEDS:
            x=g.founder(seed,'turn',True)
            self.assertEqual(g.coefficients(x),g.r1.generated_coefficients(seed))
            self.assertEqual(g.Genome.decode(x.encode()),x)
            self.assertEqual(g.Genome.decode(x.encode()).fingerprint,x.fingerprint)
    def test_distinct_and_immutable(self):
        x=g.founder(35106,'turn')
        y=replace(x,inertial=True)
        self.assertNotEqual(x.fingerprint,y.fingerprint)
        c=g.brain(x);d=g.brain(x)
        c.weights['bias'][0]+=1.
        self.assertNotEqual(c.weights,d.weights)
        self.assertEqual(d.weights,g.coefficients(x))
        c.h[0]=1.
        self.assertEqual(d.h[0],0.)
    def test_validation(self):
        x=g.founder(35106,'turn')
        for changes in ({'neural':()}, {'sensory':'invalid'}, {'fixed_cap':2.}, {'turn_strength':float('nan')}, {'inertial':1}):
            with self.assertRaises(ValueError):replace(x,**changes)
    def test_brake_caps(self):
        x=g.founder(35106,'turn')
        vision=(0.,0.,0.,0.,.5,1.,.5,0.,0.)
        for mode in ('turn','constant','size','both','none'):
            for steer in (-1.,-.3,0.,.3,1.):
                expected=1. if mode=='none' else g.braking.throttle_cap(vision,steer,mode)
                self.assertEqual(g.cap(replace(x,brake=mode),vision,steer),expected)
                self.assertEqual(g.cap(replace(x,brake=mode),(0.,)*9,steer),1.)
    def test_legacy_replay(self):
        for a in g.aquarium.ARMS:
            for i in (False,True):
                x=g.founder(35106,a,i)
                old=g.aquarium.episode(35106,45100,0,a,80,reflex=g.GroundReflex() if i else None)
                new=g.episode(x,45100,0,80,seed_label=35106,arm_label=a)
                self.assertEqual(old,new)
    def test_seed_label_not_genetic(self):
        x=g.founder(35106,'turn')
        a=g.episode(x,45100,0,40,seed_label=1)
        b=g.episode(x,45100,0,40,seed_label=2)
        a.pop('genome');b.pop('genome')
        self.assertEqual(a,b)
