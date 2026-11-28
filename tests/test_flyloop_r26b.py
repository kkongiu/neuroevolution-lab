import unittest
from neuroevolution import flyloop_r26b as t
class VisualGuidanceTests(unittest.TestCase):
    def test_additive(self):
        o=(.7,.1,0.);v=(.4,.2,0.)
        cue,_=t.fuse(o,v,'additive')
        self.assertTrue(all(c>=x and c>=y for c,x,y in zip(cue,o,v)))
        self.assertEqual(cue[0],1.)
        self.assertEqual(t.fuse(o,(0.,)*3,'additive')[0],o)
        self.assertEqual(t.fuse((0.,)*3,v,'additive')[0],v)
    def test_direction(self):
        eye=t.r.CompoundEye();z=(0.,)*9
        o=(.5,.5,.4,.3,.2,.1,0.,0.,0.)
        v=(0.,0.,0.,0.,0.,0.,.7,0.,0.)
        base=(.2,-.1)
        odor=t.motor(base,z,o,v,1.,eye,'odor')[0]
        vis=t.motor(base,z,o,v,1.,eye,'vision')[0]
        direction=t.motor(base,z,o,v,1.,eye,'direction')[0]
        self.assertEqual(direction,(odor[0],vis[1]))
        self.assertEqual(t.motor(base,z,o,z,1.,eye,'direction')[0],odor)
    def test_regression(self):
        for arm in ('odor','vision','soft'):
            a=t.previous.episode(35106,45,1.5,.6,arm,30)
            b=t.episode(35106,45,1.5,.6,arm,30)
            for k in ('steps','meal','distance','rotation','trace'):
                self.assertEqual(a[k],b[k],k)
    def test_repeat(self):
        for arm in t.CUES:
            a=t.episode(41100,90,1.5,.6,arm,20)
            self.assertEqual(a,t.episode(41100,90,1.5,.6,arm,20))
