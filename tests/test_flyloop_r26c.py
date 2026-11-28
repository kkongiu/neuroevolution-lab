import unittest
from neuroevolution import flyloop_r26c as t
class VisualBrakingTests(unittest.TestCase):
    def test_caps(self):
        self.assertEqual(t.throttle_cap((0.,)*9,1.,'both'),1.)
        self.assertGreater(t.throttle_cap((.1,)*9,0.,'size'),t.throttle_cap((.5,)*9,0.,'size'))
        self.assertGreater(t.throttle_cap((.1,)*9,.1,'turn'),t.throttle_cap((.1,)*9,.9,'turn'))
        self.assertEqual(t.throttle_cap((.1,)*9,.9,'constant'),.6)
    def test_motor(self):
        eye=t.r.CompoundEye();o=(.8,)*9;v=(0.,0.,0.,.7,1.,.7,0.,0.,0.);z=(0.,)*9
        for arm in ('size','turn','both','constant'):
            cmd,_,_,raw,cap=t.motor((.1,.2),z,o,v,1.,eye,arm)
            original=t.previous.motor((.1,.2),z,o,v,1.,eye,'additive')[0]
            self.assertEqual(cmd[1],original[1])
            self.assertEqual(raw,original[0])
            self.assertEqual(cmd[0],min(raw,cap))
            self.assertEqual(t.motor((.1,.2),z,o,z,1.,eye,arm)[0],t.previous.motor((.1,.2),z,o,z,1.,eye,'additive')[0])
    def test_baselines(self):
        for arm in ('soft','additive'):
            a=t.previous.episode(35106,90,1.5,.6,arm,30)
            b=t.episode(35106,90,1.5,.6,arm,30)
            for k in ('steps','meal','distance','rotation'):
                self.assertEqual(a[k],b[k])
            for x,y in zip(a['trace'],b['trace']):
                self.assertEqual(x,{k:y[k] for k in x})
    def test_repeat(self):
        for arm in t.CUES:
            a=t.episode(41100,90,1.5,.6,arm,20)
            self.assertEqual(a,t.episode(41100,90,1.5,.6,arm,20))
