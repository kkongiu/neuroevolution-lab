import math,unittest
from neuroevolution import flyloop_r26a as t
class VisualMemoryTests(unittest.TestCase):
    def test_trace(self):
        eye=t.p.r.CompoundEye()
        signal=(0.,0.,0.,0.,.8,0.,0.,0.,0.)
        z=(0.,)*9
        m=t.Memory(2.)
        self.assertEqual(m.update(signal,eye.centers,eye.width,0.,0.),signal)
        virtual=m.update(z,eye.centers,eye.width,.2,.3)
        self.assertAlmostEqual(m.bearing,-.3)
        self.assertAlmostEqual(m.confidence,math.exp(-.3))
        self.assertGreater(sum(virtual),0.)
        self.assertLess(sum(virtual),sum(signal))
        self.assertEqual(m.update(z,eye.centers,eye.width,1.8,0.),z)
        self.assertEqual(m.confidence,0.)
        self.assertEqual(m.update(signal,eye.centers,eye.width,.2,0.),signal)
        self.assertEqual(m.age,0.)
    def test_no_compensation(self):
        eye=t.p.r.CompoundEye();m=t.Memory(2.,False)
        m.update((0.,0.,0.,0.,1.,0.,0.,0.,0.),eye.centers,eye.width,0.,0.)
        m.update((0.,)*9,eye.centers,eye.width,.2,.5)
        self.assertAlmostEqual(m.bearing,0.)
    def test_regression(self):
        a=t.p.episode(35106,45,3.,.6,'soft',30)
        b=t.episode(35106,45,.6,0,True,'none',30)
        self.assertEqual(a['steps'],b['steps'])
        self.assertEqual(a['meal'],b['meal'])
        for x,y in zip(a['trace'],b['trace']):
            for k in ('position','heading','command','energy'):
                self.assertEqual(x[k],y[k])
    def test_repeat_blackout(self):
        for arm in t.ARMS:
            a=t.episode(40100,45,.6,1,False,arm,20)
            self.assertEqual(a,t.episode(40100,45,.6,1,False,arm,20))
            for x in a['trace']:
                if x['hidden']:
                    self.assertEqual(sum(x['retina']),0.)
                    self.assertEqual(sum(x['odor']),0.)
                    if arm=='none':self.assertEqual(sum(x['virtual']),0.)
