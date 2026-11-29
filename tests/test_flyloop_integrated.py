import unittest
from dataclasses import replace
from neuroevolution import flyloop_integrated as m

class IntegratedTests(unittest.TestCase):
    def test_capacity(self):
        c=m.CapacityReflex();c.begin(0.,0.,0.)
        c.yaw_error=100.;c.angle_error=1.
        u=c.command_limited((.2,.2),.2)
        self.assertLessEqual(max(map(abs,u)),.2)
        self.assertLessEqual(u[0],.2)
        self.assertEqual(c.command_limited((.1,-.2),.2,True),(.1,-.2))
        with self.assertRaises(ValueError):c.command_limited((.3,0.),.2)
    def test_nominal(self):
        rows=m.benches()
        self.assertEqual(len(rows),48)
        self.assertTrue(all(x['corrections']==0 for x in rows if x['disturbance']=='none'))
    def test_integrated(self):
        g=m.sat.genotype(35100,'turn','late')
        a=m.episode(g,45100,0,10.,'work',horizon=80)
        b=m.episode(replace(g,inertial=True),45100,0,10.,'work',horizon=80)
        self.assertEqual(a,b)
    def test_legacy_comparison(self):
        m.row(35100,'turn',45100,0,10.,'late','legacy',False)
