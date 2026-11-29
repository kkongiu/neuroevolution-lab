import unittest
from neuroevolution import flyloop_motor_cost as m

class MotorCostTests(unittest.TestCase):
    def test_rest(self):
        for mode in m.MODES:
            self.assertEqual(m.motor_cost(mode,(0.,0.),0.,0.,0.),.025)
    def test_steady_straight(self):
        for mode in m.MODES:
            self.assertAlmostEqual(m.motor_cost(mode,(1.,0.),1.2,1.8*1.2*m.DT,0.),.045)
    def test_pivot(self):
        self.assertEqual(m.motor_cost('legacy',(0.,1.),0.,0.,.6*m.DT),.025)
        for mode in ('yaw','work'):
            self.assertAlmostEqual(m.motor_cost(mode,(0.,1.),0.,0.,.6*m.DT),.030)
    def test_effort_without_motion(self):
        self.assertGreater(m.motor_cost('work',(1.,0.),0.,0.,0.),.025)
        self.assertGreater(m.motor_cost('work',(-1.,0.),0.,0.,0.),.025)
    def test_bench(self):
        a=m.bench('pivot','legacy');b=m.bench('pivot','yaw')
        self.assertEqual(a['yaw'],b['yaw'])
        self.assertGreater(b['cost'],a['cost'])
    def test_legacy(self):
        m.episode(35100,'turn',45100,0,10.,'legacy')
