import unittest
from neuroevolution import flyloop_energy_audit as e

class EnergyAuditTests(unittest.TestCase):
    def test_baseline_no_limit(self):
        a=e.Audit('baseline')
        for energy in (1.,10.,30.,100.):
            self.assertEqual(a.command((.7,-.4),energy),(.7,-.4))
    def test_fatigue(self):
        a=e.Audit('fatigue')
        self.assertEqual(a.command((1.,-1.),15.),(.5,-.5))
        self.assertEqual(a.command((1.,-1.),30.),(1.,-1.))
        self.assertEqual(a.command((1.,-1.),0.),(0.,0.))
        self.assertEqual(a.command((1.,-1.),42.),(1.,-1.))
    def test_fixed_command_bench(self):
        rows=e.benchmarks()
        low=next(x for x in rows if x['energy']==5. and x['command']==(1.,0.) and x['mode']=='fatigue')
        high=next(x for x in rows if x['energy']==90. and x['command']==(1.,0.) and x['mode']=='fatigue')
        self.assertLess(low['speed'],high['speed'])
        self.assertLess(low['cost'],high['cost'])
    def test_audit_noninterference(self):
        a=e.Audit('baseline')
        actual=e.aq.episode(35106,45100,0,'turn',80,energy_audit=a)
        expected=e.aq.episode(35106,45100,0,'turn',80)
        self.assertEqual(actual,expected)
        self.assertEqual(sum(b['n'] for b in a.bins),actual['steps'])
