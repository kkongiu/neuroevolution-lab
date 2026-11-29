import unittest
from neuroevolution import flyloop_r30a_sustainability as s

class SustainabilityTests(unittest.TestCase):
    def test_pulse_budget_and_replay(self):
        for interval in s.INTERVALS:
            r=s.trial(35100,48200,interval,'pheromone',horizon=100)
            self.assertEqual(r,s.trial(35100,48200,interval,'pheromone',horizon=100))
            self.assertEqual(r['supplied'],len(range(0,round(r['seconds']/s.life.DT),20*interval)))
            self.assertEqual(len(r['records']),r['alive']+len(r['deaths']))
            self.assertEqual(r['births_early']+r['births_late'],len(r['births']))
            self.assertAlmostEqual(180-r['cost']+r['gain']-6*len(r['births']),r['energy'])
            self.assertFalse(r['censored'])
            self.assertGreater(r['animal_seconds'],0)
    def test_summary(self):
        r=s.trial(35100,48200,5,'pheromone',horizon=100)
        d=s.aggregate([r])
        self.assertEqual(d['n'],1)
        self.assertEqual(d['offered_energy_per_second'],2.4)
        self.assertEqual(d['censored'],0)
        self.assertEqual(d['extinction'],int(r['extinct']))
        self.assertEqual(d['alive_at_end'],r['alive'])
