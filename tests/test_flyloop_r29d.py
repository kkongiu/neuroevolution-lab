import unittest,json
from unittest.mock import patch
from neuroevolution import flyloop_r29d as m

def fake_life(g,case):
    energy=float(int(g.fingerprint[:4],16)%100)
    return dict(survived=energy>10,meals=[{}]*int(energy//10),thermal_damage=0.,
        final_energy=energy,metabolic_cost=120.,distance=30.,first_meal_restricted=15.)

class LongSelectionTests(unittest.TestCase):
    def test_restore(self):
        pop=m.s.initial(2803)
        self.assertEqual(pop,m.restore([x.record() for x in pop]))
        self.assertTrue({c[0] for c in m.FRESH}.isdisjoint({c[0] for c in m.s.TRAIN+m.s.HOLDOUT}))
    def test_checkpoint(self):
        with patch.object(m.s,'life',fake_life):
            pilot=m.s.run(2803,'selected_clone')
            a=m.advance(2803,'selected_clone',10,pilot=pilot)
            b=m.advance(2803,'selected_clone',10,pilot=pilot)
            self.assertEqual(m.s.genetics.canonical(a),m.s.genetics.canonical(b))
            restored=json.loads(m.s.genetics.canonical(a))
            c=m.advance(2803,'selected_clone',20,previous=restored)
            self.assertEqual(len(c['history']),20)
            self.assertEqual(c['history'][:10],restored['history'][:10])
            self.assertTrue(c['pilot_exact'])
            self.assertEqual(len(c['population']),48)
