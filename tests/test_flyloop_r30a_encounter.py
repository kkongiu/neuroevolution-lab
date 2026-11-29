import math,unittest
from dataclasses import replace
from neuroevolution import flyloop_r30a_encounter as m

class EncounterTests(unittest.TestCase):
    def test_gradient(self):
        bank=m.mating.genetics.founders()
        a=m.mating.Organism(bank[0],m.mating.ReproductiveGenes(),(0.,0.),90.,40.)
        b=m.mating.Organism(bank[1],m.mating.ReproductiveGenes(),(0.,3.),90.,40.)
        w,cmd=m.motivation(a,m.mating.sectors(a,(a,b),0.,m.ANGLES))
        self.assertGreater(w,0.)
        self.assertGreater(cmd[1],.9)
        self.assertAlmostEqual(cmd[0],0.,places=7)
        w,cmd=m.motivation(a,m.mating.sectors(a,(a,b),math.pi/2,m.ANGLES))
        self.assertGreater(w,0.)
        self.assertAlmostEqual(cmd[0],1.)
        self.assertAlmostEqual(cmd[1],0.)
        self.assertEqual(m.motivation(replace(a,energy=20.),(1.,)*8),(0.,(0.,0.)))
        self.assertEqual(m.motivation(a,(1.,)*8),(0.,(0.,0.)))
    def test_determinism(self):
        for mode in m.MODES:
            a=m.episode(35100,48100,2.,90.,mode,horizon=25)
            self.assertEqual(a,m.episode(35100,48100,2.,90.,mode,horizon=25))
            self.assertGreaterEqual(a['min_distance'],.6-1e-9)
            self.assertLessEqual(a['steps'],100)
            if a['birth']:self.assertEqual(a['birth']['event']['mutations'],[])
