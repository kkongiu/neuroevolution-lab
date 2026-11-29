import unittest,math
from neuroevolution import flyloop_energy_curves as e

class EnergyCurveTests(unittest.TestCase):
    def test_curves(self):
        for mode in e.MODES:
            self.assertEqual(e.capacity(0,mode),0.)
            self.assertEqual(e.capacity(100,mode),1.)
            values=[e.capacity(x/10,mode) for x in range(1001)]
            self.assertTrue(all(0<=x<=1 for x in values))
            self.assertEqual(values,sorted(values))
        self.assertAlmostEqual(e.capacity(10,'linear'),1/3)
        self.assertAlmostEqual(e.capacity(10,'moderate'),math.sqrt(1/3))
        self.assertEqual(e.capacity(10,'late'),1.)
        self.assertEqual(e.capacity(2,'late'),.4)
    def test_commands(self):
        for mode in e.MODES:
            a=e.Audit(mode)
            self.assertEqual(a.command((.8,-.5),90.),(.8,-.5))
            self.assertEqual(a.command((.8,-.5),0.),(0.,-0.))
            f=e.capacity(3.,mode)
            self.assertEqual(a.command((-.8,.5),3.),(-.8*f,.5*f))
    def test_bench(self):
        rows=[e.bench(5.,(1.,0.),mode) for mode in e.MODES]
        self.assertLess(rows[1]['speed'],rows[2]['speed'])
        self.assertLess(rows[2]['speed'],rows[3]['speed'])
        self.assertLess(rows[3]['speed'],rows[0]['speed'])
    def test_old_audit(self):
        for mode,oldmode in (('baseline','baseline'),('linear','fatigue')):
            a=e.Audit(mode);b=e.old.Audit(oldmode)
            for energy in (0.,1.,10.,25.,30.,90.):
                self.assertEqual(a.command((-.7,.4),energy),b.command((-.7,.4),energy) if energy>0 else (0.,0.))
            e.episode(35100,'turn',45100,0,10.,mode)
