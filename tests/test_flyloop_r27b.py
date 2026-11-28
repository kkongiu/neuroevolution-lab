import unittest
from neuroevolution import flyloop_r27b as t
from neuroevolution.flyloop_r27a import Reading

class ReflexTests(unittest.TestCase):
    def test_nominal(self):
        for model in ('ground','air'):
            for case in ('straight','pivot','turn_0.5_1','alternating'):
                base,_=t.bench(model,case,'none',False)
                active,count=t.bench(model,case,'none',True)
                self.assertEqual(base,active)
                self.assertEqual(count,0)
    def test_yaw_correction_sign(self):
        c=t.Reflex();c.reset(0.,0.)
        self.assertEqual(c.command((.6,0.)),(.6,0.))
        p=c.prediction
        c.feedback(Reading(p.forward_acceleration,p.lateral_acceleration,p.yaw_rate+.5))
        self.assertLess(c.command((.6,0.))[1],0.)
    def test_accelerometer_never_boosts(self):
        c=t.Reflex();c.reset(0.,0.);c.command((.5,0.))
        p=c.prediction
        c.feedback(Reading(p.forward_acceleration+2.,p.lateral_acceleration+2.,p.yaw_rate))
        cmd=c.command((.5,0.))
        self.assertLess(cmd[0],.5)
        self.assertGreaterEqual(cmd[0],0.)
        self.assertEqual(c.command((-.5,0.))[0],-.5)
    def test_protection_and_contact(self):
        c=t.Reflex();c.reset(.2,0.)
        c.yaw_error=2.;c.angle_error=.6;c.lateral_error=2.
        self.assertEqual(c.command((.7,-.9),True),(.7,-.9))
        c.feedback(Reading(0.,0.,-.3),.1)
        self.assertEqual(c.yaw_error,0.)
        self.assertEqual(c.angle_error,0.)
        self.assertEqual(c.command((.7,-.9)),(.7,-.9))
        c.feedback(Reading(0.,0.,0.),0.,True)
        self.assertEqual(c.yaw_error,0.)
        self.assertEqual(c.reference.v,0.)
    def test_bounded_output(self):
        c=t.Reflex();c.reset(0.,0.)
        c.yaw_error=100.;c.angle_error=100.;c.lateral_error=100.
        out=c.command((.1,.9))
        self.assertTrue(0.<=out[0]<=.1)
        self.assertTrue(-1.<=out[1]<=1.)
    def test_aquarium_nominal(self):
        for arm in ('turn','constant'):
            base=t.aquarium.episode(35106,45100,0,arm,80)
            ctrl=t.GroundReflex()
            active=t.aquarium.episode(35106,45100,0,arm,80,reflex=ctrl)
            self.assertEqual(base,active)
            self.assertEqual(ctrl.updates,0)
