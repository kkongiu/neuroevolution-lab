import math,unittest
from neuroevolution import flyloop_r27a as t

class InertialTests(unittest.TestCase):
    def test_rest(self):
        self.assertEqual(t.InertialSensor(0.,0.).sample(0.,0.,0.,0.,.05),t.Reading(0.,0.,0.))
    def test_acceleration_and_braking(self):
        sensor=t.InertialSensor(0.,0.)
        self.assertEqual(sensor.sample(.5,0.,0.,0.,.5),t.Reading(1.,0.,0.))
        self.assertEqual(sensor.sample(0.,0.,0.,0.,.5),t.Reading(-1.,0.,0.))
        self.assertEqual(sensor.sample(-.5,0.,0.,0.,.5),t.Reading(-1.,0.,0.))
    def test_body_frame(self):
        r=t.InertialSensor(0.,0.).sample(0.,1.,math.pi/2,0.,.5)
        self.assertAlmostEqual(r.forward_acceleration,2.)
        self.assertAlmostEqual(r.lateral_acceleration,0.)
        r=t.InertialSensor(0.,0.).sample(1.,0.,math.pi/2,0.,.5)
        self.assertAlmostEqual(r.forward_acceleration,0.)
        self.assertAlmostEqual(r.lateral_acceleration,-2.)
    def test_rotation_without_translation_acceleration(self):
        self.assertEqual(t.InertialSensor(1.,0.).sample(1.,0.,math.pi/2,2.,.05),t.Reading(0.,0.,2.))
    def test_circle(self):
        for yaw in (-.5,.5):
            dt=.05;angle=yaw*dt;v=.8
            r=t.InertialSensor(v,0.).sample(v*math.cos(angle),v*math.sin(angle),angle,yaw,dt)
            self.assertAlmostEqual(r.forward_acceleration,v*(1.-math.cos(angle))/dt)
            self.assertAlmostEqual(r.lateral_acceleration,v*math.sin(angle)/dt)
            self.assertAlmostEqual(r.lateral_acceleration,v*yaw,places=3)
            self.assertEqual(r.yaw_rate,yaw)
    def test_abrupt_stop(self):
        r=t.InertialSensor(1.,0.).sample(0.,0.,0.,0.,.05)
        self.assertEqual(r.forward_acceleration,-20.)
    def test_invalid_interval(self):
        with self.assertRaises(ValueError):
            t.InertialSensor(0.,0.).sample(0.,0.,0.,0.,0.)
    def test_motor_bench(self):
        for model in ('ground','air'):
            rest=t.bench(model,'rest')
            self.assertTrue(all(v==0. for v in rest['peaks'].values()))
            straight=t.bench(model,'straight')
            self.assertGreater(straight['peaks']['forward_acceleration'],0.)
            self.assertEqual(straight['peaks']['lateral_acceleration'],0.)
            self.assertEqual(straight['peaks']['yaw_rate'],0.)
            self.assertGreater(t.bench(model,'turn_1.0_1')['peaks']['lateral_acceleration'],0.)
    def test_aquarium_unchanged(self):
        for arm in t.aquarium.ARMS:
            observer=t.GroundObserver()
            base=t.aquarium.episode(35106,45100,0,arm,80)
            sensed=t.aquarium.episode(35106,45100,0,arm,80,observer=observer)
            self.assertEqual(base,sensed)
            self.assertEqual(len(observer.trace),base['steps'])
