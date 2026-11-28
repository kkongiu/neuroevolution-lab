import unittest
from neuroevolution import flyloop_r26d as t, flyloop_r24b as old

class AquariumBrakingTests(unittest.TestCase):
    def test_odor_regression(self):
        a=old.episode(35106,45100,0,'ground',100)
        b=t.episode(35106,45100,0,'odor',100)
        for k in ('steps','final_energy','thermal_damage','distance','rotation','reverse_seconds','flips','departures','returns','plan_hash','births','remaining'):
            self.assertEqual(a[k],b[k],k)
        self.assertEqual(a['meals'],[{k:m[k] for k in ('tick','energy','gain')} for m in b['meals']])
        self.assertEqual(len(a['trace']),len(b['trace']))
        for x,y in zip(a['trace'],b['trace']):
            self.assertEqual(x,{k:y[k] for k in x})
    def test_cap_and_invisible(self):
        eye=t.r.CompoundEye();z=(0.,)*9
        o=(0.,0.,.3,.5,.8,.9,.9,.8,.7)
        vision=(0.,0.,0.,0.,.5,1.,.8,0.,0.)
        for arm in ('turn','constant'):
            cmd,raw,cap,_=t.ordinary_command((.2,.1),z,z,o,vision,1.,1.,eye,arm)
            self.assertEqual(cmd,(min(raw[0],cap),raw[1]))
            self.assertEqual(raw,t.ordinary_command((.2,.1),z,z,o,vision,1.,1.,eye,'additive')[0])
            invisible=t.ordinary_command((.2,.1),z,z,o,z,1.,1.,eye,arm)
            self.assertEqual(invisible[0],invisible[1])
            self.assertEqual(invisible[2],1.)
    def test_repeat_and_supply(self):
        for arm in t.ARMS:
            a=t.episode(42100,45100,1,arm,80)
            self.assertEqual(a,t.episode(42100,45100,1,arm,80))
            self.assertEqual(a['births'],a['remaining']+len(a['meals']))
            self.assertLessEqual(a['peak_lateral'],.8+1e-9)
            for x in a['trace']:
                if x['urgency']==0.:
                    self.assertEqual(x['command'],x['ordinary_command'])
                self.assertEqual(x['ordinary_command'][1],x['raw_command'][1])
                self.assertLessEqual(x['ordinary_command'][0],x['raw_command'][0])
