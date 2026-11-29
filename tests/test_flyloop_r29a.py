import unittest,math
from neuroevolution import flyloop_r29a as m, flyloop_food_field as f

class DistributedFoodTests(unittest.TestCase):
    def test_schedule(self):
        w=m.integrated.aq.parent.world(45100,0,90.,'adaptive_hot')
        for count in m.COUNTS:
            p=f.plan(w,45100,0,1000,count)
            self.assertEqual(p,f.plan(w,45100,0,1000,count))
            self.assertEqual(len(p),20)
            self.assertEqual(sum(q for _,_,q in p),240.)
            self.assertEqual([t for t,_,_ in p],list(range(0,4000,200)))
            self.assertEqual(len({x for _,x,_ in p}),count)
            self.assertEqual(p[0][1],w.initial_food[0])
            for _,point,_ in p:self.assertAlmostEqual(math.dist(point,w.lamp),3.5)
    def test_sensors(self):
        w=m.integrated.aq.parent.world(45100,0,90.,'adaptive_hot')
        w.body.x=w.body.y=11.;w.body.heading=0.
        eye=m.integrated.aq.r.CompoundEye()
        w.food=[]
        self.assertEqual(f.retina(w,eye),(0.,)*9)
        self.assertEqual(f.odor(w,eye),((0.,)*9,(0.,)*9))
        w.food=[(14.,10.),(14.,12.)]
        both=f.retina(w,eye);smell=f.odor(w,eye)
        w.food.reverse()
        self.assertEqual(both,f.retina(w,eye));self.assertEqual(smell,f.odor(w,eye))
        w.food.append(w.food[0])
        self.assertEqual(both,f.retina(w,eye));self.assertEqual(smell,f.odor(w,eye))
        w.food=[(14.,12.)]
        one=f.retina(w,eye)
        self.assertTrue(all(a>=b-1e-12 for a,b in zip(both,one)))
        self.assertNotEqual(both,one)
        self.assertEqual(one,f.visual.retina(w,eye,w.food[0]))
        self.assertNotEqual(f.odor(w,eye),smell)
    def test_control(self):
        m.episode(35100,'turn',45100,0,90.,'late',1)
    def test_multi(self):
        r=m.episode(35100,'turn',45100,0,90.,'late',4)
        self.assertEqual(len(r['site_counts']),4)
        self.assertEqual(r['supplied'],r['remaining']+r['meals'])
