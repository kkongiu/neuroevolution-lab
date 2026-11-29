import unittest,math
from neuroevolution import flyloop_r29b as m

class FoodSpacingTests(unittest.TestCase):
    def test_plan(self):
        for env,layout in m.CONTEXTS:
            w=m.integrated.aq.parent.world(env,layout,10.,'adaptive_hot')
            original=m.fields.plan(w,env,layout,1000,2)
            self.assertEqual(original,m.plan(w,env,layout,1000,180,'regular'))
            for angle in m.ANGLES:
                regular=m.plan(w,env,layout,1000,angle,'regular')
                delayed=m.plan(w,env,layout,1000,angle,'alternating')
                self.assertEqual(len(regular),20)
                self.assertEqual(sum(q for _,_,q in delayed),240.)
                self.assertEqual(regular[0],original[0])
                self.assertEqual([p for _,p,_ in regular],[p for _,p,_ in delayed])
                self.assertEqual([p==w.initial_food[0] for _,p,_ in original],[p==w.initial_food[0] for _,p,_ in regular])
                self.assertEqual([t for t,_,_ in delayed],[200*i+100*(i%2) for i in range(20)])
                sites=tuple(set(p for _,p,_ in regular))
                self.assertEqual(len(sites),2)
                self.assertAlmostEqual(math.dist(*sites),7*math.sin(math.radians(angle)/2))
                for p in sites:
                    self.assertAlmostEqual(math.dist(p,w.lamp),3.5)
                    self.assertFalse(w.blocked(*p))
    def test_episode(self):
        a=m.episode(35100,'turn',45100,0,10.,'late',180,'regular')
        b=m.episode(35100,'turn',45100,0,10.,'late',60,'alternating')
        for r in (a,b):
            self.assertEqual(r['supplied'],r['remaining']+r['meals'])
            self.assertAlmostEqual(r['initial_energy']-r['cost']+r['gain'],r['final_energy'])
