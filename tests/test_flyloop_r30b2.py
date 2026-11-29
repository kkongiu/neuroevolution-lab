import unittest
from neuroevolution import flyloop_r30b2 as a

class VariantAuditTests(unittest.TestCase):
    def test_reconstruct(self):
        f=a.founders(35100)
        p,q=[a.m.Organism(i,g,(10.+.7*j,10.),90.,40.) for j,(i,g) in enumerate(f.values())]
        _,_,c,e=a.m.reproduce(p,q,3001,0)
        child,event=a.source.transform(p,q,c,e,0,1.)
        birth=dict(child=child.id,time=1.,generation=1,parents=list(e['parents']),event=event)
        records=[dict(id=o.id,genome=o.individual.genome.fingerprint,alive=True,generation=o.individual.generation)
            for o in (p,q,child)]
        row=dict(seed=35100,env=48200,interval=2,rep=0,births=[birth],records=records)
        row.update(a.source.pedigree(row))
        row=a.g.canonical(row)
        import json
        v=a.reconstruct(json.loads(row))[0]
        self.assertEqual(v['mutant'],json.loads(child.individual.genome.encode()))
        self.assertEqual(v['original'],json.loads(c.individual.genome.encode()))
    def test_no_change(self):
        i,g=a.founders(35100)['A-0']
        r=a.life.episode(35100,48200,2,'pheromone',horizon=100)
        s=a.life.episode(35100,48200,2,'pheromone',horizon=100,founder_override=(i.genome,g))
        self.assertEqual(r,s)
