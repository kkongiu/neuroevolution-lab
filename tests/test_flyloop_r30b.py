import unittest
from neuroevolution import flyloop_r30b as r

class MutantTests(unittest.TestCase):
    def test_birth_transform(self):
        bank=r.g.founders()
        a=r.m.Organism(bank[0],r.m.ReproductiveGenes(),(10.,10.),90.,40.)
        b=r.m.Organism(bank[1],r.m.ReproductiveGenes(),(10.7,10.),90.,40.)
        classes=set()
        for i in range(100):
            pa,pb,c,e=r.m.reproduce(a,b,3001,i)
            self.assertEqual((c,e),r.transform(a,b,c,e,0,0.))
            child,event=r.transform(a,b,c,e,0,1.)
            self.assertEqual((child,event),r.transform(a,b,c,e,0,1.))
            self.assertEqual(child.energy,c.energy)
            self.assertEqual(child.id,c.id)
            v=event['rare_mutation'];locus=v['locus']
            self.assertNotEqual(v['before'],v['after'])
            classes.add(locus.split(':')[0] if ':' in locus else ('categorical' if locus in r.g.CATEGORICAL else 'continuous'))
            self.assertEqual(len(event['mutations'])+len(event.get('reproductive_mutations',[])),1)
        self.assertEqual(classes,{'neural','categorical','continuous','repro'})
    def test_zero_hook_exact(self):
        a=r.life.episode(35100,48200,2,'pheromone',horizon=200,limit=48)
        b=r.life.episode(35100,48200,2,'pheromone',horizon=200,limit=48,
            birth_transform=lambda a,b,c,e:r.transform(a,b,c,e,0,0.))
        self.assertEqual(a,b)
    def test_pedigree(self):
        bank=r.g.founders()
        from dataclasses import replace
        a=r.m.Organism(replace(bank[0],individual_id='A-0'),r.m.ReproductiveGenes(),(10.,10.),90.,40.)
        b=r.m.Organism(replace(bank[1],individual_id='A-1'),r.m.ReproductiveGenes(),(10.7,10.),90.,40.)
        _,_,c,e=r.m.reproduce(a,b,3001,0)
        c,e=r.transform(a,b,c,e,0,1.)
        v=e['rare_mutation'];locus=v['locus']
        # Explicit donor controls for transmission versus loss.
        parent_ids=tuple(sorted((c.id,a.id)));donor=parent_ids.index(c.id)
        records=[dict(id=k,alive=True,generation=j) for k,j in [('A-0',0),('A-1',0),(c.id,1),('D',2)]]
        first=dict(child=c.id,time=1.,generation=1,parents=list(e['parents']),event=e)
        for inherits in (True,False):
            d=donor if inherits else 1-donor
            event=dict(parents=parent_ids,donors=dict(neural_blocks=[d],loci={k:d for k in r.g.LOCI}),
                reproductive_donors={k:d for k in r.REPRO})
            result=r.pedigree(dict(records=records,births=[first,dict(child='D',time=32.,generation=2,parents=parent_ids,event=event)]))
            self.assertEqual(result['mutated_births'],1)
            self.assertEqual(result['transmitted_variants'],int(inherits))
            self.assertEqual(result['variants'][v['variant_id']]['final_carriers'],1+int(inherits))
    def test_live_trial(self):
        a=r.trial(35100,48200,2,'rare',0,horizon=200)
        self.assertEqual(a,r.trial(35100,48200,2,'rare',0,horizon=200))
        self.assertEqual(a['mutated_births'],len(a['variants']))
        self.assertLessEqual(a['transmitted_variants'],a['mutated_births'])
