from neuroevolution import flyloop_r30a as m, flyloop_r30b as mutation
from dataclasses import asdict
import json

def run():
    bank=m.genetics.founders()
    genes=m.ReproductiveGenes(threshold=75.,cooldown=50.)
    a=m.Organism(bank[0],genes,(0.,0.),90.,40.)
    b=m.Organism(bank[1],genes,(.65,0.),90.,40.)
    counts={}
    for seed in range(1000):
        _,_,c,e=m.reproduce(a,b,seed,0)
        child,event=mutation.transform(a,b,c,e,salt=1)
        assert (child,event)==mutation.transform(a,b,c,e,salt=1)
        if 'rare_mutation' not in event:
            assert child==c
            continue
        locus=event['rare_mutation']['locus']
        counts[locus]=counts.get(locus,0)+1
        assert event['reproductive_genes']==asdict(child.genes)
        assert not m.available(child)
    assert counts
    print(json.dumps(dict(births=1000,mutations=sum(counts.values()),loci=counts)))
if __name__=='__main__':run()
