"""R34E: matched founder perturbation at neural locus 357, not proof of allele fitness."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from neuroevolution import flyloop_r33b as sim

LOCUS=357
DELTA=0.28214426438765283-0.2948556089417111

def perturb(genome,index):
    # Only one founder changes; all ecological RNG streams remain matched.
    if index!=0:return genome
    weights=list(genome.neural)
    assert len(weights)>LOCUS
    weights[LOCUS]+=DELTA
    return replace(genome,neural=tuple(weights))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=('control','variant'),required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--horizon',type=int,default=300)
    a=p.parse_args()
    hook=perturb if a.arm=='variant' else None
    r=sim.episode(a.seed,48301,2,'pheromone',horizon=a.horizon,
        physical_seconds=True,live_limit=48,predators=4,
        rare=False,prey_count=12,food_multiplier=6,
        predator_genome_transform=hook)
    records=r['records']
    summary=dict(seed=a.seed,arm=a.arm,horizon=a.horizon,seconds=r['seconds'],reason=r['reason'],
        initial_spiders=4,initial_flies=12,variant_locus='neural:357',
        variant_delta=DELTA,
        spider_alive=sum(x['alive'] for x in records if r['species'][x['id']]=='predator'),
        fly_alive=sum(x['alive'] for x in records if r['species'][x['id']]=='prey'),
        spider_births=sum(r['species'][x['child']]=='predator' for x in r['births']),
        fly_births=sum(r['species'][x['child']]=='prey' for x in r['births']),
        spider_max_generation=max(x['generation'] for x in records if r['species'][x['id']]=='predator'),
        spider_founder_alive=next(x['alive'] for x in records if x['id']=='P-0'),
        spider_founder_energy=next(x['energy'] for x in records if x['id']=='P-0'),
        predation_loss=r['predation_loss'])
    Path(a.out).write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
