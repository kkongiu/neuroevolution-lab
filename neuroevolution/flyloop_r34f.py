"""R34F-A: matched founder genetic competition; genealogical attribution is fractional for mixed parentage."""
import argparse, json
from pathlib import Path
from neuroevolution import flyloop_r33b as sim
from neuroevolution.flyloop_r34e import perturb

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=['control','variant'],required=True)
    p.add_argument('--horizon',type=int,default=300)
    a=p.parse_args()
    result=sim.episode(a.seed,48301,2,'pheromone',horizon=a.horizon,
        physical_seconds=True,live_limit=48,predators=4,rare=False,
        prey_count=12,food_multiplier=6,
        predator_genome_transform=perturb if a.arm=='variant' else None)
    species=result['species']
    predators=[r for r in result['records'] if species[r['id']]=='predator']
    ancestry={f'P-{i}':{f'P-{i}':1.0} for i in range(4)}
    for birth in result['births']:
        child=birth['child']
        if species[child]!='predator':continue
        parents=birth['parents']
        ancestry[child]={f'P-{i}':sum(ancestry[parent].get(f'P-{i}',0) for parent in parents)/2 for i in range(4)}
    # Unrelated founders have sparse ancestry maps: a missing share is zero.
    lineage={}
    for i in range(4):
        founder=f'P-{i}'
        lineage[founder]=dict(
            descendants=sum(ancestry[r['id']].get(founder, 0.0) for r in predators if r['id']!=founder),
            alive_descendants=sum(ancestry[r['id']].get(founder, 0.0) for r in predators if r['id']!=founder and r['alive']),
            founder_alive=next(r['alive'] for r in predators if r['id']==founder))
    summary=dict(seed=a.seed,arm=a.arm,seconds=result['seconds'],reason=result['reason'],
        spider_births=sum(species[b['child']]=='predator' for b in result['births']),
        spider_alive=sum(r['alive'] for r in predators),
        fly_alive=sum(r['alive'] for r in result['records'] if species[r['id']]=='prey'),
        max_spider_generation=max(r['generation'] for r in predators),
        lineage=lineage,
        mutant_founder_fraction_of_descendants=(
            lineage['P-0']['descendants']/max(1,sum(v['descendants'] for v in lineage.values()))),
        mutant_founder_fraction_of_alive_descendants=(
            lineage['P-0']['alive_descendants']/max(1,sum(v['alive_descendants'] for v in lineage.values()))))
    Path('result.json').write_text(json.dumps(summary,indent=2))
    print('R34F_RESULT '+json.dumps(summary),flush=True)

if __name__=='__main__':main()
