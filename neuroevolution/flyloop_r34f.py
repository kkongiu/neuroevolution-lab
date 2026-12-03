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
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--energy-floor',action='store_true')
    modes.add_argument('--survival-floor',action='store_true')
    modes.add_argument('--mating-gate-only',action='store_true')
    p.add_argument('--reproduction-budget',choices=['default','cost','reserve'],default='default')
    a=p.parse_args()
    if a.reproduction_budget!='default' and not a.mating_gate_only:
        p.error('sensitivity uses a common contact-gate bypass')
    cost=2. if a.reproduction_budget=='cost' else sim.m.OVERHEAD
    reserve=12. if a.reproduction_budget=='reserve' else sim.m.MIN_RESERVE
    result=sim.episode(a.seed,48301,2,'pheromone',horizon=a.horizon,
        physical_seconds=True,live_limit=48,predators=4,rare=False,
        prey_count=12,food_multiplier=6,predator_energy_floor=a.energy_floor,
        predator_survival_floor=a.survival_floor,predator_mating_gate_only=a.mating_gate_only,
        predator_reproduction_cost=cost,predator_reproduction_reserve=reserve,
        predator_genome_transform=perturb if a.arm=='variant' else None)
    species=result['species']
    predators=[r for r in result['records'] if species[r['id']]=='predator']
    ancestry={f'P-{i}':{f'P-{i}':1.0} for i in range(4)}
    spider_births=[b for b in result['births'] if species[b['child']]=='predator']
    first_birth_by_parent={}
    for birth in spider_births:
        for parent in birth['parents']:
            first_birth_by_parent.setdefault(parent,birth['time'])
    horizon_end=result['seconds']
    def age_at_exit(r):
        return (r['death'] if r['death'] is not None else horizon_end)-r['born']
    def reached_maturity(r):
        return age_at_exit(r)>=sim.m.MATURITY-1e-9
    for birth in spider_births:
        child=birth['child']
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
    stages={}
    for founder in ancestry.keys() & {'P-0','P-1','P-2','P-3'}:
        founder_record=next(r for r in predators if r['id']==founder)
        offspring=[r for r in predators if r['id']!=founder and ancestry[r['id']].get(founder,0.0)>0]
        maturity_mass=sum(ancestry[r['id']].get(founder,0.0) for r in offspring if reached_maturity(r))
        reproduced_mass=sum(ancestry[r['id']].get(founder,0.0) for r in offspring if r['id'] in first_birth_by_parent)
        assert 0<=reproduced_mass<=maturity_mass<=lineage[founder]['descendants']
        stages[founder]=dict(
            founder_death_s=founder_record['death'],
            founder_first_birth_s=first_birth_by_parent.get(founder),
            direct_births=sum(founder in b['parents'] for b in spider_births),
            born_mass=lineage[founder]['descendants'],
            mature_mass=maturity_mass,
            reproduced_mass=reproduced_mass,
            alive_mass=lineage[founder]['alive_descendants'],
            individuals=[dict(id=r['id'],generation=r['generation'],parents=r['parents'],
                ancestry=ancestry[r['id']].get(founder,0.0),born_s=r['born'],death_s=r['death'],
                mature=reached_maturity(r),first_birth_s=first_birth_by_parent.get(r['id']),
                alive_at_stop=r['alive']) for r in offspring])
    summary=dict(energy_floor=a.energy_floor,survival_floor=a.survival_floor,mating_gate_only=a.mating_gate_only,
        reproduction_budget=a.reproduction_budget,reproduction_cost=cost,reproduction_reserve=reserve,
        relaxed_budget_births=result['relaxed_budget_births'],threshold_bypass_births=result['threshold_bypass_births'],energy_topup=result['energy_topup'],
        energy_topup_individuals=result['energy_topup_individuals'],energy_topup_ticks=result['energy_topup_ticks'],
        blocked_births=result['blocked_births'],contacts=result['contacts'],genealogy_stages=stages,maturity_seconds=sim.m.MATURITY,seed=a.seed,arm=a.arm,seconds=result['seconds'],reason=result['reason'],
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
