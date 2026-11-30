import argparse,json
from pathlib import Path
from neuroevolution import flyloop_r33b as sim

def run(seed,env,n,horizon):
    out=Path('coevolution.json')
    r=sim.episode(seed,env,2,'pheromone',horizon=horizon,physical_seconds=True,live_limit=48,predators=n,rare=True,prey_count=12,food_multiplier=6)
    counts={}
    for sp in ('prey','predator'):
        records=[o for o in r['records'] if r['species'][o['id']]==sp]
        births=[b for b in r['births'] if r['species'][b['child']]==sp]
        counts[sp]=dict(alive=sum(o['alive'] for o in records),births=len(births),max_generation=max((o['generation'] for o in records),default=0),mutations=sum(len(b['event']['mutations']) for b in births))
    out.write_text(json.dumps(r,allow_nan=False))
    print(json.dumps(dict(seed=seed,env=env,predators=n,seconds=r['seconds'],reason=r['reason'],counts=counts,blocked=r['blocked_births'],loss=r['predation_loss'])),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','env','predators'):p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--horizon',type=int,default=7200)
    a=p.parse_args();run(a.seed,a.env,a.predators,a.horizon)
