import json
from pathlib import Path
from neuroevolution import flyloop_r33b as sim

def run():
    rows=[]
    for seed,env in [(35100,48200),(42101,48301)]:
        for n in (0,2,4,6):
            r=sim.episode(seed,env,2,'pheromone',horizon=480,physical_seconds=True,live_limit=48,predators=n,rare=True,prey_count=12,food_multiplier=6)
            counts={sp:dict(alive=sum(o['alive'] and r['species'][o['id']]==sp for o in r['records']),births=sum(r['species'][b['child']]==sp for b in r['births'])) for sp in ('prey','predator')}
            print(json.dumps(dict(seed=seed,env=env,predators=n,seconds=r['seconds'],counts=counts,attacks=r['attacks'],loss=r['predation_loss'],supplied=r['supplied'],blocked=r['blocked_births'])),flush=True)
            rows.append(r)
    Path('pressure.json').write_text(json.dumps(rows,allow_nan=False))
if __name__=='__main__':run()
