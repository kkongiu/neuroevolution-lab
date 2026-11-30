import json
from pathlib import Path
from neuroevolution import flyloop_r33b as sim
from neuroevolution import flyloop_r30a_lifecycle as base

def run():
    rows=[]
    for seed,env in [(35100,48200),(42101,48301)]:
        kw=dict(horizon=480,physical_seconds=True,live_limit=48)
        args=(seed,env,2,'pheromone')
        control=base.episode(*args,**kw)
        for n,rare in [(0,False),(2,False),(2,True)]:
            r=sim.episode(*args,**kw,predators=n,rare=rare)
            if n==0:
                for k in ('trace','births','records','meals','energy','seconds'):assert r[k]==control[k],k
            counts={sp:dict(alive=sum(o['alive'] and r['species'][o['id']]==sp for o in r['records']),births=sum(r['species'][b['child']]==sp for b in r['births'])) for sp in ('prey','predator')}
            print(json.dumps(dict(seed=seed,env=env,predators=n,rare=rare,seconds=r['seconds'],counts=counts,attacks=r['attacks'],loss=r['predation_loss'])),flush=True)
            rows.append(r)
    Path('coexistence.json').write_text(json.dumps(rows,allow_nan=False))
if __name__=='__main__':run()
