import json
from pathlib import Path
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

def run():
    rows=[]
    for seed,env in ((35100,48200),(42101,48301)):
        for count in (0,2):
            r=life.episode(seed,env,2,'pheromone',horizon=480,physical_seconds=True,live_limit=48,predators=count,
                birth_transform=lambda a,b,c,e:mutation.transform(a,b,c,e,salt=1))
            sp=r.get('species',{o['id']:'prey' for o in r['records']})
            for b in r['births']:assert all(sp[p]==sp[b['child']] for p in b['parents'])
            summary={kind:dict(alive=sum(o['alive'] for o in r['records'] if sp[o['id']]==kind),
                births=sum(sp[b['child']]==kind for b in r['births']),
                mutations=sum(sp[b['child']]==kind and 'rare_mutation' in b['event'] for b in r['births'])) for kind in ('prey','predator')}
            print(json.dumps(dict(seed=seed,env=env,predators=count,seconds=r['seconds'],attacks=len(r.get('attacks',[])),summary=summary)),flush=True)
            rows.append(r)
    Path('arena.json').write_text(json.dumps(rows,allow_nan=False))
if __name__=='__main__':run()
