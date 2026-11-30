"""R33C: controlled predator/prey initial density experiment."""
import json
from pathlib import Path
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

SCENARIOS = ((20,0),(10,1),(20,1),(40,1),(20,2))
REPLICATES = ((35100,48200),(42101,48301),(53102,48402))

def run():
    results=[]
    for seed,env in REPLICATES:
        for prey,predators in SCENARIOS:
            r=life.episode(seed,env,prey,'pheromone',horizon=900,
                physical_seconds=True,live_limit=96,predators=predators,
                birth_transform=lambda a,b,c,e:mutation.transform(a,b,c,e,salt=1))
            species=r.get('species',{o['id']:'prey' for o in r['records']})
            summary={kind:{
                'alive':sum(bool(o['alive']) for o in r['records'] if species[o['id']]==kind),
                'births':sum(species[b['child']]==kind for b in r['births']),
                'mutations':sum(species[b['child']]==kind and 'rare_mutation' in b['event'] for b in r['births'])
            } for kind in ('prey','predator')}
            item={'seed':seed,'env':env,'initial_prey':prey,'initial_predators':predators,
                  'seconds':r['seconds'],'attacks':len(r.get('attacks',[])),
                  'summary':summary}
            print(json.dumps(item),flush=True)
            results.append({'metrics':item,'episode':r})
    Path('ecology.json').write_text(json.dumps(results,allow_nan=False))
    assert len(results)==15

if __name__=='__main__':
    run()
