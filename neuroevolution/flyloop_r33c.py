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
            r=life.episode(seed,env,2,'pheromone',horizon=900,
                physical_seconds=True,live_limit=96,predators=predators,prey_count=prey,
                birth_transform=lambda a,b,c,e:mutation.transform(a,b,c,e,salt=1))
            species=r.get('species',{o['id']:'prey' for o in r['records']})
            assert sum(o['generation']==0 and species[o['id']]=='prey' for o in r['records'])==prey
            assert sum(o['generation']==0 and species[o['id']]=='predator' for o in r['records'])==predators
            assert r['interval']==2
            summary={kind:{
                'alive':sum(bool(o['alive']) for o in r['records'] if species[o['id']]==kind),
                'births':sum(species[b['child']]==kind for b in r['births']),
                'mutations':sum(species[b['child']]==kind and bool(b['event']['mutations']) for b in r['births'])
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
