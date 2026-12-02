import json
from pathlib import Path
from neuroevolution import flyloop_r33b as s

def run():
    energy=24.; prey=100.; loss=0.
    while energy<75.:
        d=s.predation_debit(energy,prey)
        assert d>0
        energy+=.75*d;prey-=d;loss+=.25*d
    assert abs(124.-energy-prey-loss)<1e-8
    assert s.predation_debit(85.,100.)==0
    print('feeding reachability PASS',energy,flush=True)
    for seed,env,n in [(35100,48200,0),(42101,48200,6),(42101,48301,4)]:
        path=Path(f'telemetry-{seed}-{env}-{n}.jsonl')
        with path.open('w') as f:
            def checkpoint(row):
                f.write(json.dumps(row)+'\n');f.flush()
            r=s.episode(seed,env,2,'pheromone',horizon=480,physical_seconds=True,live_limit=48,predators=n,rare=True,prey_count=12,food_multiplier=6,checkpoint=checkpoint)
        Path(f'ecosystem-{seed}-{env}-{n}.json').write_text(json.dumps(r,allow_nan=False))
        print(json.dumps(dict(seed=seed,env=env,predators=n,seconds=r['seconds'],births=len(r['births']),predator_generation=max((o['generation'] for o in r['records'] if r['species'][o['id']]=='predator'),default=0))),flush=True)
if __name__=='__main__':run()
