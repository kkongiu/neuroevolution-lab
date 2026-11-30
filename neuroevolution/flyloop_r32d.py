import json
from pathlib import Path
from neuroevolution import flyloop_r30a_lifecycle as life

def run():
    rows=[]
    for seed in (35100,42101):
        for env in (48200,48301):
            args=(seed,env,2,'pheromone')
            old=life.episode(*args,horizon=2400,live_limit=48)
            new=life.episode(*args,horizon=480,live_limit=48,physical_seconds=True)
            assert old==new
            assert new['reason']!='horizon' or new['seconds']==480
            row=dict(seed=seed,env=env,seconds=new['seconds'],supplied=new['supplied'],meals=new['meals'],
                births=len(new['births']),alive=new['alive'],deaths=len(new['deaths']),
                individuals=[dict(id=o['id'],meals=o['meals'],age=o['age'],cost=o['cost'],gain=o['gain'],alive=o['alive']) for o in new['records']])
            rows.append(row)
            print(json.dumps(row),flush=True)
    Path('clock-audit.json').write_text(json.dumps(rows))
    print('PASS: physical clock equivalence in four crossed scenarios')
if __name__=='__main__':run()
