import json,math
from pathlib import Path
from neuroevolution import flyloop_r30a_lifecycle as life

def run():
    rows=[]
    for seed in (35100,42101):
        for env in (48200,48301):
            stats={}
            def observe(t,food,agents):
                for k,p,e in agents:
                    a=stats.setdefault(k,dict(samples=0,food_samples=0,near=0,distance_sum=0.,path=0.,cells=set(),last=None))
                    a['samples']+=1
                    a['cells'].add(tuple(math.floor(x) for x in p))
                    if a['last'] is not None:a['path']+=math.dist(p,a['last'])
                    a['last']=p
                    if food:
                        d=min(math.dist(p,f) for f in food)
                        a['food_samples']+=1;a['distance_sum']+=d;a['near']+=d<=.55
            args=(seed,env,2,'pheromone')
            kw=dict(horizon=480,physical_seconds=True,live_limit=48)
            baseline=life.episode(*args,**kw)
            result=life.episode(*args,**kw,observer=observe)
            assert baseline==result
            individuals=[]
            for o in result['records']:
                a=stats.get(o['id'])
                if not a:continue
                n=a['food_samples']
                individuals.append(dict(id=o['id'],alive=o['alive'],meals=o['meals'],age=o['age'],
                    samples=a['samples'],mean_nearest_food=a['distance_sum']/n if n else None,
                    near_fraction=a['near']/n if n else None,path_sampled=a['path'],cells=len(a['cells']),
                    cost=o['cost'],gain=o['gain']))
            row=dict(seed=seed,env=env,seconds=result['seconds'],meals=result['meals'],alive=result['alive'],individuals=individuals)
            rows.append(row)
            print(json.dumps(row),flush=True)
    Path('spatial-audit.json').write_text(json.dumps(rows,allow_nan=False))
    print('PASS: observation neutrality in four scenarios')
if __name__=='__main__':run()
