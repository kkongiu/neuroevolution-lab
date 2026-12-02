import itertools,json,math
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

def run():
    rows=[]
    original=life.enc.fields.plan
    for (seed,env),n,interval,sites in itertools.product(
            ((35100,48200),(42101,48301)),(2,20),(1,2),(4,8)):
        stats=dict(samples=0,near=0,distance=0.,food_samples=0)
        def observe(t,food,agents):
            for _,p,e in agents:
                stats["samples"]+=1
                if food:
                    d=min(math.dist(p,f) for f in food)
                    stats["food_samples"]+=1
                    stats["distance"]+=d
                    stats["near"]+=d<=.55
        def plan(w,environment,index,horizon,count):
            return original(w,environment,index,horizon,sites)
        with patch.object(life.enc.fields,"plan",plan):
            r=life.episode(seed,env,interval,"pheromone",horizon=480,
                physical_seconds=True,live_limit=96,prey_count=n,predators=0,
                observer=observe,birth_transform=lambda a,b,c,e:mutation.transform(a,b,c,e,salt=1))
        k=stats["food_samples"]
        m=dict(seed=seed,env=env,initial=n,interval=interval,sites=sites,
            seconds=r["seconds"],reason=r["reason"],alive=r["alive"],
            births=len(r["births"]),deaths=len(r["deaths"]),peak=r["peak"],
            supplied=r["supplied"],meals=r["meals"],food_use=r["meals"]/max(1,r["supplied"]),
            cost=r["cost"],gain=r["gain"],energy=r["energy"],max_generation=r["max_generation"],
            contacts=r["contacts"],mean_nearest_food=stats["distance"]/k if k else None,
            near_fraction=stats["near"]/k if k else None,food_samples=k)
        assert r["alive"]==n+len(r["births"])-len(r["deaths"])
        rows.append(dict(metrics=m,episode=r))
        print(json.dumps(m),flush=True)
        Path("factorial-ecology.json").write_text(json.dumps(rows,allow_nan=False))
    assert len(rows)==16
if __name__=="__main__":run()
