import json,math
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

def run():
    rows=[]
    def save(row):
        rows.append(row);print(json.dumps(row),flush=True)
        Path("short-ecology.json").write_text(json.dumps(rows,allow_nan=False))
    original=life.enc.fields.plan
    for seed,env in ((35100,48200),(42101,48301)):
        descendants=[]
        def transform(a,b,c,e):
            c,e=mutation.transform(a,b,c,e,salt=1)
            descendants.append((c.individual.generation,c.individual.genome,c.genes))
            return c,e
        for n in (2,20):
            stats=[0,0,0,0,0,0.]
            def observe(t,food,agents):
                for i,(_,p,energy) in enumerate(agents):
                    stats[0]+=1
                    if not food:continue
                    stats[1]+=1
                    d=min(math.dist(p,f) for f in food)
                    stats[5]+=d
                    if d<=.55:
                        stats[2]+=1
                        if energy<95:stats[3]+=1
                        if any(j!=i and math.dist(p,q)<1.2 for j,(_,q,_) in enumerate(agents)):stats[4]+=1
            r=life.episode(seed,env,2,"pheromone",horizon=240,physical_seconds=True,
                live_limit=96,prey_count=n,observer=observe,birth_transform=transform)
            save(dict(test="AC",seed=seed,env=env,n=n,alive=r["alive"],meals=r["meals"],
                supplied=r["supplied"],contacts=r["contacts"],samples=stats[0],food_samples=stats[1],
                near=stats[2],near_hungry=stats[3],near_crowded=stats[4],
                mean_distance=stats[5]/max(1,stats[1])))
        # Compare inherited genomes in identical founder slot, with reproduction disabled
        # through a two-individual live cap. Select earliest highest generation, not performance.
        if not descendants:
            save(dict(test="B",seed=seed,status="no offspring"));continue
        generation,g,genes=max(descendants,key=lambda x:x[0])
        for label,override in (("founder",None),("descendant",(g,genes))):
            r=life.episode(seed,env,2,"pheromone",horizon=120,physical_seconds=True,
                live_limit=2,founder_override=override)
            o=next(x for x in r["records"] if x["id"]=="A-0")
            save(dict(test="B",seed=seed,env=env,label=label,source_generation=generation if override else 0,
                meals=o["meals"],cost=o["cost"],gain=o["gain"],alive=o["alive"],death=o["death"],
                genome=o["genome"],seconds=r["seconds"]))
if __name__=="__main__":run()
