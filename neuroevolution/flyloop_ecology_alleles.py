import json
from dataclasses import fields,replace,asdict
from pathlib import Path
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

def run():
    seed,env=42101,48301
    descendants=[]
    def transform(a,b,c,e):
        c,e=mutation.transform(a,b,c,e,salt=1)
        descendants.append((c.individual.generation,c.individual.genome,c.genes))
        return c,e
    for n in (2,20):
        life.episode(seed,env,2,"pheromone",horizon=240,physical_seconds=True,
            live_limit=96,prey_count=n,birth_transform=transform)
    generation,g,genes=max(descendants,key=lambda x:x[0])
    f=replace(life.enc.dna.founder(seed,"turn",True),satiety_enabled=True,
        satiety_threshold=50.,satiety_sensitivity=.06)
    fg=life.m.ReproductiveGenes()
    assert g.fingerprint=="ef079cf747fb3fc48c7c1be9820eaf4faf49874dec8b6db4c22509f0f40d2906"
    changes=[]
    for group,a,b in (("genome",f,g),("reproductive",fg,genes)):
        for field in fields(a):
            k=field.name;x,y=getattr(a,k),getattr(b,k)
            if x!=y:changes.append((group,k,x,y))
    print(json.dumps(dict(generation=generation,changes=[dict(group=t,field=k,before=x,after=y) for t,k,x,y in changes])),flush=True)
    cases=[("founder",f,fg),("descendant",g,genes)]
    for t,k,x,y in changes:
        if t=="genome":
            cases.extend([(k+":add",replace(f,**{k:y}),fg),(k+":revert",replace(g,**{k:x}),genes)])
        else:
            cases.extend([(k+":add",f,replace(fg,**{k:y})),(k+":revert",g,replace(genes,**{k:x}))])
    rows=[]
    for environment in (48301,48200):
        for label,genome,repro in cases:
            r=life.episode(seed,environment,2,"pheromone",horizon=120,physical_seconds=True,
                live_limit=2,founder_override=(genome,repro))
            o=next(x for x in r["records"] if x["id"]=="A-0")
            row=dict(env=environment,case=label,meals=o["meals"],gain=o["gain"],cost=o["cost"],alive=o["alive"],energy=o["energy"])
            rows.append(row);print(json.dumps(row),flush=True)
            Path("allele-audit.json").write_text(json.dumps(dict(changes=changes,rows=rows),allow_nan=False))
if __name__=="__main__":run()
