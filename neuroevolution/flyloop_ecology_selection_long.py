import json, argparse, math
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

def run(seed,env):
    rows=[]
    original=life.enc.fields.plan
    for seed,env in ((seed,env),):
        for n in (2,10,20,40):
            alleles={f"A-{i}":("constant" if i%2 else "turn") for i in range(n)}
            transmission=Counter()
            snapshots=[]
            def transform(a,b,c,e):
                c,e=mutation.transform(a,b,c,e,salt=1)
                k=c.individual.genome.brake
                alleles[c.id]=k
                transmission["/".join(sorted((alleles[a.id],alleles[b.id])))+"->"+k]+=1
                return c,e
            def observe(t,food,agents):
                if round(t)%60==0 and abs(t-round(t))<1e-8:
                    snapshots.append(dict(time=t,counts=dict(Counter(alleles[k] for k,_,_ in agents))))
            def plan(w,environment,index,horizon,count):
                return original(w,environment,index,horizon,8)
            with patch.object(life.enc.fields,"plan",plan):
                r=life.episode(seed,env,1,"pheromone",horizon=3600,physical_seconds=True,
                    live_limit=96,prey_count=n,birth_transform=transform,observer=observe)
            parents=Counter(p for e in r["births"] for p in e["parents"])
            groups={}
            for o in r["records"]:
                k=alleles[o["id"]];key=(o["generation"],k)
                a=groups.setdefault(key,dict(n=0,alive=0,meals=0,cost=0.,gain=0.,exposure=0.,parent_events=0))
                a["n"]+=1;a["alive"]+=o["alive"];a["meals"]+=o["meals"]
                a["cost"]+=o["cost"];a["gain"]+=o["gain"]
                a["exposure"]+=(o["death"] if o["death"] is not None else r["seconds"])-o["born"]
                a["parent_events"]+=parents[o["id"]]
            row=dict(seed=seed,env=env,initial=n,seconds=r["seconds"],reason=r["reason"],
                final=dict(Counter(alleles[o["id"]] for o in r["records"] if o["alive"])),
                generations=[dict(generation=g,allele=k,**a) for (g,k),a in sorted(groups.items())],
                transmission=dict(transmission),snapshots=snapshots,genome_diversity=len({o["genome"] for o in r["records"] if o["alive"]}),peak=r["peak"],blocked_births=r["blocked_births"])
            rows.append(row);print(json.dumps(row),flush=True)
            Path(f"selection-{seed}-{env}.json").write_text(json.dumps(rows,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--env",type=int,required=True);a=p.parse_args();run(a.seed,a.env)
