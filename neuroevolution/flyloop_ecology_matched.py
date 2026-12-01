import json
from pathlib import Path
from neuroevolution import flyloop_r32d_reference as ref
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

def run():
    rows=[]
    for seed,env in ((35100,48200),(42101,48301)):
        for interval in (2,):
            for name,engine,n,p in (
                ("R32D-reference",ref,2,0),("R33C-matched",life,2,0),
                ("R33C-density10",life,10,0),("R33C-density20",life,20,0),
                ("R33C-predator20",life,20,1)):
                kw=dict(horizon=480,physical_seconds=True,live_limit=96,
                        birth_transform=lambda a,b,c,e:mutation.transform(a,b,c,e,salt=1))
                if engine is life: kw.update(prey_count=n,predators=p)
                r=engine.episode(seed,env,interval,"pheromone",**kw)
                species=r.get("species",{})
                metrics=dict(case=name,seed=seed,env=env,interval=interval,initial_prey=n,
                    initial_predators=p,seconds=r["seconds"],reason=r["reason"],
                    alive=r["alive"],prey_alive=sum(bool(o["alive"]) and species.get(o["id"],"prey")=="prey" for o in r["records"]),
                    births=len(r["births"]),deaths=len(r["deaths"]),peak=r["peak"],
                    supplied=r["supplied"],meals=r["meals"],cost=r["cost"],gain=r["gain"],
                    energy=r["energy"],max_generation=r["max_generation"],
                    blocked_births=r["blocked_births"],contacts=r["contacts"],
                    attacks=len(r.get("attacks",[])))
                rows.append(dict(metrics=metrics,episode=r))
                print(json.dumps(metrics),flush=True)
                Path("matched-ecology.json").write_text(json.dumps(rows,allow_nan=False))
            a,b=rows[-5:-3]
            assert a["episode"]==b["episode"],"matched reference divergence"
    assert len(rows)==10
if __name__=="__main__":run()
