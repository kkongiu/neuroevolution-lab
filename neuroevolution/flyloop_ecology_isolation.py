import json,argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

CASES=((35100,48301,20),(42101,48200,10),(53102,48301,40),(42101,48301,20))
def run(index):
    seed,env,n=CASES[index]
    original=life.enc.fields.plan
    placement=life.placement
    failed=[]
    def place(c,a,b,live):
        p=placement(c,a,b,live)
        if p is None:failed.append(dict(parents=[a.id,b.id],live=len(live)))
        return p
    def plan(w,e,i,h,count):return original(w,e,i,h,8)
    def transform(a,b,c,e):return mutation.transform(a,b,c,e,salt=1)
    with patch.object(life.enc.fields,"plan",plan),patch.object(life,"placement",place):
        r=life.episode(seed,env,1,"pheromone",horizon=3600,physical_seconds=True,
            live_limit=96,prey_count=n,birth_transform=transform)
    parents=Counter(p for e in r["births"] for p in e["parents"])
    singleton=next((x["time"] for x in r["trace"] if x["alive"]==1),None)
    last_birth=r["births"][-1]["time"] if r["births"] else None
    summary=dict(seed=seed,env=env,n=n,alive=r["alive"],reason=r["reason"],
        first_singleton=singleton,last_birth=last_birth,causes=dict(Counter(d["cause"] for d in r["deaths"])),
        survivors=[dict(o,parent_events=parents[o["id"]]) for o in r["records"] if o["alive"]],
        offspring=len(r["births"]),fed=r["offspring_fed"],mature=r["offspring_mature"],
        reproduced=r["offspring_reproduced"],blocked=r["blocked_births"],placement_failed=len(failed),
        cap_blocked=r["blocked_births"]-len(failed))
    print(json.dumps(summary),flush=True)
    Path(f"isolation-{index}.json").write_text(json.dumps(dict(summary=summary,episode=r,failed=failed),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",type=int,required=True);run(p.parse_args().case)
