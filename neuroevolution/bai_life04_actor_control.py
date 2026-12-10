"""Positive control for exact LIFE04 actor, no ecological input."""
import json
from neuroevolution.bai_life04 import Actor,ACTIONS
def run():
    rows=[]
    for seed in range(7500,7516):
        for condition in ("constant","context","delay4"):
            for learn in (False,True):
                a=Actor(seed,learn);correct=[];rewards=[];queue=[]
                for t in range(1200):
                    sign=1 if (t//20)%2==0 else -1
                    x=[0.]*16
                    if condition!="constant":x[0]=sign
                    target=1 if condition=="constant" or sign==1 else 2
                    idx=ACTIONS.index(a.choose(x))
                    r=int(idx==target);correct.append(r);queue.append(r)
                    actual=queue[t-4] if condition=="delay4" and t>=4 else (0 if condition=="delay4" else r)
                    a.feedback(actual);rewards.append(actual)
                rows.append(dict(seed=seed,condition=condition,learn=learn,early=sum(correct[:300])/300,
                                 late=sum(correct[-300:])/300,early_reward=sum(rewards[:300])/300,
                                 late_reward=sum(rewards[-300:])/300,**a.stats()))
    summary={}
    for c in ("constant","context","delay4"):
        summary[c]={str(learn):{k:sum(r[k] for r in rows if r["condition"]==c and r["learn"]==learn)/16
                                for k in ("early","late","early_reward","late_reward","max_weight")} for learn in (False,True)}
        summary[c]["paired_late_gain"]=[next(r["late"] for r in rows if r["condition"]==c and r["seed"]==seed and r["learn"])-next(r["late"] for r in rows if r["condition"]==c and r["seed"]==seed and not r["learn"]) for seed in range(7500,7516)]
    return dict(rows=rows,summary=summary)
if __name__=="__main__":
    result=run()
    print("ACTOR_CONTROL "+json.dumps(result,sort_keys=True),flush=True)
