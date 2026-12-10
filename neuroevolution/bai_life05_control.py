"""LIFE05 controlled temporal credit diagnostic, independent of ecology."""
import json,math
from neuroevolution.bai_life05 import Actor,ACTIONS

def run():
    rows=[]
    for seed in range(7600,7616):
        for condition,block in (("constant",0),("context20",20),("context120",120)):
            for delay in (0,4,20,60):
                for name,lam in (("random",.8),("80",.8),("95",.95),("99",.99)):
                    a=Actor(seed,name!="random",lam);correct=[];reward=[]
                    for t in range(1200):
                        sign=1 if block==0 or (t//block)%2==0 else -1
                        x=[0.]*16
                        if block:x[0]=sign
                        target=1 if sign==1 else 2
                        idx=ACTIONS.index(a.choose(x))
                        correct.append(int(idx==target))
                        r=correct[t-delay] if t>=delay else 0
                        a.feedback(r);reward.append(r)
                    rows.append(dict(seed=seed,condition=condition,delay=delay,arm=name,
                                     early=sum(correct[:300])/300,late=sum(correct[-300:])/300,
                                     late_reward=sum(reward[-300:])/300,**a.stats()))
    summary=[]
    for condition in ("constant","context20","context120"):
        for delay in (0,4,20,60):
            summary.append(dict(condition=condition,delay=delay,**{name:sum(r["late"] for r in rows if r["condition"]==condition and r["delay"]==delay and r["arm"]==name)/16 for name in ("random","80","95","99")}))
    contrasts={}
    for arm in ("95","99"):
        ds=[]
        for seed in range(7600,7616):
            a=[r["late"] for r in rows if r["seed"]==seed and r["delay"] in (20,60) and r["arm"]==arm]
            b=[r["late"] for r in rows if r["seed"]==seed and r["delay"] in (20,60) and r["arm"]=="80"]
            ds.append(sum(a)/6-sum(b)/6)
        m=sum(ds)/16;se=math.sqrt(sum((x-m)**2 for x in ds)/15/16)
        contrasts[arm]=dict(mean=m,ci=[m-2.131*se,m+2.131*se],differences=ds)
    return dict(rows=rows,summary=summary,contrasts=contrasts)

if __name__=="__main__":
    result=run()
    print("LIFE05_CONTROL "+json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    # Print each row individually, avoiding runner line-length truncation.
    for r in result["rows"]:print("LIFE05_CONTROL_ROW "+json.dumps(r),flush=True)
