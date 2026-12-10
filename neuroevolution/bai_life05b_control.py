"""LIFE05B: distinguish duration and trace normalization using exact LIFE05 Actor."""
import json,math
from neuroevolution.bai_life05 import Actor,ACTIONS
ARMS=(("random",.8,"l1"),("short",.8,"l1"),("95_l1",.95,"l1"),("95_l2",.95,"l2"),("95_peak",.95,"peak"),("99_l1",.99,"l1"),("99_l2",.99,"l2"),("99_peak",.99,"peak"))
def run():
    rows=[]
    for seed in range(7700,7712):
        for condition,block in (("constant",0),("context120",120)):
            for delay in (0,4,20,60):
                for name,lam,norm in ARMS:
                    a=Actor(seed,name!="random",lam)
                    if norm=="l2":a.trace_scale=math.sqrt((1-lam*lam)/(1-.8*.8))
                    elif norm=="peak":a.trace_scale=1.
                    correct=[];reward=[]
                    for t in range(1200):
                        sign=1 if block==0 or (t//block)%2==0 else -1
                        x=[0.]*16
                        if block:x[0]=sign
                        target=1 if sign==1 else 2
                        correct.append(int(ACTIONS.index(a.choose(x))==target))
                        r=correct[t-delay] if t>=delay else 0
                        a.feedback(r);reward.append(r)
                    rows.append(dict(seed=seed,condition=condition,delay=delay,arm=name,scale=a.trace_scale,
                        early=sum(correct[:300])/300,late=sum(correct[-300:])/300,late_reward=sum(reward[-300:])/300,
                        saturated=sum(abs(v)>=2. for w in a.w for v in w),**a.stats()))
    summary=[]
    for delay in (0,4,20,60):
        summary.append(dict(delay=delay,**{name:sum(r["late"] for r in rows if r["delay"]==delay and r["arm"]==name)/24 for name,_,_ in ARMS}))
    contrasts={}
    for arm,_,_ in ARMS[2:]:
        ds=[]
        for seed in range(7700,7712):
            a=[r["late"] for r in rows if r["seed"]==seed and r["delay"] in (20,60) and r["arm"]==arm]
            b=[r["late"] for r in rows if r["seed"]==seed and r["delay"] in (20,60) and r["arm"]=="short"]
            ds.append(sum(a)/4-sum(b)/4)
        m=sum(ds)/12;se=math.sqrt(sum((x-m)**2 for x in ds)/11/12)
        contrasts[arm]=dict(mean=m,ci=[m-2.201*se,m+2.201*se],differences=ds)
    return dict(rows=rows,summary=summary,contrasts=contrasts)
if __name__=="__main__":
    result=run()
    print("LIFE05B_CONTROL "+json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    for r in result["rows"]:print("LIFE05B_ROW "+json.dumps(r),flush=True)
