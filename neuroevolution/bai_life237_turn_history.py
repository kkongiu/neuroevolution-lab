"""LIFE237: command history as a passive indicator in frozen toy controllers."""
import argparse,itertools,json,math,statistics as st
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

SEEDS={'fit':range(277000,277012),'holdout':range(277100,277112)}
LAYOUTS={'fit':(52903,52919),'holdout':(52937,52951)}
DOSES=(5,12)
ARMS=('native','local')
END=120
ANCHORS=range(10,110,10)

def sign(v):
    return int(v>=.15)-int(v<=-.15)

def feature(commands):
    assert len(commands)==5
    past={sign(q) for _,q in commands}
    return int(-1 in past and 1 in past)

def label(points):
    d=math.fsum(math.dist(a,b) for a,b in itertools.pairwise(points))
    chord=math.dist(points[0],points[-1])
    return int(d>=.10 and chord<=.50*d),d,chord

def trial(s,w,d,arm):
    states={}
    cls=base.BASE_AGENT
    original=cls.move_at
    def move(a,t,**kwargs):
        k=round(t)
        if abs(k-t)<1e-7:
            b=a.w.body
            f,q=a.baseline
            assert all(math.isfinite(x) for x in (b.x,b.y,f,q))
            states[a.individual.individual_id,k]=((b.x,b.y),(f,q))
        return original(a,t,**kwargs)
    with patch.object(cls,'move_at',move):
        r=base.trial(s,w,d,arm,END)
    items=[]
    for a in r['records']:
        pid=a['id']
        for t in ANCHORS:
            if (pid,t) not in states: continue
            hist=[states[pid,k][1] for k in range(t-5,t)]
            f,q=states[pid,t][1]
            has_end=all((pid,k) in states for k in range(t,t+6))
            y,total,chord=label([states[pid,k][0] for k in range(t,t+6)]) if has_end else (0,None,None)
            items.append(dict(pid=pid,t=t,turn=q,forward=f,history=hist,reversal=feature(hist),
                              complete=has_end,total=total,chord=chord,y=y))
    return r,items

def cell(arm,r):
    return arm,int(r['t']>=60),int(abs(r['turn'])>=.30),int(r['forward']>=.5)

def probabilities(fit,hold):
    n,y,u,v=(Counter() for _ in range(4))
    for k,r in fit:
        h=r['reversal'];z=r['y']
        n[k]+=1;y[k]+=z;u[k,h]+=1;v[k,h]+=z
    ret=[]
    for k,r in hold:
        h=r['reversal']
        p0=(y[k]+1)/(n[k]+2)
        ok=min(u[k,0],u[k,1])>=12
        p1=(v[k,h]+8*p0)/(u[k,h]+8) if ok else p0
        z=r['y']
        ret.append(dict(p0=p0,p1=p1,supported=ok,delta=(p0-z)**2-(p1-z)**2))
    tab=[[list(k),n[k],y[k],*[j[k,h] for h in (0,1) for j in (u,v)]] for k in sorted(n)]
    return ret,tab

def run(out):
    rows=[];obs={x:[] for x in SEEDS}
    for split,seeds in SEEDS.items():
        for s,w,d in itertools.product(seeds,LAYOUTS[split],DOSES):
            prev=None
            for arm in ARMS:
                r,items=trial(s,w,d,arm)
                scenery=r['founders'],r['pulses']
                if prev is not None:assert prev==scenery
                prev=scenery
                rows.append(dict(split=split,**{k:r[k] for k in ('seed','world','dose','arm','records','founders','pulses','seconds','alive','contacts','gain','cost','meals')},windows=items))
                for u in items:obs[split].append((cell(arm,u),u,s))
    vals,table=probabilities([(k,u) for k,u,_ in obs['fit']],[(k,u) for k,u,_ in obs['holdout']])
    for (_,u,_),v in zip(obs['holdout'],vals,strict=True):u.update(v)
    by=[st.mean(u['delta'] for _,u,s in obs['holdout'] if s==seed) for seed in SEEDS['holdout']]
    avg=st.mean(by);h=2.200985*st.stdev(by)/math.sqrt(len(by))
    ho=[u for _,u,_ in obs['holdout']]
    support=sum(u['supported'] for u in ho)/len(ho)
    report=dict(episodes=len(rows),fit=len(obs['fit']),holdout=len(ho),holdout_events=sum(u['y'] for u in ho),
        missing=sum(not u['complete'] for u in ho),reversal=sum(u['reversal'] for u in ho),support=support,
        brier_delta_ci=[avg,avg-h,avg+h],by_seed=by,
        gate=support>=.25 and avg>=.01 and avg-h>0,promotion=False)
    assert len(rows)==192
    out.mkdir(exist_ok=True,parents=True)
    for k,x in [('worlds',rows),('fit',table),('summary',report)]:
        (out/(k+'.json')).write_text(json.dumps(x,allow_nan=False,separators=(',',':')))
    print(json.dumps(report))

def test():
    assert feature([(1,.2),(1,-.2),(1,0),(1,.05),(1,-.1)])==1
    assert feature([(1,-.2)]*5)==0
    assert label([(0,0),(1,0),(0,0)])[0]==1
    assert label([(0,0),(.01,0),(0,0)])[0]==0
    assert label([(0,0),(1,0),(2,0)])[0]==0
    a=('native',0,0,0)
    pred,_=probabilities([(a,dict(reversal=g,y=g)) for g in (0,1) for _ in range(12)],
                        [(a,dict(reversal=1,y=1)),(('local',0,0,0),dict(reversal=0,y=0))])
    assert pred[0]['p1']>pred[0]['p0'] and pred[0]['supported']
    assert pred[1]['p0']==pred[1]['p1']==.5 and not pred[1]['supported']
    for arm in ARMS:
        args=(277999,52903,5,arm)
        r,items=trial(*args)
        assert r==base.trial(*args,END) and items and all(len(u['history'])==5 for u in items)
    print('LIFE237 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life237-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
