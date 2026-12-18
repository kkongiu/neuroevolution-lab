"""LIFE248 passive spatial meal-anchor audit; no changes to agent decisions."""
import argparse,itertools,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life240_body_feedback as body
from neuroevolution import bai_life222_feasibility as base

SEEDS=range(288100,288112)
WORLDS=(54409,54421,54437)
DOSES=(3,9)
ARMS=('native','local')
H=body.H
TIMES=(20,40,60,80,100)

def rotate(x,y,a):
    return math.cos(a)*x+math.sin(a)*y, -math.sin(a)*x+math.cos(a)*y

def predict(seq,mode):
    if mode=='zero': return (0.,0.)
    x,y=body.integrate(seq,mode)
    a=H*sum(.15*round(w/.15) for _,w in seq) if mode=='quantized' else 0.
    return rotate(-x,-y,a)

def trial(seed,world,dose,arm):
    states={}; consumed=defaultdict(list)
    move0,feed0=base.BASE_AGENT.move_at,base.sim.feed
    def move(agent,t,**kw):
        k=round(t/H)
        if abs(k*H-t)<1e-8:
            b=agent.w.body
            z=(b.x,b.y,b.heading,b.speed,b.turn)
            assert all(math.isfinite(x) for x in z)
            states[agent.individual.individual_id,k]=z
        return move0(agent,t,**kw)
    def feed(agents,food,t):
        old=[a.meals for a in agents]
        out=feed0(agents,food,t)
        for a,before in zip(agents,old,strict=True):
            if a.meals>before:
                assert a.meals==before+1
                consumed[a.individual.individual_id].append(math.floor(t/H+1e-8)+1)
        return out
    with patch.object(base.BASE_AGENT,'move_at',move),patch.object(base.sim,'feed',feed):
        r=base.trial(seed,world,dose,arm,120)
    windows=[]
    for f in r['records']:
        id=f['id']; assert len(consumed[id])==f['meals']
        for t in TIMES:
            k=round(t/H)
            u=dict(id=id,t=t,status='no_sample')
            if (id,k) in states:
                a=max((i for i in consumed[id] if i<=k),default=None)
                u['status']='no_recent_anchor'
                if a is not None and 20<=k-a<=60:
                    u['status']='missing_samples'
                    if all((id,i) in states for i in range(a,k+1)):
                        q=[states[id,i] for i in range(a,k+1)]
                        seq=[z[3:] for z in q[:-1]]
                        truth=rotate(q[0][0]-q[-1][0],q[0][1]-q[-1][1],q[-1][2])
                        err={m:math.dist(truth,predict(seq,m)) for m in ('zero','speed_only','quantized')}
                        u.update(status='supported',anchor_tick=a,truth=truth,rates=seq,error=err)
            windows.append(u)
    return r,windows

def summarize(rows):
    coverage=Counter();arms=Counter();group=defaultdict(list)
    for r in rows:
        for u in r['windows']:
            coverage[u['status']]+=1
            if u['status']=='supported':
                arms[r['arm']]+=1; group[r['seed']].append(u['error'])
    errors=sorted(e['quantized'] for g in group.values() for e in g)
    q=errors[math.ceil(.9*len(errors))-1] if errors else None
    effects={}
    for m in ('zero','speed_only'):
        a={s:st.mean(e[m]-e['quantized'] for e in g) for s,g in sorted(group.items())}
        if len(a)>1:
            v=st.mean(a.values()); h=2.262*st.stdev(a.values())/math.sqrt(len(a))
            effects[m]=dict(mean=v,low=v-h,high=v+h,by_seed=a)
    gate=len(errors)>=120 and sum(len(g)>=4 for g in group.values())>=10 and min(arms[a] for a in ARMS)>=20 and q is not None and q<=.30 and len(effects)==2 and all(e['mean']>=.03 and e['low']>0 for e in effects.values())
    return dict(episodes=len(rows),coverage=coverage,by_arm=dict(arms),by_seed={s:len(g) for s,g in sorted(group.items())},p90=q,effects=effects,gate=bool(gate),promotion=False)

def test():
    assert math.dist(predict([(.1,0.)]*20,'quantized'),(-.4,0.))<1e-10
    q=[(.1,1.)]*20
    assert predict(q,'quantized')[1]>0 and predict(q,'speed_only')[1]==0
    for arm in ARMS:
        a=(288999,WORLDS[0],9,arm);r,u=trial(*a)
        assert r==base.trial(*a,120) and len(u)==10
        assert all(len(w['rates'])==round(w['t']/H)-w['anchor_tick'] for w in u if w['status']=='supported')
    print('LIFE248 fixtures passed')

def run(out):
    rows=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        match=[]
        for a in ARMS:
            r,u=trial(s,w,d,a);match.append((r['founders'],r['pulses']))
            rows.append({k:r[k] for k in ('seed','world','dose','arm','founders','pulses','records','meals','contacts','alive')}|dict(windows=u))
        assert match[0]==match[1]
    assert len(rows)==144
    out.mkdir(exist_ok=True,parents=True)
    for n,o in [('worlds',rows),('summary',summarize(rows))]:
        (out/(n+'.json')).write_text(json.dumps(o,separators=(',',':'),allow_nan=False)+'\n')
    print((out/'summary.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('--out',type=Path,default=Path('life248-output'))
    a=p.parse_args()
    test() if a.mode=='test' else run(a.out)
