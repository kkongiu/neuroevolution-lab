"""LIFE249 passive current-food labels at remembered and control endpoints."""
import argparse,itertools,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life248_meal_anchor as anchor
from neuroevolution import bai_life222_feasibility as base

SEEDS=range(289100,289112)
WORLDS=(54503,54521,54557)
ARMS=('native','local')
DOSES=(3,9)
R=.55

def endpoints(x,y,h,v,g,food):
    p=complex(x,y); orientation=complex(math.cos(h),math.sin(h))
    a=complex(*v); b=complex(*g)
    distances={n:min((abs(complex(*f)-(p+orientation*q)) for f in food),default=None)
               for n,q in zip(('memory','left','right','opposite','stay','exact'),(a,1j*a,-1j*a,-a,0j,b),strict=True)}
    return distances

def trial(key):
    obs={}; poses={}
    move0,run0=base.BASE_AGENT.move_at,base.sim.episode
    def move(agent,t,**kw):
        if round(t) in anchor.TIMES and abs(t-round(t))<1e-8:
            b=agent.w.body
            poses[round(t),agent.individual.individual_id]=(b.x,b.y,b.heading)
        return move0(agent,t,**kw)
    def watch(t,food,agents):
        if round(t) in anchor.TIMES and abs(t-round(t))<1e-8:
            assert round(t) not in obs
            obs[round(t)]=(food,{id:xy for id,xy,_ in agents})
    def episode(*a,**kw):
        assert kw.get('observer') is None
        return run0(*a,**kw,observer=watch)
    with patch.object(base.sim,'episode',episode),patch.object(base.BASE_AGENT,'move_at',move):
        r,w=anchor.trial(*key)
    for u in w:
        if u['status']!='supported':continue
        t,id=u['t'],u['id'];food,snapshot=obs[t]
        x,y,h=poses[t,id];assert (x,y)==tuple(snapshot[id])
        v=anchor.predict(u.pop('rates'),'quantized')
        g=u.pop('truth');u.pop('error')
        d=endpoints(x,y,h,v,g,food)
        y={n:int(a is not None and a<=R) for n,a in d.items()}
        u.update(target=v,truth=g,estimate_range=math.hypot(*v),food_count=len(food),distances=d,hits=y)
    return r,w

def summarize(rows):
    coverage=Counter();arms=Counter();group=defaultdict(list);counts=Counter()
    for r in rows:
        for u in r['windows']:
            coverage[u['status']]+=1
            if u['status']!='supported':continue
            y=u['hits'];arms[r['arm']]+=1;group[r['seed']].append(y)
            counts.update(y)
            counts.update(target_only=int(y['memory'] and not y['stay']),stay_only=int(y['stay'] and not y['memory']))
    effects={}
    for n in ('stay','rotated'):
        z={s:st.mean(y['memory']-(y[n] if n=='stay' else (y['left']+y['right']+y['opposite'])/3) for y in g)
           for s,g in sorted(group.items())}
        if len(z)>1:
            m=st.mean(z.values());h=2.262*st.stdev(z.values())/math.sqrt(len(z))
            effects[n]=dict(mean=m,low=m-h,high=m+h,by_seed=z)
    gate=coverage['supported']>=120 and sum(len(g)>=4 for g in group.values())>=10 and min(arms[a] for a in ARMS)>=20 and len(effects)==2 and all(e['mean']>=.05 and e['low']>0 for e in effects.values())
    return dict(episodes=len(rows),coverage=coverage,by_arm=dict(arms),by_seed={s:len(g) for s,g in sorted(group.items())},counts=counts,effects=effects,gate=bool(gate),promotion=False)

def test():
    assert endpoints(1,1,math.pi/2,(1,0),(1,0),[(1,2)])['memory']<1e-9
    for arm in ARMS:
        key=(289999,WORLDS[0],9,arm);r,u=trial(key);r0,w=anchor.trial(*key)
        assert r0==r and [a['status'] for a in u]==[a['status'] for a in w]
        assert any(a['status']=='supported' for a in u)
    print('LIFE249 fixtures passed')

def run(out):
    rows=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        matched=[]
        for a in ARMS:
            r,u=trial((s,w,d,a));matched.append((r['founders'],r['pulses']))
            rows.append({k:r[k] for k in ('seed','world','dose','arm','founders','pulses','records','meals','contacts','alive')}|dict(windows=u))
        assert matched[0]==matched[1]
    assert len(rows)==144
    out.mkdir(exist_ok=True,parents=True)
    for n,o in [('worlds',rows),('summary',summarize(rows))]:
        (out/(n+'.json')).write_text(json.dumps(o,separators=(',',':'),allow_nan=False)+'\n')
    print((out/'summary.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('--out',type=Path,default=Path('life249-output'))
    a=p.parse_args()
    test() if a.mode=='test' else run(a.out)
