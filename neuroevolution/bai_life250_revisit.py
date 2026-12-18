"""LIFE250: simulated one-shot meal-anchor revisit vs two controls."""
import argparse,itertools,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life248_meal_anchor as anchor
from neuroevolution import bai_life222_feasibility as base

SEEDS=range(290100,290112)
WORLDS=(54601,54617,54629)
DOSES=(3,9)
ARMS=('native','local')
VARIANTS=('intact','memory','sham')
DT=base.sim.DT
H=anchor.H
FOCAL='A-0'
PULSE=4

def relative(v,rates):
    x,y=anchor.body.integrate(rates,'quantized')
    a=H*sum(.15*round(w/.15) for _,w in rates)
    return anchor.rotate(v[0]-x,v[1]-y,a)

def trial(key,variant):
    cls=base.BASE_AGENT
    move0,feed0=cls.move_at,base.sim.feed
    hist={}; meals=[];snap=[];counts=Counter()
    target=None; trigger=None; stopped=False
    def move(a,t,**kw):
        nonlocal target,trigger,stopped
        if a.individual.individual_id!=FOCAL:return move0(a,t,**kw)
        b=a.w.body;k=round(t/H)
        if abs(k*H-t)<1e-8:
            hist[k]=(b.speed,b.turn)
            if int(t) in anchor.TIMES and abs(t-int(t))<1e-8:
                last=max((i for i in meals if i<=k),default=None)
                v=None
                if last is not None and 20<=k-last<=60 and all(i in hist for i in range(last,k+1)):
                    v=anchor.predict([hist[i] for i in range(last,k)],'quantized')
                snap.append(dict(t=int(t),last=last,target=v,energy=b.energy,prev_collision=bool(b.prev_collision)))
                if trigger is None and v is not None and math.hypot(*v)>=.10:
                    trigger=int(t); target=v
                    if variant=='sham':target=anchor.rotate(*v,math.pi/2*(1 if key[0]%2 else -1))
        if variant=='intact' or trigger is None or t>=trigger+PULSE or stopped:return move0(a,t,**kw)
        now=math.floor(t/H+1e-8); start=round(trigger/H)
        q=relative(target,[hist[i] for i in range(start,now)])
        if math.hypot(*q)<.10:
            stopped=True;counts['reached_at_tick']=round(t/DT)
            return move0(a,t,**kw)
        counts['seen']+=1
        c=base.sim.aq.c;temp,sensors=c.thermal_sense(a.w,1.)
        _,urgency=c.protect(a.baseline,temp,sensors,'priority')
        if b.prev_collision or urgency>0:
            counts['blocked']+=1;return move0(a,t,**kw)
        old=a.baseline
        try:
            a.baseline=base.steering(math.atan2(q[1],q[0]))
            counts['applied']+=1
            return move0(a,t,**kw)
        finally:a.baseline=old

    def feed(agents,food,t):
        a=next((x for x in agents if x.individual.individual_id==FOCAL),None)
        before=a.meals if a else 0
        z=feed0(agents,food,t)
        if a is not None and a.meals>before:
            assert a.meals==before+1
            meals.append(math.floor(t/H+1e-8)+1)
            if trigger is not None and trigger<=t<trigger+8:counts['focal_meals8']+=1
        return z

    with patch.object(cls,'move_at',move),patch.object(base.sim,'feed',feed):
        r=base.trial(*key,seconds=120)
    assert counts['seen']==counts['applied']+counts['blocked']<=round(PULSE/DT)
    assert len(meals)==next(p['meals'] for p in r['records'] if p['id']==FOCAL)
    seconds=min([r['seconds'],*(p['death'] for p in r['records'] if p['death'] is not None)])
    assert seconds>0
    return dict(world={k:v for k,v in r.items() if k!='trace'},snap=snap,time=trigger,
                counts=dict(counts),contact_rate=r['contacts']/(2*round(seconds/DT)))

def pair(trials):
    a=trials['intact'];stamp=a['time']
    for n,b in trials.items():
        assert b['time']==stamp
        assert all(b['world'][k]==a['world'][k] for k in ('founders','pulses'))
        if stamp is None:assert b==a
        else:assert [x for x in b['snap'] if x['t']<=stamp]==[x for x in a['snap'] if x['t']<=stamp]

def summarize(rows):
    a=defaultdict(list);exposure=defaultdict(set);offered=0;applied=Counter()
    for r in rows:
        t=r['memory'];w=t['world'];s=w['seed'];offered+=t['time'] is not None
        for n in ('memory','sham'):
            ticks=r[n]['counts'].get('applied',0);applied[n]+=ticks
            if ticks:exposure[n].add((s,w['world'],w['dose'],w['arm']))
        for n in ('intact','sham'):
            c=r[n];x=c['world']
            for f,v in dict(pair_net=(w['gain']-w['cost'])-(x['gain']-x['cost']),
                    meals=w['meals']-x['meals'],both=int(w['alive']==2)-int(x['alive']==2),
                    contact_rate=t['contact_rate']-c['contact_rate'],focal_meals8=t['counts'].get('focal_meals8',0)-c['counts'].get('focal_meals8',0)).items():a[n,f,s].append(v)
    e={}
    for n in ('intact','sham'):
        e[n]={}
        for f in ('pair_net','meals','both','contact_rate','focal_meals8'):
            z=[st.mean(a[n,f,s]) for s in SEEDS];m=st.mean(z);h=2.200985*st.stdev(z)/math.sqrt(len(z))
            e[n][f]=dict(mean=m,low=m-h,high=m+h,by_seed=z)
    active={n:len(exposure[n]) for n in ('memory','sham')}
    seeds={n:len({k[0] for k in exposure[n]}) for n in ('memory','sham')}
    gate=min(active.values())>=24 and min(seeds.values())>=10 and all(v['pair_net']['mean']>=1 and v['pair_net']['low']>0 and v['meals']['low']>=-.25 and v['both']['low']>=-.05 and v['contact_rate']['high']<=.015 for v in e.values())
    return dict(groups=len(rows),episodes=3*len(rows),offered=offered,active=active,active_seeds=seeds,applied_ticks=applied,effects=e,gate=gate,promotion=False)

def test():
    assert math.dist(relative((1.,0.),[(.1,0.)]*20),(.6,0.))<1e-10
    for arm in ARMS:
        key=(290999,WORLDS[0],9,arm);rows={a:trial(key,a) for a in VARIANTS};pair(rows)
        world,windows=anchor.trial(*key);x=rows['intact']
        assert x['world']=={k:v for k,v in world.items() if k!='trace'}
        eligible=[w['t'] for w in windows if w['id']==FOCAL and w['status']=='supported' and math.hypot(*anchor.predict(w['rates'],'quantized'))>=.10]
        assert x['time']==min(eligible,default=None)
        if arm=='local':assert rows['memory']['counts']['applied']>0
    # Plain dicts omit counters for absent or fully blocked interventions.
    reg=[]
    for seed in SEEDS:
        w=dict(seed=seed,world=1,dose=3,arm='local',gain=0,cost=0,meals=0,alive=2)
        r={n:dict(world=w,time=None,counts={},contact_rate=0.) for n in VARIANTS}
        reg.append(r)
    z=summarize(reg)
    assert z['active']==dict(memory=0,sham=0) and not z['gate']
    reg[0]['memory']['counts']={'applied':1,'focal_meals8':1}
    z=summarize(reg)
    assert z['active']==dict(memory=1,sham=0) and not z['gate']
    assert z['effects']['intact']['focal_meals8']['mean']==1/len(SEEDS)
    print('LIFE250 estimator, intact identity and sparse-counter fixtures passed')

def run(out):
    data=[]
    for k in itertools.product(SEEDS,WORLDS,DOSES,ARMS):
        r={a:trial(k,a) for a in VARIANTS};pair(r);data.append(r)
    assert len(data)==144
    out.mkdir(exist_ok=True,parents=True)
    for n,v in [('summary',summarize(data)),('worlds',data)]:
        (out/(n+'.json')).write_text(json.dumps(v,allow_nan=False,separators=(',',':'))+'\n')
    print((out/'summary.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'));p.add_argument('--out',type=Path,default=Path('life250-output'))
    a=p.parse_args()
    test() if a.mode=='test' else run(a.out)
