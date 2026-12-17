"""LIFE232: paired one-shot intervention in the native simulated controller."""
import argparse,itertools,json,math,statistics as st
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

SEEDS=range(272000,272012)
WORLDS=(51307,51407)
DOSES=(5,12)
START,STOP,END=50,60,90
FOCAL='A-0'
T95=2.200985

def trial(s,w,d,pulse):
    counts=Counter()
    cls=base.BASE_AGENT
    original=cls.move_at
    def move(a,t,**kw):
        if pulse and a.individual.individual_id==FOCAL and START<=t<STOP:
            temp,sensors=base.sim.aq.c.thermal_sense(a.w,1.)
            _,urgency=base.sim.aq.c.protect(a.baseline,temp,sensors,'priority')
            if not a.w.body.prev_collision and urgency<=0:
                assert kw.get('forward_scale',1.)==1.
                kw=dict(kw,forward_scale=.65)
                counts['damped']+=1
                assert counts['damped']<=200
        return original(a,t,**kw)
    with patch.object(cls,'move_at',move):
        r=base.trial(s,w,d,'native',END)
    snaps={round(x['time']):x['energy'].get(FOCAL,0.) for x in r['trace'] if abs(round(x['time'])-x['time'])<1e-6}
    focal=next(x for x in r['records'] if x['id']==FOCAL)
    dead_before=focal['death'] is not None and focal['death']<=START
    before=0. if dead_before else snaps[START]
    trend=None if dead_before else before-snaps[START-10]
    joint_ticks=round(min([r['seconds']]+[x['death'] for x in r['records'] if x['death'] is not None])/base.sim.DT)
    assert joint_ticks>0 and 0<=r['contacts']<=2*joint_ticks
    return {'r':{k:v for k,v in r.items() if k!='trace'},'damped':counts['damped'],'eligible':not dead_before,
            'before':before,'trend':trend,'focal':focal,'contact_rate':r['contacts']/(2*joint_ticks)}

def contrast(a,b):
    ar,br=a['r'],b['r']
    assert ar['pulses']==br['pulses'] and ar['founders']==br['founders']
    assert (a['eligible'],a['before'],a['trend'])==(b['eligible'],b['before'],b['trend'])
    if not a['eligible']: assert b['damped']==0 and ar==br
    return dict(seed=ar['seed'],world=ar['world'],dose=ar['dose'],eligible=a['eligible'],trend=a['trend'],
        focal_energy=b['focal']['energy']-a['focal']['energy'],
        pair_net=(br['gain']-br['cost'])-(ar['gain']-ar['cost']),
        gain=br['gain']-ar['gain'],both=int(br['alive']==2)-int(ar['alive']==2),
        contacts=br['contacts']-ar['contacts'], contact_rate=b['contact_rate']-a['contact_rate'],damped=b['damped'])

def interval(rows,k):
    means=[st.mean(p[k] for p in rows if p['seed']==s) for s in SEEDS]
    m=st.mean(means);h=T95*st.stdev(means)/math.sqrt(len(means))
    return dict(mean=m,low=m-h,high=m+h)

def run(out):
    rows=[];pairs=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        a,b=[trial(s,w,d,p) for p in (False,True)]
        rows.extend([a|{'arm':'native'},b|{'arm':'pulse'}])
        pairs.append(contrast(a,b))
    assert len(rows)==96 and len(pairs)==48
    effects={k:interval(pairs,k) for k in ('focal_energy','pair_net','gain','both','contacts','contact_rate')}
    splits={}
    for name,pred in [('falling',lambda t:t<-3),('other',lambda t:t>=-3)]:
        rr=[p for p in pairs if p['trend'] is not None and pred(p['trend'])]
        splits[name]={'n':len(rr),'seeds':len({p['seed'] for p in rr}),
            'focal_mean':st.mean(p['focal_energy'] for p in rr) if rr else None}
    gate={'focal_benefit':effects['focal_energy']['low']>0 and effects['focal_energy']['mean']>=2,
          'pair_net_ni':effects['pair_net']['low']>=-5,'survival_ni':effects['both']['low']>=-.05,
          'contact_rate_ni':effects['contact_rate']['high']<=.015}
    result=dict(episodes=96,eligible=sum(p['eligible'] for p in pairs),pulse_received=sum(p['damped']>0 for p in pairs),
        intervals=effects,pretreatment_trend=splits,gate=gate,followup=all(gate.values()),promotion=False)
    out.mkdir(parents=True,exist_ok=True)
    for k,v in [('summary',result),('worlds',rows),('paired',pairs)]:
        (out/(k+'.json')).write_text(json.dumps(v,allow_nan=False))
    print(json.dumps(result))

def test():
    args=(272991,WORLDS[0],5)
    native,pulse=[trial(*args,p) for p in (False,True)]
    old=base.trial(*args,'native',END)
    assert native['r']=={k:v for k,v in old.items() if k!='trace'}
    c=contrast(native,pulse)
    assert native['damped']==0 and c['eligible'] and 0<c['damped']<=200
    blocked=trial(272990,WORLDS[0],5,True)
    assert blocked["eligible"] and blocked["damped"]==0
    assert pulse==trial(*args,True)
    print('LIFE232 fixtures passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life232-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
