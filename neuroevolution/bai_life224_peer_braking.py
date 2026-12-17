"""LIFE224: experimental peer-distance braking with native protections."""
import argparse,itertools,json,math,platform,statistics
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

sim=base.sim
ARMS=('native','uniform','near_peer')
SEEDS=range(264000,264016)
DOSES=(5,12)
WORLDS=base.WORLDS

def trial(seed,world,dose,arm,seconds=240):
    state={}
    slowed=eligible=0
    cls=base.BASE_AGENT
    decide0,move0=cls.decide,cls.move_at
    def decide(a,food,snapshot,t,mode):
        decide0(a,food,snapshot,t,mode)
        me=a.state(t)
        state[me.id]=any(o.id!=me.id and math.dist(me.position,o.position)<=1.2 for o in snapshot)
    def move(a,t,**kw):
        nonlocal slowed,eligible
        body=a.w.body
        temp,sensors=sim.aq.c.thermal_sense(a.w,1.)
        _,urgency=sim.aq.c.protect(a.baseline,temp,sensors,'priority')
        if not body.prev_collision and urgency<=0:
            eligible+=1
            if arm=='uniform' or (arm=='near_peer' and state.get(a.individual.individual_id,False)):
                assert kw.get('forward_scale',1.)==1.
                kw=dict(kw,forward_scale=.65)
                slowed+=1
        return move0(a,t,**kw)
    with patch.object(cls,'decide',decide),patch.object(cls,'move_at',move):
        r=base.trial(seed,world,dose,'native',seconds)
    return dict(result=r,slowed=slowed,eligible=eligible,arm=arm)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life224-output')
    a=p.parse_args()
    if a.mode=='test':
        args=(264990,WORLDS[0],5)
        v=[trial(*args,k,24) for k in ARMS]
        assert v[0]['result']==base.trial(*args,'native',24)
        assert v[0]['slowed']==0 and v[1]['slowed']==v[1]['eligible']>0
        assert all(x['result']['founders']==v[0]['result']['founders'] and x['result']['pulses']==v[0]['result']['pulses'] for x in v)
        assert v[2]==trial(*args,'near_peer',24)
        print('LIFE224 fixtures passed')
        return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    records=[]; pairs=[]
    for seed,world,dose in itertools.product(SEEDS,WORLDS,DOSES):
        v={k:trial(seed,world,dose,k) for k in ARMS}
        n=v['native']['result']
        assert all(x['result']['founders']==n['founders'] and x['result']['pulses']==n['pulses'] for x in v.values())
        t=v['near_peer']['result']
        for control in ARMS[:2]:
            c=v[control]['result']
            pairs.append(dict(seed=seed,world=world,dose=dose,control=control,
                net=(t['gain']-t['cost'])-(c['gain']-c['cost']),gain=t['gain']-c['gain'],
                contacts=t['contacts']-c['contacts'],both_alive=int(t['alive']==2)-int(c['alive']==2),
                balanced=int(t['balanced'])-int(c['balanced'])))
        records.extend(v.values())
    assert len(records)==192 and len(pairs)==128
    means={}
    for c in ARMS[:2]:
        means[c]={}
        for metric in ('net','gain','contacts','both_alive','balanced'):
            w=[statistics.mean(r[metric] for r in pairs if r['control']==c and r['seed']==s) for s in SEEDS]
            m=statistics.mean(w);h=2.13145*statistics.stdev(w)/4
            means[c][metric]=dict(mean=m,low=m-h,high=m+h)
    summary=dict(stage=224,python=platform.python_version(),episodes=len(records),paired=means,
                 gate=dict(net_over_both=all(x['net']['low']>0 for x in means.values()),
                    gain_noninferior=all(x['gain']['low']>=-12 for x in means.values()),
                    survival_noninferior=all(x['both_alive']['low']>=-.05 for x in means.values()),
                    fewer_contacts_vs_native=means['native']['contacts']['high']<0),
                 promotion=False)
    for name,obj in [('summary.json',summary),('world-results.json',records),('paired.json',pairs)]:
        (out/name).write_text(json.dumps(obj,allow_nan=False,separators=(',',':')))

if __name__=='__main__':
    main()
