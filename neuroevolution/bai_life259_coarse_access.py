"""LIFE259 sandbox. LIFE258 trial scaffold, with bearing quantization only."""
import argparse,itertools,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base
from neuroevolution import bai_life258_bounded_access as previous

sim,BASE_AGENT,INTERVAL=base.sim,base.BASE_AGENT,base.INTERVAL
BASE,REST,TOL=base.BASE,base.REST,base.TOL
balanced_at_horizon,steering=base.balanced_at_horizon,base.steering
SEEDS=range(299100,299112)
WORLDS=(55501,55529)
ARMS=('local','bounded','coarse')
SECONDS=720
RADIUS=1.5

def sector(angle):
    step=math.tau/8
    return math.floor((angle+step/2)/step)*step

def nearest(food,x,y):
    return min(food,key=lambda p:(math.hypot(p[0]-x,p[1]-y),p),default=None)

def trial(seed,world,dose,arm,seconds=SECONDS):
    offers=Counter()
    pulses=[]
    founders=None
    f=sim.enc.fields
    plan0=f.plan
    def plan(*a,**kw):
        p=tuple(plan0(*a,**kw));pulses.extend(p);return p
    def watch(phase,t,live,species,transfers):
        nonlocal founders
        if phase=='start' and t==0:
            founders=[(a.individual.individual_id,a.individual.genome.fingerprint,
                       a.w.body.x,a.w.body.y,a.w.body.heading,a.w.body.energy) for a in live]
        return ()
    class Adapter(BASE_AGENT):
        def decide(self,food,snapshot,t,mode):
            super().decide(food,snapshot,t,mode)
            b=self.w.body
            if arm=='native' or b.prev_collision:return
            aq=sim.aq
            temp,sensors=aq.c.thermal_sense(self.w,1.)
            _,urgency=aq.c.protect(self.baseline,temp,sensors,'priority')
            if urgency>0.:return
            target=nearest(food,b.x,b.y) if arm in ('bounded','coarse') else None
            distance=math.dist(target,(b.x,b.y)) if target is not None else math.inf
            if target is not None and distance<=RADIUS:
                offers[self.individual.individual_id]+=1
                x,y=target
                if distance<1e-9:
                    self.baseline=(0.,0.);return
                angle=math.atan2(y-b.y,x-b.x)-b.heading
                if arm=='coarse':angle=sector(angle)
            else:
                _,odor=f.odor(self.w,self.eye)
                x=sum(v*math.cos(h) for v,h in zip(odor,self.eye.centers))
                y=sum(v*math.sin(h) for v,h in zip(odor,self.eye.centers))
                if math.hypot(x,y)<1e-9:return
                angle=math.atan2(y,x)
            self.baseline=steering(angle)
            assert all(math.isfinite(a) and abs(a)<=1 for a in self.baseline)
    with patch.object(f,'plan',plan), patch.object(sim.m,'choices',return_value=()), \
         patch.object(sim,'Agent',BASE_AGENT if arm=='native' else Adapter):
        r=sim.episode(seed,world,INTERVAL,'off',horizon=seconds,physical_seconds=True,
                      predators=0,prey_count=2,rare=False,food_multiplier=dose,
                      food_layout='clustered',hunt_observer=watch)
    assert founders and len(founders)==2 and all(abs(x[-1]-90)<=TOL for x in founders)
    assert not r['births'] and not r['attacks'] and r['energy_topup']==0 and len(r['records'])==2
    assert 0<=r['meals']<=r['supplied']<=r['scheduled_food_units']
    assert all(abs(90-p['cost']+p['gain']-p['energy'])<=TOL and p['gain']<=12*p['meals']+TOL for p in r['records'])
    assert abs(sum(p['energy'] for p in r['records'])-r['energy'])<=TOL
    ticks=round(seconds/sim.DT)
    cost_floor=2*ticks*(BASE+REST)
    upper=12*r['scheduled_food_units']
    balanced=balanced_at_horizon(r,seconds)
    assert not (balanced and upper<cost_floor-TOL)
    return dict(seed=seed,world=world,dose=dose,arm=arm,pulses=pulses,founders=founders,
                intake_upper=upper,cost_floor=cost_floor,impossible_bound=upper<cost_floor-TOL,
                balanced=balanced,offers=dict(offers),**{k:r[k] for k in ('seconds','reason','records','alive','contacts',
                    'meals','gain','cost','energy','supplied','scheduled_food_units','trace')})

def group(s,w,t):
    g={a:trial(s,w,3,a,t) for a in ARMS}
    for r in g.values():
        for k in ('founders','pulses','scheduled_food_units'):assert r[k]==g['local'][k]
        trace=r.pop('trace')
        tail=[v for v in trace if v['time']>=t-180]
        r['tail_neutral']=r['balanced'] and len(tail)>=180 and all(
            len(v['energy'])==2 and min(v['energy'].values())>=90-TOL for v in tail)
        r['min_final']=min(y['energy'] if y['alive'] else 0. for y in r['records'])
    return g

def fixtures():
    assert sector(0.)==0. and sector(.39)==0. and sector(.40)==math.pi/4
    assert sector(-.40)==-math.pi/4
    for a in ('local','bounded'):
        assert trial(299999,WORLDS[0],3,a,40)==previous.trial(299999,WORLDS[0],3,a,40)
    group(299999,WORLDS[0],40)
    print('LIFE259 fixtures passed')

def ci(v):
    m=st.mean(v);h=2.200985*st.stdev(v)/math.sqrt(12)
    return dict(mean=m,low=m-h,high=m+h,by_seed=v)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    args=p.parse_args()
    if args.mode=='test':return fixtures()
    rows=[]; by=defaultdict(list)
    for s,w in itertools.product(SEEDS,WORLDS):
        g=group(s,w,SECONDS)
        rows.append(dict(seed=s,world=w,arms=g))
        for test,ref in (('bounded','local'),('coarse','local'),('coarse','bounded')):
            a,b=g[test],g[ref]
            for k,n in [('min_reserve',a['min_final']-b['min_final']),('meals',a['meals']-b['meals']),
                        ('net',a['energy']-b['energy']),('alive',int(a['alive']==2)-int(b['alive']==2)),
                        ('gain',a['gain']-b['gain']),('cost',a['cost']-b['cost'])]:
                by[test,ref,k,s].append(n)
    out={}
    for test,ref in (('bounded','local'),('coarse','local'),('coarse','bounded')):
        e={k:ci([st.mean(by[test,ref,k,s]) for s in SEEDS]) for k in ('min_reserve','meals','net','alive','gain','cost')}
        out[f'{test}/{ref}']=e
    cells={}
    for k in ARMS:
        g=[r['arms'][k] for r in rows]
        cells[k]=dict(episodes=len(g),both_alive=sum(x['alive']==2 for x in g),both_neutral=sum(x['balanced'] for x in g),
           tail_neutral=sum(x['tail_neutral'] for x in g),net_mean=st.mean(x['energy']-180 for x in g),
           offered=sum(bool(x['offers']) for x in g),total_offers=sum(sum(x['offers'].values()) for x in g),
           offered_seeds=len({r['seed'] for r in rows if r['arms'][k]['offers']}))
    def gain(e):
        return e['min_reserve']['mean']>=10 and e['min_reserve']['low']>0 and e['meals']['low']>0 and e['net']['low']>=-2 and e['alive']['low']>=-.05
    e=out['coarse/bounded']
    gate=all(gain(out[f'{k}/local']) for k in ('coarse','bounded')) and min(cells[k]['offered_seeds'] for k in ('coarse','bounded'))>=10 and all(
        e[k]['low']>=v for k,v in [('min_reserve',-5),('meals',-.25),('net',-2),('alive',-.05)])
    path=Path('life259-output');path.mkdir(exist_ok=True)
    s=dict(episodes=3*len(rows),groups=len(rows),effects=out,cells=cells,gate=gate,promotion=False)
    for n,obj in [('worlds',rows),('summary',s)]:
        (path/(n+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print(s)
if __name__=='__main__':main()
