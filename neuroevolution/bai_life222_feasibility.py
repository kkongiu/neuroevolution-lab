"""LIFE222: bounded native-energy feasibility sweep."""
import argparse, itertools, json, math, platform, statistics, time
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim
from neuroevolution.bai_life221_native_energy_audit import BASE, REST
BASE_AGENT=sim.Agent
SEEDS=range(262000,262012)
WORLDS=(49157,49271)
DOSES=(1,5,12)
ARMS=('native','local','witness')
SECONDS=240
INTERVAL=20
TOL=1e-6

def steering(angle):
    err=math.atan2(math.sin(angle),math.cos(angle))
    return max(0.,math.cos(err)),math.tanh(3*err)

def balanced_at_horizon(r,seconds):
    return (r['reason']=='horizon' and abs(r['seconds']-seconds)<=TOL
            and all(p['alive'] and p['energy']>=90-TOL for p in r['records']))

def trial(seed,world,dose,arm,seconds=SECONDS):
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
            if arm=='witness':
                if not food:return
                x,y=min(food,key=lambda p:(math.hypot(p[0]-b.x,p[1]-b.y),p))
                if math.hypot(x-b.x,y-b.y)<1e-9:
                    self.baseline=(0.,0.);return
                angle=math.atan2(y-b.y,x-b.x)-b.heading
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
                balanced=balanced,**{k:r[k] for k in ('seconds','reason','records','alive','contacts',
                    'meals','gain','cost','energy','supplied','scheduled_food_units','trace')})

def summarize(rows,elapsed):
    ix={(r['seed'],r['world'],r['dose'],r['arm']):r for r in rows}
    keys=set(itertools.product(SEEDS,WORLDS,DOSES,ARMS))
    assert len(rows)==len(ix)==len(keys)==216 and set(ix)==keys
    results={}
    for s,w,d,a in keys:
        v=ix[s,w,d,a];n=ix[s,w,d,'native'];low=ix[s,w,DOSES[0],'native']
        assert v['founders']==n['founders']==low['founders']
        assert v['pulses']==n['pulses']==low['pulses'] and v['intake_upper']==n['intake_upper']
    for w,d in itertools.product(WORLDS,DOSES):
        arms={}
        for a in ARMS:
            rr=[ix[s,w,d,a] for s in SEEDS]
            arms[a]=dict(balanced=sum(r['balanced'] for r in rr),bound_impossible=sum(r['impossible_bound'] for r in rr),
                         survived_both=sum(r['alive']==2 for r in rr),mean_intake=statistics.mean(r['gain'] for r in rr),
                         mean_net=statistics.mean(r['gain']-r['cost'] for r in rr),
                         mean_contacts=statistics.mean(r['contacts'] for r in rr))
        results[f'{w}/{d}']=arms
    return dict(stage=222,trials=len(rows),results=results,checks=dict(grid=True,matched=True,conservation=True,
                bounds=True),promotion=False,compute=dict(seconds=elapsed,python=platform.python_version(),
                libc=platform.libc_ver(),platform=platform.platform()))

def test():
    endpoint=dict(reason='horizon',seconds=240.,records=[dict(alive=True,energy=90.),dict(alive=True,energy=91.)])
    assert balanced_at_horizon(endpoint,240.)
    assert not balanced_at_horizon(dict(endpoint,seconds=239.95),240.)
    assert not balanced_at_horizon(dict(endpoint,records=[dict(alive=True,energy=89.),dict(alive=True,energy=91.)]),240.)
    assert not balanced_at_horizon(dict(endpoint,reason='extinction'),240.)
    assert steering(0.)==(1.,0.)
    assert steering(math.pi)[0]==0.
    fixed=[trial(262900,WORLDS[0],5,a,24) for a in ARMS]
    assert all(x['founders']==fixed[0]['founders'] and x['pulses']==fixed[0]['pulses'] for x in fixed)
    assert fixed[2]==trial(262900,WORLDS[0],5,'witness',24)
    assert trial(262900,WORLDS[0],1,'native',24)['intake_upper']<fixed[0]['intake_upper']
    print('LIFE222 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life222-output');args=p.parse_args()
    if args.mode=='test':test()
    else:
        start=time.perf_counter();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
        rows=[trial(*k) for k in itertools.product(SEEDS,WORLDS,DOSES,ARMS)]
        summary=summarize(rows,time.perf_counter()-start)
        for fname,obj in [('world-ledgers.json',rows),('summary.json',summary)]:
            (out/fname).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
        print(json.dumps(summary,allow_nan=False))
