"""LIFE215: opt-in simulated ecology bridge; original FlyLoop stays unchanged."""
import argparse, json, math, statistics as st
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim

BASE=sim.Agent
ENVS=(48200,48301)
CONDITIONS=('steady','flicker')
ARMS=('native','sham','recall')
SEEDS=range(255000,255016)

def trial(seed, env, condition, arm, seconds=90, wrapped=True):
    observed={}
    pulses=[]
    fields=sim.enc.fields
    real_odor,real_retina,real_plan=fields.odor,fields.retina,fields.plan
    def plan(*a,**kw):
        ans=tuple(real_plan(*a,**kw))
        pulses.extend(ans)
        return ans
    class Adapter(BASE):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.saved=None
            self.meals_at=0
            self.recalls=self.wall=0
        def decide(self,food,snapshot,t,mode):
            samples={}
            show=condition=='steady' or (round(t/(4*sim.DT))+(seed%8))%8<2
            def odor(w,eye):
                raw,out=real_odor(w,eye)
                out=out if show else (0.,)*len(out)
                samples['odor']=out
                return raw if show else (0.,)*len(raw),out
            def retina(w,eye):
                out=real_retina(w,eye)
                out=out if show else (0.,)*len(out)
                samples['retina']=out
                return out
            with patch.object(fields,'odor',odor),patch.object(fields,'retina',retina):
                super().decide(food,snapshot,t,mode)
            if arm=='native':return
            b=self.w.body
            if self.meals!=self.meals_at:
                self.saved=None
                self.meals_at=self.meals
            odor=samples['odor']
            if max(odor)>0:
                x=sum(v*math.cos(h) for v,h in zip(odor,self.eye.centers))
                y=sum(v*math.sin(h) for v,h in zip(odor,self.eye.centers))
                if math.hypot(x,y)>1e-9:self.saved=(b.heading+math.atan2(y,x),t)
            elif (not any(samples['retina']) and self.saved is not None
                  and t-self.saved[1]<6. and not b.prev_collision):
                h,age=self.saved[0]-b.heading,t-self.saved[1]
                err=math.atan2(math.sin(h),math.cos(h))
                speed,turn=self.baseline
                weight=.35*(1.-age/6.)
                request=(1.-weight)*turn+weight*math.tanh(3*err)
                assert math.isfinite(request) and -1.-1e-10<=request<=1.+1e-10
                self.recalls+=1
                if arm=='recall':self.baseline=speed,request
        def move_at(self,*a,**kw):
            step=super().move_at(*a,**kw)
            self.wall+=bool(step['collision'])
            return step
    def watch(phase,t,living,species,transfers):
        for a in living:observed[a.individual.individual_id]=a
        return ()
    with patch.object(fields,'plan',plan), patch.object(sim.m,'choices',return_value=()), \
         patch.object(sim,'Agent',Adapter if wrapped else BASE):
        x=sim.episode(seed,env,5,'off',horizon=seconds,physical_seconds=True,
                      predators=0,prey_count=2,rare=False,food_multiplier=5,
                      food_layout='clustered',hunt_observer=watch)
    assert not x['births'] and len(x['records'])==2 and x['energy_topup']==0
    assert 0<=x['meals']<=x['supplied']<=x['scheduled_food_units']
    assert math.isclose(180-x['cost']+x['gain'],x['energy'],abs_tol=1e-6)
    return dict(seed=seed,env=env,condition=condition,arm=arm,pulses=pulses,
                **{k:x[k] for k in ('seconds','reason','supplied','scheduled_food_units',
                     'alive','meals','gain','cost','energy','contacts','records','trace')},
                wall=sum(getattr(y,'wall',0) for y in observed.values()),
                recalls=sum(getattr(y,'recalls',0) for y in observed.values()))

def ledger(r, bare=False):
    return {k:v for k,v in r.items() if k not in ('arm','recalls') and not (bare and k=='wall')}

def summarize(rows):
    ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
    assert set(ix)=={(s,e,c,a) for s in SEEDS for e in ENVS for c in CONDITIONS for a in ARMS}
    assert len(rows)==len(ix)==192
    f=dict(eff=lambda r:r['gain']/r['cost'],net=lambda r:r['gain']-r['cost'],
           survival=lambda r:r['alive']/2, contacts=lambda r:r['contacts']+r['wall'],
           meals=lambda r:r['meals'])
    means={};effects={}
    for c in CONDITIONS:
        means[c]={a:{k:st.mean(fn(ix[s,e,c,a]) for s in SEEDS for e in ENVS)
                         for k,fn in f.items()} for a in ARMS}
        effects[c]={}
        for k,fn in f.items():
            ds=[st.mean(fn(ix[s,e,c,'recall'])-fn(ix[s,e,c,'native']) for e in ENVS) for s in SEEDS]
            m=st.mean(ds); h=2.131450*st.stdev(ds)/4
            effects[c][k]=dict(mean=m,lo=m-h,hi=m+h)
    exposure=sum(r['recalls']>0 for r in rows if r['condition']=='flicker' and r['arm']=='recall')
    return dict(stage=215,records=len(rows),means=means,effects=effects,exposure=exposure,
      gates=dict(grid=True,parity=all(ledger(ix[s,e,c,'native'])==ledger(ix[s,e,c,'sham']) for s in SEEDS for e in ENVS for c in CONDITIONS),
                 conservation=True,same_schedule=all(ix[s,e,c,a]['pulses']==ix[s,e,'steady','native']['pulses'] for s in SEEDS for e in ENVS for c in CONDITIONS for a in ARMS),
                 bounded=True,exposed=exposure>=16,efficiency=effects['flicker']['eff']['lo']>0,
                 survival=effects['flicker']['survival']['lo']>-.05,contact=effects['flicker']['contacts']['hi']<5),
      promotion=False)

def test():
    for s in (255900,255901):
        baseline=trial(s,ENVS[0],'steady','native',32,False)
        native=trial(s,ENVS[0],'steady','native',32)
        assert ledger(native,True)==ledger(baseline,True)
        for cond in CONDITIONS:
            a=trial(s,ENVS[0],cond,'native',32)
            b=trial(s,ENVS[0],cond,'sham',32)
            assert ledger(a)==ledger(b)
            r=trial(s,ENVS[0],cond,'recall',32)
            assert r==trial(s,ENVS[0],cond,'recall',32) and r['pulses']==a['pulses']
    print('Native unmasked identity, masked sham identity, deterministic replay and matched schedules passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life215-output')
    a=p.parse_args()
    if a.mode=='test':test()
    else:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        rows=[trial(s,e,c,b) for s in SEEDS for e in ENVS for c in CONDITIONS for b in ARMS]
        for name,obj in [('world-ledgers.json',rows),('summary.json',summarize(rows))]:
            (out/name).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
