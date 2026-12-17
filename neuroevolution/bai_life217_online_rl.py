"""LIFE217: native continuous ecology reinforcement benchmark; original FlyLoop stays unchanged."""
import argparse, json, math, statistics as st, time, random, platform
from neuroevolution.bai_life216_native_instinct import trial as prior_trial
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim

BASE=sim.Agent
ENVS=(48200,48301)
CONDITIONS=('flicker','burst')
ARMS=('native','short','recall','uniform','bandit')
SEEDS=range(257000,257016)

def trial(seed, env, condition, arm, seconds=90, wrapped=True):
    observed={}
    pulses=[]
    former=set(); peer_onsets=0
    real_separate=sim.separate
    def separate(agents,old,collision_pairs=None):
        nonlocal former,peer_onsets
        hit=real_separate(agents,old,collision_pairs)
        peer_onsets+=len(hit-former)
        former=hit
        return hit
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
            self.recalls=self.wall=self.decisions=0
            self.rng=random.Random(seed*17311+env*7919+int(self.individual.individual_id.split('-')[-1]))
            self.q=[0.]*3;self.mode_id=0;self.assign=[0]*3
            self.updates=0;self.exposed=False;self.start_net=0.
        def select(self):
            if arm not in ('uniform','bandit') or (self.decisions-1)%12:return
            net=self.gain-self.cost
            if self.decisions>1 and self.exposed and arm=='bandit':
                i=self.mode_id
                self.q[i]+=.25*((net-self.start_net)-self.q[i])
                self.updates+=1
            epsilon=self.rng.random()
            exploratory=self.rng.randrange(3)
            self.mode_id=exploratory if arm=='uniform' or epsilon<.20 else max(range(3),key=self.q.__getitem__)
            self.assign[self.mode_id]+=1
            self.start_net=net;self.exposed=False
        def decide(self,food,snapshot,t,mode):
            samples={}
            period=64 if condition=='burst' else 8
            self.decisions+=1
            self.select()
            show=condition=='steady' or (round(t/(4*sim.DT))+(seed%period))%period<2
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
                self.exposed=True
                age=t-self.saved[1]
                ttl=(0.,.75,6.)[self.mode_id] if arm in ('bandit','uniform') else (.75 if arm=='short' else 6.)
                if age>=ttl:return
                h,age=self.saved[0]-b.heading,t-self.saved[1]
                err=math.atan2(math.sin(h),math.cos(h))
                speed,turn=self.baseline
                weight=.35*(1.-age/6.)
                request=(1.-weight)*turn+weight*math.tanh(3*err)
                assert math.isfinite(request) and -1.-1e-10<=request<=1.+1e-10
                self.recalls+=1
                self.baseline=speed,request
        def move_at(self,*a,**kw):
            step=super().move_at(*a,**kw)
            self.wall+=bool(step['collision'])
            return step
    def watch(phase,t,living,species,transfers):
        for a in living:observed[a.individual.individual_id]=a
        return ()
    with patch.object(sim,'separate',separate), patch.object(fields,'plan',plan), patch.object(sim.m,'choices',return_value=()), \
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
                assignments=[sum(getattr(y,'assign',[0]*3)[i] for y in observed.values()) for i in range(3)],
                updates=sum(getattr(y,'updates',0) for y in observed.values()),
                peer_onsets=peer_onsets,decisions=sum(getattr(y,'decisions',0) for y in observed.values()),
                recalls=sum(getattr(y,'recalls',0) for y in observed.values()))


def summarize(rows, elapsed):
    ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
    assert set(ix)=={(s,e,c,a) for s in SEEDS for e in ENVS for c in CONDITIONS for a in ARMS}
    assert len(rows)==len(ix)==320
    f=dict(eff=lambda r:r['gain']/r['cost'],net=lambda r:r['gain']-r['cost'],
           survival=lambda r:r['alive']/2, contact=lambda r:r['contacts']+r['wall'],
           peer_ticks=lambda r:r['contacts'], wall=lambda r:r['wall'],
           peer_onsets=lambda r:r['peer_onsets'], meals=lambda r:r['meals'])
    means={}; effects={}
    for c in CONDITIONS:
        means[c]={a:{k:st.mean(fn(ix[s,e,c,a]) for s in SEEDS for e in ENVS)
                     for k,fn in f.items()} for a in ARMS}
        effects[c]={}
        for b in ARMS[:-1]:
            effects[c][b]={}
            for k,fn in f.items():
                ds=[st.mean(fn(ix[s,e,c,'bandit'])-fn(ix[s,e,c,b]) for e in ENVS) for s in SEEDS]
                m=st.mean(ds); h=2.131450*st.stdev(ds)/4
                effects[c][b][k]=dict(mean=m,lo=m-h,hi=m+h)
    learning=[r for r in rows if r['arm']=='bandit']
    assignment=[sum(r['assignments'][i] for r in learning) for i in range(3)]
    exposure=sum(r['updates']>0 for r in learning)
    d=effects['burst']
    assert all(0<=r['peer_onsets']<=r['contacts'] and r['decisions']>0 for r in rows)
    return dict(stage=217,records=len(rows),means=means,effects=effects,exposure=exposure,
      assignments=assignment,updates=sum(r['updates'] for r in learning),
      compute=dict(elapsed_seconds=elapsed, decisions=sum(r["decisions"] for r in rows), python=platform.python_version(), platform=platform.platform(), libc=platform.libc_ver()),
      gates=dict(grid=True,conservation=True,
          schedule=all(ix[s,e,c,a]['pulses']==ix[s,e,'flicker','native']['pulses']
            for s in SEEDS for e in ENVS for c in CONDITIONS for a in ARMS),
          bounded=True,exposed=exposure==len(learning) and min(assignment)>0,
          **{'beats_'+b:d[b]['eff']['lo']>0 for b in ARMS[:-1]},
          survival=d['native']['survival']['lo']>-.05,contact=d['native']['contact']['hi']<5),
      promotion=False)

def test():
    for s in (257900,257901):
        for cond in CONDITIONS:
            for arm in ARMS[:3]:
                old=prior_trial(s,ENVS[0],cond,arm,24)
                new=trial(s,ENVS[0],cond,arm,24)
                assert {k:new[k] for k in old}==old
            u=trial(s,ENVS[0],cond,'uniform',24)
            r=trial(s,ENVS[0],cond,'bandit',24)
            assert u['pulses']==r['pulses'] and sum(u['assignments'])==sum(r['assignments'])
            assert u['updates']==0 and 0<=r['updates']<sum(r['assignments'])
            assert r==trial(s,ENVS[0],cond,'bandit',24)
    print('Fixed-arm identity, matched decision blocks, frozen feedback and replay checks passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life217-output')
    a=p.parse_args()
    if a.mode=='test':test()
    else:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter()
        rows=[trial(s,e,c,b) for s in SEEDS for e in ENVS for c in CONDITIONS for b in ARMS]
        for name,obj in [('world-ledgers.json',rows),('summary.json',summarize(rows,time.perf_counter()-start))]:
            (out/name).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
