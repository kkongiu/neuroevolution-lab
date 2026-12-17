"""LIFE219: directional memory ablation; original FlyLoop stays unchanged."""
import argparse, json, math, statistics as st, time, platform
from neuroevolution.bai_life217_online_rl import trial as prior_trial
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim

BASE=sim.Agent
ENVS=(48611,48713)
CONDITIONS=('flicker','burst')
ARMS=('native','short','recall','relative','reverse')
SEEDS=range(259000,259016)

def correction(saved,heading,arm):
    h=saved[2] if arm=='relative' else saved[0]-heading
    err=math.atan2(math.sin(h),math.cos(h))
    command=math.tanh(3*err)
    return -command if arm=='reverse' else command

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
        def decide(self,food,snapshot,t,mode):
            samples={}
            period=64 if condition=='burst' else 8
            self.decisions+=1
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
                if math.hypot(x,y)>1e-9:
                    theta=math.atan2(y,x)
                    self.saved=(b.heading+theta,t,theta)
            elif (not any(samples['retina']) and self.saved is not None
                  and t-self.saved[1]<6. and not b.prev_collision):
                age=t-self.saved[1]
                ttl=.75 if arm=='short' else 6.
                if age>=ttl:return
                corr=correction(self.saved,b.heading,arm)
                speed,turn=self.baseline
                weight=.35*(1.-age/6.)
                request=(1.-weight)*turn+weight*corr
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
                peer_onsets=peer_onsets,decisions=sum(getattr(y,'decisions',0) for y in observed.values()),
                recalls=sum(getattr(y,'recalls',0) for y in observed.values()))



def summarize(rows, elapsed):
    ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
    assert set(ix)=={(s,e,c,a) for s in SEEDS for e in ENVS for c in CONDITIONS for a in ARMS}
    assert len(rows)==len(ix)==320
    f=dict(eff=lambda r:r['gain']/r['cost'],net=lambda r:r['gain']-r['cost'],
           survival=lambda r:r['alive']/2, contact=lambda r:r['contacts']+r['wall'],
           peer_ticks=lambda r:r['contacts'], wall=lambda r:r['wall'],
           peer_onsets=lambda r:r['peer_onsets'], meals=lambda r:r['meals'],
           recalls=lambda r:r['recalls'])
    means={}; effects={}
    controls=('native','short','relative','reverse')
    for c in CONDITIONS:
        means[c]={a:{k:st.mean(fn(ix[s,e,c,a]) for s in SEEDS for e in ENVS)
                     for k,fn in f.items()} for a in ARMS}
        effects[c]={}
        for b in controls:
            effects[c][b]={}
            for k,fn in f.items():
                ds=[st.mean(fn(ix[s,e,c,'recall'])-fn(ix[s,e,c,b]) for e in ENVS) for s in SEEDS]
                m=st.mean(ds); h=2.131450*st.stdev(ds)/4
                effects[c][b][k]=dict(mean=m,lo=m-h,hi=m+h)
    d=effects['flicker']
    assert all(0<=r['peer_onsets']<=r['contacts'] and r['decisions']>0 for r in rows)
    expose={a:sum(ix[s,e,'flicker',a]['recalls']>0 for s in SEEDS for e in ENVS)
            for a in ('recall','relative','reverse')}
    return dict(stage=219,records=len(rows),means=means,effects=effects,exposure=expose,
      compute=dict(elapsed_seconds=elapsed, decisions=sum(r['decisions'] for r in rows),
                   python=platform.python_version(),platform=platform.platform(),libc=platform.libc_ver()),
      gates=dict(grid=True,conservation=True,
          schedule=all(ix[s,e,c,a]['pulses']==ix[s,e,'flicker','native']['pulses']
            for s in SEEDS for e in ENVS for c in CONDITIONS for a in ARMS),
          bounded=True,exposed=min(expose.values())==32,
          **{'beats_'+b:d[b]['eff']['lo']>0 for b in ('native','relative','reverse')},
          survival=d['native']['survival']['lo']>-.05,contact=d['native']['contact']['hi']<5),
      promotion=False)

def test():
    saved=(.7,0.,.2)
    assert correction(saved,.5,'recall')==correction(saved,.5,'relative') or math.isclose(correction(saved,.5,'recall'),correction(saved,.5,'relative'))
    assert correction(saved,.8,'recall')<0<correction(saved,.8,'relative')
    assert correction(saved,.8,'recall')==-correction(saved,.8,'reverse')
    for s in (259900,259901):
        for cond in CONDITIONS:
            for arm in ARMS[:3]:
                old=prior_trial(s,ENVS[0],cond,arm,24)
                new=trial(s,ENVS[0],cond,arm,24)
                assert {k:v for k,v in old.items() if k not in ('assignments','updates')}==new
            a=trial(s,ENVS[0],cond,'relative',24)
            r=trial(s,ENVS[0],cond,'reverse',24)
            assert a['pulses']==r['pulses'] and a['decisions']==r['decisions']
            assert r==trial(s,ENVS[0],cond,'reverse',24)
    print('Unchanged arms match frozen LIFE217; sign, heading and deterministic fixture checks passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life219-output')
    a=p.parse_args()
    if a.mode=='test':test()
    else:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter()
        rows=[trial(s,e,c,b) for s in SEEDS for e in ENVS for c in CONDITIONS for b in ARMS]
        for name,obj in [('world-ledgers.json',rows),('summary.json',summarize(rows,time.perf_counter()-start))]:
            (out/name).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
