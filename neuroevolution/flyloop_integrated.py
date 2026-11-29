"""Integrated physiology. No fitness, selection or environmental changes."""
import argparse,json,math
from dataclasses import replace
from pathlib import Path
from neuroevolution import flyloop_satiety as sat, flyloop_motor_cost as costs
from neuroevolution import flyloop_energy_curves as curves, flyloop_r27b as inertial
from neuroevolution import flyloop_energy_audit as old

dna=sat.dna
aq=sat.aq
SEEDS=sat.SEEDS
CONTEXTS=sat.CONTEXTS
ARMS=sat.ARMS
ENERGIES=sat.ENERGIES
SATIETY=('off','late','gradual')
COSTS=('legacy','work')
REFLEX=(False,True)

class Audit(sat.Audit):
    def capacity(self,energy):
        return curves.capacity(energy,'late')

class CapacityReflex(inertial.GroundReflex):
    """Reference predicts the available, not the unscaled, command.
    Correction is bounded by that same physical capacity.
    """
    def command_limited(self,request,capacity,bypass=False):
        if not 0.<=capacity<=1. or any(abs(x)>capacity+1e-12 for x in request):
            raise ValueError('command exceeds available motor capacity')
        before=self.updates
        corrected=super().command(request,bypass)
        applied=tuple(inertial.clamp(x,-capacity,capacity) for x in corrected)
        self.updates=before+int(applied!=request)
        return applied

def episode(genome,env,layout,initial_energy=90.,cost_mode='work',horizon=aq.HORIZON,seed_label=0,arm_label=None,food_count=None,food_plan_factory=None):
    if arm_label is None:arm_label=genome.sensory
    audit=Audit()
    reflex=CapacityReflex() if genome.inertial else None
    gate=(lambda cmd,e:dna.activity(genome,cmd,e)) if genome.satiety_enabled else None
    result=aq.episode(seed_label,env,layout,arm_label,horizon,reflex=reflex,
        brain_factory=lambda:dna.brain(genome),motor=lambda *args:dna.motor(genome,*args),
        initial_energy=initial_energy,energy_audit=audit,cost_policy=costs.policy(cost_mode),
        activity=gate,capacity_reflex=reflex is not None,food_count=food_count,food_plan_factory=food_plan_factory)
    assert sum(b['n'] for b in audit.bins)==result['steps']
    assert abs(sum(b['cost'] for b in audit.bins)-result['metabolic_cost'])<1e-7
    return result,audit.bins,reflex.updates if reflex is not None else 0

def bench(case,disturbance,enabled,profile):
    """Identical exogenous reserve profile for all paired plant trials."""
    plant=inertial.plant
    state=plant.State()
    ctrl=CapacityReflex()
    ctrl.begin(0.,0.,0.)
    trace=[]
    for i in range(160):
        if profile=='full':energy=90.
        elif profile=='critical':energy=2.
        elif profile=='recovery':energy=(5.-4.*i/79.) if i<80 else (1.+4.*(i-80)/79.)
        else:raise ValueError(profile)
        limit=curves.capacity(energy,'late')
        request=tuple(x*limit for x in plant.commands(case,(i//4)*.2))
        cmd=ctrl.command_limited(request,limit) if enabled else request
        assert max(map(abs,cmd))<=limit+1e-12
        if disturbance=='yaw' and i in (40,80,120):
            state.omega+=(1 if i!=80 else -1)*.9
        for _ in range(10):plant.step(state,cmd,'ground',.005)
        if enabled:ctrl.observe(state.v,state.heading,state.omega,.05,False)
        trace.append(dict(x=state.x,y=state.y,heading=state.heading,yaw=state.omega,
            vx=state.vx,vy=state.vy,command=cmd,capacity=limit))
    return trace,ctrl.updates

def benches():
    rows=[]
    for profile in ('full','critical','recovery'):
        for case in ('straight','pivot','turn_0.5_1','alternating'):
            ref,_=bench(case,'none',False,profile)
            for disturbance in ('none','yaw'):
                for enabled in REFLEX:
                    trace,updates=bench(case,disturbance,enabled,profile)
                    if disturbance=='none':assert trace==ref and updates==0
                    rows.append(dict(profile=profile,case=case,disturbance=disturbance,
                        enabled=enabled,corrections=updates,**inertial.score(trace,ref)))
    return rows

def row(seed,arm,env,layout,energy,satiety,cost,enabled):
    g=replace(sat.genotype(seed,arm,satiety),inertial=enabled)
    r,bins,updates=episode(g,env,layout,energy,cost,seed_label=seed,arm_label=arm)
    if not enabled and cost=='legacy':
        previous=sat.episode(seed,arm,env,layout,energy,satiety)
        assert previous['bins']==bins
        assert previous['final_energy']==r['final_energy']
        assert previous['meals']==len(r['meals']) and previous['survived']==r['survived']
    return dict(seed=seed,arm=arm,env=env,layout=layout,initial_energy=energy,
        satiety=satiety,mode=cost,inertial=enabled,corrections=updates,
        survived=r['survived'],meals=len(r['meals']),first_meal=r['first_meal_restricted'],
        final_energy=r['final_energy'],damage=r['thermal_damage'],distance=r['distance'],
        rotation=r['rotation'],cost=r['metabolic_cost'],steps=r['steps'],bins=bins)

def shard(seed,out):
    rows=[row(seed,a,e,l,q,s,c,r) for a in ARMS for e,l in CONTEXTS
        for q in ENERGIES for s in SATIETY for c in COSTS for r in REFLEX]
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    (p/f'{seed}.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False))
    print(seed,len(rows),flush=True)

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        expected={(seed,a,e,l,q,s,c,r) for a in ARMS for e,l in CONTEXTS
            for q in ENERGIES for s in SATIETY for c in COSTS for r in REFLEX}
        assert len(part)==len(expected)
        assert {(r['seed'],r['arm'],r['env'],r['layout'],r['initial_energy'],r['satiety'],r['mode'],r['inertial']) for r in part}==expected
        rows.extend(part)
    summary={}
    for e in ENERGIES:
        summary[str(e)]={}
        for s in SATIETY:
            for c in COSTS:
                for enabled in REFLEX:
                    selected=[r for r in rows if r['initial_energy']==e and r['satiety']==s and r['mode']==c and r['inertial']==enabled]
                    summary[str(e)][f'{s}/{c}/{int(enabled)}']=dict(**old.aggregate(selected),
                        corrections=sum(r['corrections'] for r in selected))
    return dict(bench=benches(),summary=summary,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out',required=True);p.add_argument('--combine');a=p.parse_args()
    if a.combine:
        d=combine(a.combine);Path(a.out).write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False))
        print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
