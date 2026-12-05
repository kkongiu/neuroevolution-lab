"""Paired motor cost diagnostic; fixed late fatigue, reflex disabled."""
import argparse,json,math
from pathlib import Path
from neuroevolution import flyloop_energy_curves as curves, flyloop_energy_audit as old

aq=old.aq
SEEDS=curves.SEEDS
CONTEXTS=((45100,0),(45107,1))
ENERGIES=curves.ENERGIES
ARMS=curves.ARMS
MODES=('legacy','yaw','work')
DT=aq.DT
REST_COST=.025
def motor_cost(mode,cmd,speed,linear_work,yaw_work,*,basal_scale=1.):
    if mode not in MODES:raise ValueError(mode)
    throttle,steer=cmd
    base=REST_COST*basal_scale
    old_linear=.02*abs(speed)/aq.r1.V_MAX
    # Dimensionless conversion of absolute actuator work, including braking.
    # At steady full forward speed, work mode matches old linear .4/s.
    linear=.20*DT*throttle**2+.20*linear_work/(1.8*1.2)
    yaw=.05*DT*steer**2+.05*yaw_work/(.30*2.)
    return base+(old_linear if mode!='work' else linear)+(yaw if mode!='legacy' else 0.)

def policy(mode,*,basal_scale=1.):
    return lambda cmd,speed,linear_work,yaw_work:motor_cost(mode,cmd,speed,linear_work,yaw_work,basal_scale=basal_scale)

def bench(case,mode):
    w=aq.parent.world(45100,0,90.,'adaptive_hot')
    w.body.x=w.body.y=11.;w.body.heading=0.;w.body.speed=w.body.turn=0.
    w.food=[];cost=0.
    for i in range(160):
        cmd=aq.physics.commands(case,(i//4)*.2)
        st=aq.ground_model.ground_integrate(w,cmd,policy(mode))
        cost+=st['metabolic_cost']
    return dict(case=case,mode=mode,cost=cost,speed=w.body.speed,yaw=w.body.turn,
                final_energy=w.body.energy,distance=w.distance)

def episode(seed,arm,env,layout,energy,mode):
    dna=old.dna;g=dna.founder(seed,arm,False);a=curves.Audit('late')
    kwargs=dict(brain_factory=lambda:dna.brain(g),motor=lambda *args:dna.motor(g,*args),initial_energy=energy)
    r=aq.episode(seed,env,layout,arm,energy_audit=a,cost_policy=policy(mode),**kwargs)
    if mode=='legacy':
        ref=aq.episode(seed,env,layout,arm,energy_audit=curves.Audit('late'),**kwargs)
        assert ref==r
    assert sum(b['n'] for b in a.bins)==r['steps']
    assert abs(sum(b['cost'] for b in a.bins)-r['metabolic_cost'])<1e-7
    return dict(seed=seed,arm=arm,env=env,layout=layout,initial_energy=energy,mode=mode,
        survived=r['survived'],meals=len(r['meals']),first_meal=r['first_meal_restricted'],
        final_energy=r['final_energy'],damage=r['thermal_damage'],distance=r['distance'],
        rotation=r['rotation'],cost=r['metabolic_cost'],steps=r['steps'],bins=a.bins)

def shard(seed,out):
    rows=[episode(seed,a,e,l,q,m) for a in ARMS for e,l in CONTEXTS for q in ENERGIES for m in MODES]
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    (p/f'{seed}.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False))
    print(seed,len(rows),flush=True)

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        expected={(seed,a,e,l,q,m) for a in ARMS for e,l in CONTEXTS for q in ENERGIES for m in MODES}
        assert len(part)==len(expected)
        assert {(r['seed'],r['arm'],r['env'],r['layout'],r['initial_energy'],r['mode']) for r in part}==expected
        rows.extend(part)
    summary={str(e):{m:old.aggregate([r for r in rows if r['initial_energy']==e and r['mode']==m]) for m in MODES} for e in ENERGIES}
    cases=('rest','straight','stop','reverse','pivot','alternating','turn_0.5_1')
    return dict(bench=[bench(c,m) for c in cases for m in MODES],summary=summary,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out',required=True);p.add_argument('--combine');a=p.parse_args()
    if a.combine:
        d=combine(a.combine);Path(a.out).write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False))
        print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
