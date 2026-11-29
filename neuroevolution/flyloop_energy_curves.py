"""Physiological energy curve comparison; no behavioral or cost changes."""
import argparse,json,math
from pathlib import Path
from neuroevolution import flyloop_energy_audit as old

SEEDS=tuple(range(35100,35106))+tuple(range(42100,42106))
CONTEXTS=((45100,0),(45101,1),(45106,0),(45107,1))
ARMS=old.ARMS
ENERGIES=(10.,25.,90.)
MODES=('baseline','linear','moderate','late')
def capacity(energy,mode):
    if mode not in MODES:raise ValueError(mode)
    if energy<=0:return 0.
    if mode=='baseline':return 1.
    if mode=='linear':return min(1.,energy/30.)
    if mode=='moderate':return min(1.,math.sqrt(energy/30.))
    return min(1.,energy/5.)

class Audit(old.Audit):
    def __init__(self,mode):
        super().__init__('baseline')
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
    def command(self,cmd,energy):
        f=capacity(energy,self.mode)
        return tuple(x*f for x in cmd)

def bench(energy,cmd,mode):
    w=old.aq.parent.world(45100,0,energy,'adaptive_hot')
    w.body.x=w.body.y=11.;w.body.heading=0.;w.body.speed=w.body.turn=0.
    w.food=[];a=Audit(mode);cost=0.
    for _ in range(40):
        e=w.body.energy;applied=a.command(cmd,e)
        st=old.aq.ground_model.ground_integrate(w,applied)
        cost+=st['metabolic_cost']
    assert w.body.energy>0
    return dict(energy=energy,command=cmd,mode=mode,speed=w.body.speed,yaw=w.body.turn,cost=cost,final_energy=w.body.energy)

def episode(seed,arm,env,layout,energy,mode):
    dna=old.dna;aq=old.aq
    g=dna.founder(seed,arm,False);a=Audit(mode)
    kwargs=dict(brain_factory=lambda:dna.brain(g),motor=lambda *args:dna.motor(g,*args),initial_energy=energy)
    result=aq.episode(seed,env,layout,arm,energy_audit=a,**kwargs)
    if mode=='baseline':
        assert aq.episode(seed,env,layout,arm,**kwargs)==result
    assert sum(b['n'] for b in a.bins)==result['steps']
    assert abs(sum(b['cost'] for b in a.bins)-result['metabolic_cost'])<1e-7
    if (env,layout) in old.CONTEXTS and mode in ('baseline','linear'):
        # Independent prior audit code path must reproduce the same diagnostics.
        ref=old.episode(seed,arm,env,layout,energy,'fatigue' if mode=='linear' else 'baseline')
        assert ref['survived']==result['survived'] and ref['meals']==len(result['meals'])
        assert ref['final_energy']==result['final_energy'] and ref['bins']==a.bins
    return dict(seed=seed,arm=arm,env=env,layout=layout,initial_energy=energy,mode=mode,
        survived=result['survived'],meals=len(result['meals']),first_meal=result['first_meal_restricted'],
        final_energy=result['final_energy'],damage=result['thermal_damage'],distance=result['distance'],
        rotation=result['rotation'],cost=result['metabolic_cost'],steps=result['steps'],bins=a.bins)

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
    groups={}
    for name,contexts in (('all',CONTEXTS),('prior',CONTEXTS[:2]),('additional',CONTEXTS[2:])):
        groups[name]={str(e):{m:old.aggregate([r for r in rows if (r['env'],r['layout']) in contexts and r['initial_energy']==e and r['mode']==m]) for m in MODES} for e in ENERGIES}
    bench_rows=[bench(e,c,m) for c in ((1.,0.),(0.,1.),(.5,.5),(-1.,0.)) for m in MODES for e in (5.,15.,30.,60.,90.)]
    return dict(bench=bench_rows,summary=groups,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out',required=True);p.add_argument('--combine');a=p.parse_args()
    if a.combine:
        d=combine(a.combine);Path(a.out).write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False))
        print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
