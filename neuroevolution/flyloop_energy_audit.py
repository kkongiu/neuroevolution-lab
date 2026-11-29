"""Energy audit: observational baseline vs provisional actuator fatigue."""
import argparse,json,math
from pathlib import Path
from neuroevolution import flyloop_r28a as dna, flyloop_r26d as aq

SEEDS=tuple(range(35100,35106))+tuple(range(42100,42106))
CONTEXTS=((45100,0),(45101,1))
ARMS=('odor','turn','constant')
ENERGIES=(10.,25.,90.)
MODES=('baseline','fatigue')
BINS=((0.,10.),(10.,20.),(20.,30.),(30.,60.),(60.,101.))

class Audit:
    def __init__(self,mode):
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        self.bins=[dict(n=0,speed=0.,yaw=0.,request=0.,applied=0.,cost=0.,distance=0.,gain=0.) for _ in BINS]
    def command(self,cmd,energy):
        if self.mode=='baseline' or energy>=30.:return cmd
        f=max(0.,energy/30.)
        return tuple(x*f for x in cmd)
    def observe(self,energy,request,cmd,speed,turn,st):
        i=next(i for i,(lo,hi) in enumerate(BINS) if lo<=energy<hi)
        b=self.bins[i];b['n']+=1;b['speed']+=abs(speed);b['yaw']+=abs(turn)
        b['request']+=abs(request[0]);b['applied']+=abs(cmd[0])
        b['cost']+=st['metabolic_cost'];b['distance']+=st['moved'];b['gain']+=st['food_gain']

def bench(energy,cmd,mode):
    w=aq.parent.world(45100,0,energy,'adaptive_hot')
    w.body.x=w.body.y=11.;w.body.heading=0.;w.body.speed=w.body.turn=0.
    w.food=[];audit=Audit(mode);cost=0.
    for _ in range(40):
        e=w.body.energy;applied=audit.command(cmd,e)
        st=aq.ground_model.ground_integrate(w,applied)
        cost+=st['metabolic_cost']
        audit.observe(e,cmd,applied,w.body.speed,w.body.turn,st)
    assert w.body.energy>0
    return dict(energy=energy,command=cmd,mode=mode,speed=w.body.speed,yaw=w.body.turn,cost=cost,final_energy=w.body.energy)

def benchmarks():
    rows=[bench(e,c,m) for c in ((1.,0.),(0.,1.),(.5,.5),(-1.,0.)) for m in MODES for e in (5.,15.,30.,60.,90.)]
    for c in ((1.,0.),(0.,1.),(.5,.5),(-1.,0.)):
        baseline=[r for r in rows if r['mode']=='baseline' and r['command']==c]
        assert len({(r['speed'],r['yaw']) for r in baseline})==1
        assert max(r['cost'] for r in baseline)-min(r['cost'] for r in baseline)<1e-9
    return rows

def episode(seed,arm,env,layout,energy,mode):
    g=dna.founder(seed,arm,False);audit=Audit(mode)
    kwargs=dict(brain_factory=lambda:dna.brain(g),motor=lambda *args:dna.motor(g,*args),initial_energy=energy)
    result=aq.episode(seed,env,layout,arm,energy_audit=audit,**kwargs)
    if mode=='baseline':
        reference=aq.episode(seed,env,layout,arm,**kwargs)
        assert reference==result
    assert sum(b['n'] for b in audit.bins)==result['steps']
    assert abs(sum(b['cost'] for b in audit.bins)-result['metabolic_cost'])<1e-7
    return dict(seed=seed,arm=arm,env=env,layout=layout,initial_energy=energy,mode=mode,
        survived=result['survived'],meals=len(result['meals']),first_meal=result['first_meal_restricted'],
        final_energy=result['final_energy'],damage=result['thermal_damage'],distance=result['distance'],
        rotation=result['rotation'],cost=result['metabolic_cost'],steps=result['steps'],bins=audit.bins)

def shard(seed,out):
    rows=[episode(seed,a,e,l,q,m) for a in ARMS for e,l in CONTEXTS for q in ENERGIES for m in MODES]
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    (p/f'{seed}.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False))
    print(seed,len(rows),flush=True)

def aggregate(rows):
    n=len(rows)
    result={k:sum(r[k] for r in rows)/n for k in ('survived','meals','first_meal','final_energy','damage','distance','rotation','cost')}
    result['n']=n;result['bins']=[]
    for i,(lo,hi) in enumerate(BINS):
        total={k:sum(r['bins'][i][k] for r in rows) for k in rows[0]['bins'][i]}
        count=total.pop('n')
        result['bins'].append(dict(lo=lo,hi=hi,n=count,**{k:v/count if count else None for k,v in total.items()}))
    return result

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        assert len(part)==len(ARMS)*len(CONTEXTS)*len(ENERGIES)*len(MODES)
        rows.extend(part)
    summary={str(e):{m:aggregate([r for r in rows if r['initial_energy']==e and r['mode']==m]) for m in MODES} for e in ENERGIES}
    return dict(bench=benchmarks(),summary=summary,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out',required=True);p.add_argument('--combine');a=p.parse_args()
    if a.combine:
        d=combine(a.combine);Path(a.out).write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False))
        print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
