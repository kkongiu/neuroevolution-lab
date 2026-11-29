"""Satiety gate experiment. Isolate ordinary activity from actuator fatigue."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from neuroevolution import flyloop_energy_curves as curves, flyloop_energy_audit as old
from neuroevolution import flyloop_r28a as dna

aq=old.aq
SEEDS=curves.SEEDS
CONTEXTS=((45100,0),(45107,1))
ARMS=curves.ARMS
ENERGIES=curves.ENERGIES
MODES={'off':None,'early':(65.,.12),'middle':(50.,.12),'late':(35.,.12),'gradual':(50.,.06)}

def genotype(seed,arm,mode):
    g=dna.founder(seed,arm,False)
    p=MODES[mode]
    return g if p is None else replace(g,satiety_enabled=True,satiety_threshold=p[0],satiety_sensitivity=p[1])

class Audit(curves.Audit):
    def __init__(self):
        super().__init__('late')
        for b in self.bins:b.update(rest=0.,gain_events=0)
    def observe(self,energy,request,cmd,speed,turn,st):
        super().observe(energy,request,cmd,speed,turn,st)
        i=next(i for i,(lo,hi) in enumerate(old.BINS) if lo<=energy<hi)
        self.bins[i]['rest']+=int(abs(speed)<.05 and abs(turn)<.1)
        self.bins[i]['gain_events']+=int(st['food_gain']>0.)

def episode(seed,arm,env,layout,energy,mode):
    g=genotype(seed,arm,mode);a=Audit()
    kwargs=dict(brain_factory=lambda:dna.brain(g),motor=lambda *args:dna.motor(g,*args),initial_energy=energy)
    gate=(lambda cmd,e:dna.activity(g,cmd,e)) if g.satiety_enabled else None
    r=aq.episode(seed,env,layout,arm,energy_audit=a,activity=gate,**kwargs)
    if mode=='off':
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
    return dict(summary=summary,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out',required=True);p.add_argument('--combine');a=p.parse_args()
    if a.combine:
        d=combine(a.combine);Path(a.out).write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False))
        print(json.dumps(d['summary'],indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
