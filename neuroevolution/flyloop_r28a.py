"""R28A: individual heritable genome, no selection or reproduction yet."""
import argparse,hashlib,json,math
from dataclasses import dataclass,asdict
from pathlib import Path
from neuroevolution import flyloop_r1 as r1, flyloop_r26d as aquarium, flyloop_r26c as braking
from neuroevolution.flyloop_r27b import GroundReflex

SENSORY=('odor','soft','additive')
BRAKES=('none','turn','constant','size','both')
ANCESTRAL={'odor':('odor','none'),'soft':('soft','none'),'additive':('additive','none'),
           'turn':('additive','turn'),'constant':('additive','constant')}
WEIGHT_COUNT=r1.N*r1.INPUTS+r1.N*r1.N+r1.OUTPUTS*r1.N+r1.N+r1.OUTPUTS
CONTEXTS=((45100,0),(45101,1))

@dataclass(frozen=True)
class Genome:
    neural:tuple
    sensory:str
    brake:str
    inertial:bool
    turn_strength:float=.65
    fixed_cap:float=.60
    size_strength:float=1.5
    size_floor:float=.35
    satiety_enabled:bool=False
    satiety_threshold:float=50.
    satiety_sensitivity:float=.12
    def __post_init__(self):
        if type(self.neural) is not tuple or len(self.neural)!=WEIGHT_COUNT or not all(type(x) in (int,float) and math.isfinite(x) for x in self.neural):
            raise ValueError("invalid neural coefficients")
        if self.sensory not in SENSORY or self.brake not in BRAKES or type(self.inertial) is not bool or type(self.satiety_enabled) is not bool:
            raise ValueError("invalid categorical allele")
        for x,lo,hi in ((self.turn_strength,0.,1.),(self.fixed_cap,0.,1.),(self.size_strength,0.,5.),(self.size_floor,0.,1.),(self.satiety_threshold,10.,90.),(self.satiety_sensitivity,.03,.30)):
            if type(x) not in (float,int) or not math.isfinite(x) or not lo<=x<=hi:
                raise ValueError("invalid braking allele")
    def encode(self):
        return json.dumps(dict(schema=2,**asdict(self)),sort_keys=True,separators=(',',':'),allow_nan=False)
    @classmethod
    def decode(cls,encoded):
        obj=json.loads(encoded)
        if obj.pop('schema') not in (1,2):raise ValueError("unsupported genome schema")
        obj['neural']=tuple(obj['neural'])
        return cls(**obj)
    @property
    def fingerprint(self):
        return hashlib.sha256(self.encode().encode()).hexdigest()

def founder(seed,arm,inertial=False):
    sensory,brake=ANCESTRAL[arm]
    return Genome(tuple(r1.coefficient_flat(r1.generated_coefficients(seed))),sensory,brake,inertial)

def coefficients(genome):
    vals=iter(genome.neural)
    def vector(n):return [next(vals) for _ in range(n)]
    return dict(w_input=[vector(r1.INPUTS) for _ in range(r1.N)],
        w_recurrent=[vector(r1.N) for _ in range(r1.N)],
        w_motor=[vector(r1.N) for _ in range(r1.OUTPUTS)],
        bias=vector(r1.N),motor_bias=vector(r1.OUTPUTS))

def brain(genome):
    # Constructor RNG is unused by recurrent forward; seed is not a genetic proxy.
    c=r1.Circuit(0,'recurrent')
    c.weights=coefficients(genome)
    c.initial_hash=r1.sha(c.weights)
    return c

def cap(genome,vision,steer):
    width=sum(vision)
    if width<=1e-9 or genome.brake=='none':return 1.
    turn=1.-genome.turn_strength*abs(steer)
    size=max(genome.size_floor,1./(1.+genome.size_strength*width))
    return dict(turn=turn,constant=genome.fixed_cap,size=size,both=min(turn,size))[genome.brake]

def motor(genome,base,prox,light,odor,vision,wl,wo,eye,arm):
    if genome.sensory in ('odor','soft'):
        fused,alpha=aquarium.v.fuse(odor,vision,genome.sensory)
    else:
        fused,alpha=braking.fuse(odor,vision,'additive')
    cue=tuple(max(wl*l,wo*o) for l,o in zip(light,fused))
    raw=aquarium.d.command(base,prox,cue,.6,eye,'affordance')
    limit=cap(genome,vision,raw[1])
    return (min(raw[0],limit),raw[1]),raw,limit,alpha

def motivation(genome,energy):
    if not genome.satiety_enabled:return 1.
    return 1./(1.+math.exp(genome.satiety_sensitivity*(energy-genome.satiety_threshold)))

def activity(genome,cmd,energy):
    f=motivation(genome,energy)
    return tuple(x*f for x in cmd)

def episode(genome,environment,index,horizon=aquarium.HORIZON,seed_label=0,arm_label=None):
    # Arm label only preserves legacy diagnostic bookkeeping; controller uses alleles.
    if arm_label is None:
        arm_label=genome.sensory
    return aquarium.episode(seed_label,environment,index,arm_label,horizon,
        reflex=GroundReflex() if genome.inertial else None,
        brain_factory=lambda:brain(genome),
        motor=lambda *args:motor(genome,*args),
        activity=(lambda cmd,energy:activity(genome,cmd,energy)) if genome.satiety_enabled else None)

def shard(seed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for arm in aquarium.ARMS:
        for inertial in (False,True):
            g=founder(seed,arm,inertial)
            assert Genome.decode(g.encode())==g
            assert coefficients(g)==r1.generated_coefficients(seed)
            for env,layout in CONTEXTS:
                expected=aquarium.episode(seed,env,layout,arm,
                    reflex=GroundReflex() if inertial else None)
                decoded=episode(g,env,layout,seed_label=seed,arm_label=arm)
                assert expected==decoded,(seed,arm,inertial,env,layout)
                rows.append(dict(seed=seed,arm=arm,inertial=inertial,env=env,layout=layout,
                    fingerprint=g.fingerprint,identical=True,survived=decoded['survived'],
                    meals=len(decoded['meals']),energy=decoded['final_energy'],
                    trace_sha256=hashlib.sha256(json.dumps(decoded,sort_keys=True,separators=(',',':')).encode()).hexdigest()))
    (out/f'{seed}-summary.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':')))
    (out/f'{seed}-genomes.json').write_text(json.dumps([json.loads(founder(seed,a,i).encode()) for a in aquarium.ARMS for i in (False,True)],sort_keys=True,separators=(',',':')))
    print(seed,len(rows),'exact comparisons',flush=True)

def combine(directory):
    rows=[];genomes=[]
    for seed in aquarium.SEEDS:
        paths=list(Path(directory).rglob(f'{seed}-summary.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        assert len(part)==20 and all(x['identical'] for x in part)
        assert {(x['seed'],x['arm'],x['inertial'],x['env'],x['layout']) for x in part}=={(seed,a,i,e,l) for a in aquarium.ARMS for i in (False,True) for e,l in CONTEXTS}
        rows.extend(part)
        p=list(Path(directory).rglob(f'{seed}-genomes.json'));assert len(p)==1
        genomes.extend(json.loads(p[0].read_text()))
    assert len({x['fingerprint'] for x in rows})==240
    assert len({Genome.decode(json.dumps(x)).fingerprint for x in genomes})==240
    return dict(founders=len(genomes),exact_pairs=len(rows),all_identical=True,selection_performed=False,
        by_arm={a:sum(x['arm']==a for x in rows) for a in aquarium.ARMS},genomes=genomes,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out');p.add_argument('--combine');a=p.parse_args()
    if a.combine:
        result=combine(a.combine)
        Path(a.out).write_text(json.dumps(result,sort_keys=True,separators=(',',':')))
        print(json.dumps({k:v for k,v in result.items() if k not in ('rows','genomes')},indent=2))
    else:
        assert a.seed in aquarium.SEEDS
        shard(a.seed,a.out)
