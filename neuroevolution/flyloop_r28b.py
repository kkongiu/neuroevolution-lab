"""R28B: inheritance mechanics; no selection, fitness or cohabitation."""
import argparse,hashlib,json,math,random
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from neuroevolution import flyloop_r28a as dna

# Experimental defaults, not biological calibration. Frozen before evaluation.
CATEGORICAL={'sensory':dna.SENSORY,'brake':dna.BRAKES,'inertial':(False,True),'satiety_enabled':(False,True)}
CONTINUOUS={'turn_strength':(0.,1.,.05),'fixed_cap':(0.,1.,.05),
            'size_strength':(0.,5.,.15),'size_floor':(0.,1.,.03),'satiety_threshold':(10.,90.,5.),'satiety_sensitivity':(.03,.30,.015)}
LOCI=tuple(CATEGORICAL)+tuple(CONTINUOUS)
@dataclass(frozen=True)
class MutationPolicy:
    categorical_probability:float=.02
    continuous_probability:float=.10
    neural_probability:float=.01
    neural_sigma:float=.025
    def __post_init__(self):
        for p in (self.categorical_probability,self.continuous_probability,self.neural_probability):
            if not math.isfinite(p) or not 0<=p<=1:raise ValueError("invalid probability")
        if not math.isfinite(self.neural_sigma) or self.neural_sigma<0:raise ValueError("invalid sigma")
OFF=MutationPolicy(0.,0.,0.,0.)
DEFAULT=MutationPolicy()

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)
def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()

@dataclass(frozen=True)
class Individual:
    individual_id:str
    generation:int
    parents:tuple
    genome:dna.Genome
    def record(self):
        return dict(individual_id=self.individual_id,generation=self.generation,
                    parents=self.parents,genome_hash=self.genome.fingerprint,
                    genome=json.loads(self.genome.encode()))

def founders():
    return tuple(Individual(f"F-{seed}-{arm}-{int(inertial)}",0,(),dna.founder(seed,arm,inertial))
        for seed in dna.aquarium.SEEDS for arm in dna.aquarium.ARMS for inertial in (False,True))

def neural_blocks():
    # Keep a receiving neuron's input, recurrent and bias coefficients together.
    n,ins,outs=dna.r1.N,dna.r1.INPUTS,dna.r1.OUTPUTS
    rec=n*ins;out=rec+n*n;bias=out+outs*n;mb=bias+n
    blocks=[]
    for j in range(n):
        blocks.append(tuple(range(j*ins,(j+1)*ins))+tuple(range(rec+j*n,rec+(j+1)*n))+(bias+j,))
    for j in range(outs):
        blocks.append(tuple(range(out+j*n,out+(j+1)*n))+(mb+j,))
    assert sorted(i for block in blocks for i in block)==list(range(dna.WEIGHT_COUNT))
    return tuple(blocks)
BLOCKS=neural_blocks()

def recombine(a,b,rng,mode='modules'):
    if mode not in ('whole','modules'):raise ValueError("invalid crossover")
    # Whole neural circuit is default conservative unit for first selection;
    # modules crossover is separately available to test coadaptation.
    neural=[0.]*dna.WEIGHT_COUNT
    blocks=(tuple(range(dna.WEIGHT_COUNT)),) if mode=='whole' else BLOCKS
    donors=[]
    for block in blocks:
        donor=rng.randrange(2);donors.append(donor)
        source=(a,b)[donor].neural
        for i in block:neural[i]=source[i]
    alleles={};locus_donors={}
    for locus in LOCI:
        donor=rng.randrange(2);locus_donors[locus]=donor
        alleles[locus]=getattr((a,b)[donor],locus)
    return dna.Genome(neural=tuple(neural),**alleles),dict(neural_blocks=donors,loci=locus_donors,mode=mode)

def mutate(genome,rng,policy=DEFAULT):
    changes={};events=[]
    for locus,choices in CATEGORICAL.items():
        old=getattr(genome,locus)
        if rng.random()<policy.categorical_probability:
            new=rng.choice(tuple(x for x in choices if x!=old))
            changes[locus]=new;events.append(dict(locus=locus,before=old,after=new))
    for locus,(lo,hi,sigma) in CONTINUOUS.items():
        old=getattr(genome,locus)
        if rng.random()<policy.continuous_probability:
            new=min(hi,max(lo,old+rng.gauss(0.,sigma)))
            if new!=old:changes[locus]=new;events.append(dict(locus=locus,before=old,after=new))
    values=list(genome.neural)
    for i,old in enumerate(values):
        if rng.random()<policy.neural_probability:
            new=old+rng.gauss(0.,policy.neural_sigma)
            if new!=old:
                values[i]=new;events.append(dict(locus=f'neural:{i}',before=old,after=new))
    changes['neural']=tuple(values)
    return replace(genome,**changes),events

def birth(a,b,*,generation,index,seed,policy=DEFAULT,mode='whole'):
    if mode not in ('clone','whole','modules'):raise ValueError("invalid mode")
    if generation<=a.generation or (b is not None and generation<=b.generation) or index<0:
        raise ValueError("invalid pedigree")
    if (mode=='clone')!=(b is None):raise ValueError("clone requires one parent; crossover two")
    parents=(a.individual_id,) if b is None else (a.individual_id,b.individual_id)
    key=dict(seed=seed,generation=generation,index=index,parents=parents,
        parent_hashes=[a.genome.fingerprint]+([] if b is None else [b.genome.fingerprint]),mode=mode,policy=asdict(policy))
    rng=random.Random(int(fingerprint(key),16))
    if b is None:
        inherited=a.genome;donors=None
    else:inherited,donors=recombine(a.genome,b.genome,rng,mode)
    genome,events=mutate(inherited,rng,policy)
    child=Individual('I-'+fingerprint(key),generation,parents,genome)
    return child,dict(child=child.individual_id,parents=parents,generation=generation,
        birth_key=key,donors=donors,inherited_hash=inherited.fingerprint,
        child_hash=genome.fingerprint,mutations=events)

def verify(a,b,child,event):
    """Reconstruct from pedigree and explicit recorded donors/mutation events."""
    assert child.individual_id==event['child']=='I-'+fingerprint(event['birth_key'])
    assert child.parents==event['parents'] and child.generation==event['generation']
    donors=event['donors']
    if b is None:
        assert donors is None;inherited=a.genome
    else:
        blocks=(tuple(range(dna.WEIGHT_COUNT)),) if donors['mode']=='whole' else BLOCKS
        assert len(donors['neural_blocks'])==len(blocks)
        neural=[0.]*dna.WEIGHT_COUNT
        for block,donor in zip(blocks,donors['neural_blocks']):
            assert donor in (0,1)
            for i in block:neural[i]=(a,b)[donor].genome.neural[i]
        assert set(donors['loci'])==set(LOCI)
        alleles={}
        for locus,donor in donors['loci'].items():
            assert donor in (0,1);alleles[locus]=getattr((a,b)[donor].genome,locus)
        inherited=dna.Genome(neural=tuple(neural),**alleles)
    assert inherited.fingerprint==event['inherited_hash']
    values=list(inherited.neural);changes={};seen=set()
    for item in event['mutations']:
        locus=item['locus'];assert locus not in seen;seen.add(locus)
        if locus.startswith('neural:'):
            idx=int(locus.split(':')[1]);assert values[idx]==item['before'];values[idx]=item['after']
        else:
            assert locus in LOCI and getattr(inherited,locus)==item['before'];changes[locus]=item['after']
        assert item['before']!=item['after']
    reconstructed=replace(inherited,neural=tuple(values),**changes)
    assert reconstructed==child.genome and reconstructed.fingerprint==event['child_hash']

def run():
    initial=founders();assert len(initial)==240
    result={}
    for mode,policy,label in (('clone',OFF,'clone_exact'),('whole',OFF,'whole_exact'),
        ('modules',OFF,'modules_exact'),('whole',DEFAULT,'whole_mutation'),('modules',DEFAULT,'modules_mutation')):
        rng=random.Random(2802);population=initial;records=[];counts={};hashes={x.genome.fingerprint for x in initial}
        for generation in range(1,11):
            children=[]
            for index in range(48):
                a=rng.choice(population);b=None if mode=='clone' else rng.choice(population)
                child,event=birth(a,b,generation=generation,index=index,seed=2802,policy=policy,mode=mode)
                verify(a,b,child,event)
                assert birth(a,b,generation=generation,index=index,seed=2802,policy=policy,mode=mode)==(child,event)
                assert dna.Genome.decode(child.genome.encode())==child.genome
                if policy==OFF:assert not event['mutations']
                if mode=='clone':assert child.genome==a.genome
                for item in event['mutations']:
                    locus=item['locus'].split(':')[0];counts[locus]=counts.get(locus,0)+1
                children.append(child);records.append(dict(individual=child.record(),transmission=event))
                hashes.add(child.genome.fingerprint)
            population=tuple(children)
        assert len({r['individual']['individual_id'] for r in records})==480
        result[label]=dict(births=len(records),mutation_events=counts,distinct_genomes_seen=len(hashes),
            final_distinct=len({x.genome.fingerprint for x in population}),records=records)
    # Functional decoding checks on a representative child from each mode.
    smoke=[]
    for label,group in result.items():
        record=group['records'][-1]['individual']
        genome=dna.Genome.decode(canonical(record['genome']))
        a=dna.episode(genome,45100,0,80);b=dna.episode(genome,45100,0,80)
        assert a==b
        smoke.append(dict(mode=label,hash=genome.fingerprint,steps=a['steps'],identical=True))
    return dict(founders=[x.record() for x in initial],groups=result,smoke=smoke,
        births_verified=sum(x['births'] for x in result.values()),selection_performed=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    result=run();path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(canonical(result))
    print(json.dumps(dict(founders=len(result['founders']),births_verified=result['births_verified'],
        groups={k:{a:b for a,b in v.items() if a!='records'} for k,v in result['groups'].items()},
        smoke=result['smoke'],selection_performed=False),indent=2))
