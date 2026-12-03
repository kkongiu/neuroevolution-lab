"""R30A: isolated physiological mating transaction, no population ranking.
External kinematics in this bench; not yet a multi-organism aquarium.
"""
import argparse,math
from dataclasses import dataclass,replace,asdict
from pathlib import Path
from neuroevolution import flyloop_r28b as genetics

@dataclass(frozen=True)
class ReproductiveGenes:
    threshold:float=55.
    emission:float=1.
    sensitivity:float=1.
    investment:float=12.
    cooldown:float=20.
    def __post_init__(self):
        for k,lo,hi in (('threshold',30.,90.),('emission',0.,1.),('sensitivity',0.,2.),
                        ('investment',8.,20.),('cooldown',5.,60.)):
            v=getattr(self,k)
            if not math.isfinite(v) or not lo<=v<=hi:raise ValueError(k)

MATURITY=30.
CONTACT=.8
RANGE=6.
SIGNAL_MIN=.1
MIN_RESERVE=15.
OVERHEAD=3.
@dataclass(frozen=True)
class Organism:
    individual:genetics.Individual
    genes:ReproductiveGenes
    position:tuple
    energy:float
    age:float
    refractory:float=0.
    integrity:float=100.
    def __post_init__(self):
        if len(self.position)!=2 or any(not math.isfinite(v) for v in self.position):raise ValueError('position')
        if not all(math.isfinite(v) for v in (self.energy,self.age,self.refractory,self.integrity)):raise ValueError('state')
        if not (0<=self.energy<=100 and 0<=self.integrity<=100 and self.age>=0 and self.refractory>=0):raise ValueError('state')
    @property
    def id(self):return self.individual.individual_id
    @property
    def alive(self):return self.energy>0 and self.integrity>0
    def record(self):
        return dict(individual=self.individual.record(),genes=asdict(self.genes),
            position=self.position,energy=self.energy,age=self.age,refractory=self.refractory,integrity=self.integrity)

def available(o, *, use_gene_threshold=True, reserve=MIN_RESERVE, overhead=OVERHEAD):
    threshold=o.genes.threshold if use_gene_threshold else 0.
    return (o.alive and o.age>=MATURITY and o.refractory==0 and
        o.energy>=max(threshold,reserve+o.genes.investment+overhead))

def signal(receiver,emitter, *, use_gene_threshold=True, reserve=MIN_RESERVE, overhead=OVERHEAD):
    if receiver.id==emitter.id or not receiver.alive or not available(emitter,use_gene_threshold=use_gene_threshold,reserve=reserve,overhead=overhead):return 0.
    return min(1.,receiver.genes.sensitivity*emitter.genes.emission*
               max(0.,1.-math.dist(receiver.position,emitter.position)/RANGE))

def sectors(receiver,others,heading,angles):
    """Directional local chemical readings. No partner identifiers or genome input to controller."""
    out=[]
    for angle in angles:
        p=(receiver.position[0]+.25*math.cos(heading+angle),
           receiver.position[1]+.25*math.sin(heading+angle))
        probe=replace(receiver,position=p)
        out.append(max((signal(probe,o) for o in others),default=0.))
    return tuple(out)

def compatible(a,b, *, use_gene_threshold=True, reserve=MIN_RESERVE, overhead=OVERHEAD):
    return (a.id!=b.id and available(a,use_gene_threshold=use_gene_threshold,reserve=reserve,overhead=overhead) and available(b,use_gene_threshold=use_gene_threshold,reserve=reserve,overhead=overhead) and
        math.dist(a.position,b.position)<=CONTACT and
        min(signal(a,b,use_gene_threshold=use_gene_threshold,reserve=reserve,overhead=overhead),signal(b,a,use_gene_threshold=use_gene_threshold,reserve=reserve,overhead=overhead))>=SIGNAL_MIN)

def choices(population, *, use_gene_threshold=True, reserve=MIN_RESERVE, overhead=OVERHEAD):
    """Local preference by sensed signal, then distance; stable id only resolves exact ties.
    Accept only mutual first choice; no external fitness score or forced pairing."""
    if len({o.id for o in population})!=len(population):raise ValueError('duplicate id')
    preferred={}
    for a in population:
        options=[b for b in population if compatible(a,b,use_gene_threshold=use_gene_threshold,reserve=reserve,overhead=overhead)]
        if options:
            b=min(options,key=lambda b:(-signal(a,b,use_gene_threshold=use_gene_threshold,reserve=reserve,overhead=overhead),math.dist(a.position,b.position),b.id))
            preferred[a.id]=b.id
    return tuple(sorted((a,b) for a,b in preferred.items() if a<b and preferred.get(b)==a))

def reproduce(a,b,seed,index, *, use_gene_threshold=True, reserve=MIN_RESERVE, overhead=OVERHEAD):
    if not compatible(a,b,use_gene_threshold=use_gene_threshold,reserve=reserve,overhead=overhead):raise ValueError('incompatible pair')
    a,b=sorted((a,b),key=lambda o:o.id)
    generation=max(a.individual.generation,b.individual.generation)+1
    child,event=genetics.birth(a.individual,b.individual,generation=generation,
        index=index,seed=seed,policy=genetics.OFF,mode='whole')
    genetics.verify(a.individual,b.individual,child,event)
    assert not event['mutations']
    # Reproductive loci inherited independently with deterministic donor bits.
    key=dict(birth=event['birth_key'],reproductive_parents=[asdict(a.genes),asdict(b.genes)])
    donors={k:int(genetics.fingerprint(dict(key=key,locus=k)),16)%2 for k in asdict(a.genes)}
    genes=ReproductiveGenes(**{k:getattr((a,b)[d].genes,k) for k,d in donors.items()})
    event.update(reproductive_donors=donors,reproductive_genes=asdict(genes))
    newborn=Organism(child,genes,tuple((x+y)/2 for x,y in zip(a.position,b.position)),
        a.genes.investment+b.genes.investment,0.)
    pa=replace(a,energy=a.energy-a.genes.investment-overhead,refractory=a.genes.cooldown)
    pb=replace(b,energy=b.energy-b.genes.investment-overhead,refractory=b.genes.cooldown)
    assert min(pa.energy,pb.energy)>=reserve and not available(newborn)
    assert abs(a.energy+b.energy-pa.energy-pb.energy-newborn.energy-2*overhead)<1e-9
    return pa,pb,newborn,event

def mating_step(population,seed,index=0):
    by_id={o.id:o for o in population}
    pairs=choices(population);events=[]
    before=sum(o.energy for o in population)
    for a,b in pairs:
        pa,pb,c,e=reproduce(by_id[a],by_id[b],seed,index+len(events))
        assert c.id not in by_id
        by_id.update({a:pa,b:pb,c.id:c});events.append(e)
    result=tuple(by_id[k] for k in sorted(by_id))
    assert abs(before-sum(o.energy for o in result)-2*OVERHEAD*len(events))<1e-8
    return result,events

def advance_clock(o,dt):
    if not math.isfinite(dt) or dt<0:raise ValueError('dt')
    return replace(o,age=o.age+dt,refractory=max(0.,o.refractory-dt))

def bench(seed):
    bank=genetics.founders()
    a=Organism(bank[0],ReproductiveGenes(),(0.,0.),80.,40.)
    b=Organism(bank[1],ReproductiveGenes(threshold=60.,investment=16.,cooldown=25.),(.65,0.),85.,40.)
    scenarios={
        'eligible':(a,b),'immature':(a,replace(b,age=29.)),
        'hungry':(a,replace(b,energy=30.)),'far':(a,replace(b,position=(1.,0.))),
        'silent':(a,replace(b,genes=replace(b.genes,emission=0.))),
        'insensitive':(a,replace(b,genes=replace(b.genes,sensitivity=0.))),
        'cooldown':(a,replace(b,refractory=1.)),'dead':(a,replace(b,integrity=0.)),
        'competing':(a,b,Organism(bank[2],ReproductiveGenes(),(.7,0.),90.,40.))}
    rows={}
    for name,pop in scenarios.items():
        out,events=mating_step(pop,seed)
        assert (out,events)==mating_step(tuple(reversed(pop)),seed)
        assert len(events)==int(name in ('eligible','competing'))
        rows[name]=dict(births=len(events),population=[o.record() for o in out],events=events)
    # Second immediate birth forbidden; clock alone cannot replenish spent energy.
    out,events=mating_step((a,b),seed)
    assert not mating_step(out,seed,index=1)[1]
    grown=tuple(advance_clock(o,30.) for o in out)
    later,events2=mating_step(grown,seed,index=1)
    assert len(events2)==1 and len(later)==4
    assert not mating_step(tuple(advance_clock(o,30.) for o in later),seed,index=2)[1]
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    result={str(seed):bench(seed) for seed in range(3000,3040)}
    Path(a.out).write_text(genetics.canonical(result))
    print(genetics.canonical(dict(seeds=len(result),scenarios=sum(len(v) for v in result.values()),
        births=sum(x['births'] for v in result.values() for x in v.values()),mutations=0)))
