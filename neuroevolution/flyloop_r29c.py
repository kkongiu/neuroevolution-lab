"""R29C pilot: deterministic selection in integrated distributed-food physiology."""
import argparse,json,random,math
from dataclasses import replace
from neuroevolution import flyloop_r29b as food
from pathlib import Path
from neuroevolution import flyloop_r28b as genetics, flyloop_r28a as dna

POPULATION=48
PARENTS=12
GENERATIONS=5
# Each suite: all validated geometry/timing families, intentionally stress-weighted reserves.
SCENARIOS=((10.,1,0,'regular'),(25.,2,60,'regular'),(10.,2,60,'alternating'),
    (25.,2,120,'regular'),(10.,2,120,'alternating'),(25.,2,180,'alternating'),
    (10.,2,180,'regular'),(90.,4,0,'regular'),(25.,4,0,'regular'),
    (10.,8,0,'regular'),(90.,8,0,'regular'),(90.,1,0,'regular'))
def suite(envs):
    return tuple((*envs[i%4],*case) for i,case in enumerate(SCENARIOS))
TRAIN=suite(((45102,0),(45103,1),(45104,0),(45105,1)))
HOLDOUT=suite(((46100,0),(46101,1),(46102,0),(46103,1)))
MODES=('selected_clone','selected_mutation','neutral_mutation')

def score(episodes):
    n=len(episodes)
    if not n:raise ValueError('empty evaluation')
    return dict(survival=sum(x['survived'] for x in episodes)/n,
        repeated=sum(len(x['meals'])>=5 for x in episodes)/n,
        damage=sum(x['thermal_damage'] for x in episodes)/n,
        energy=sum(x['final_energy'] for x in episodes)/n,
        cost=sum(x['metabolic_cost'] for x in episodes)/n,
        meals=sum(len(x['meals']) for x in episodes)/n,
        distance=sum(x['distance'] for x in episodes)/n,
        first_meal=sum(x['first_meal_restricted'] for x in episodes)/n)

def rank_key(s):
    # No bonus for immobility or distance; cost only breaks ties after survival,
    # repeated feeding, damage and final reserves.
    return (-s['survival'],-s['repeated'],s['damage'],-s['energy'],s['cost'])

def ranked(population,evaluations):
    return sorted(population,key=lambda x:(rank_key(evaluations[x.genome.fingerprint]),x.genome.fingerprint,x.individual_id))

def initial(seed):
    bank=genetics.founders()
    # Each of the 24 neural lineages represented twice, distinct sensory/motor
    # variants sampled from its ten combinations, before any fitness evaluation.
    rng=random.Random(seed)
    sampled=[x for i in range(0,len(bank),10) for x in rng.sample(bank[i:i+10],2)]
    variants=['off','late','gradual']*16
    rng.shuffle(variants)
    result=[]
    for x,v in zip(sampled,variants):
        params=food.integrated.sat.MODES[v]
        g=x.genome if params is None else replace(x.genome,satiety_enabled=True,
            satiety_threshold=params[0],satiety_sensitivity=params[1])
        result.append(replace(x,genome=g))
    return tuple(result)

def reproduce(population,scores,mode,seed,generation):
    if mode not in MODES:raise ValueError(mode)
    if len(population)!=POPULATION:raise ValueError('population size')
    rng=random.Random(seed*1009+generation)
    if mode=='neutral_mutation':
        parents=rng.sample(sorted(population,key=lambda x:x.individual_id),PARENTS)
    else:
        parents=ranked(population,scores)[:PARENTS]
    # Matched parent pool and 12 retained copies in every arm. New individual
    # IDs record generation even when the genome is cloned without mutation.
    children=[];events=[]
    for i in range(POPULATION):
        if i<PARENTS:
            a=parents[i];b=None;operator='clone';policy=genetics.OFF
        elif mode=='selected_clone':
            a=rng.choice(parents);b=None;operator='clone';policy=genetics.OFF
        else:
            a,b=rng.choices(parents,k=2);operator='whole';policy=genetics.DEFAULT
        c,e=genetics.birth(a,b,generation=generation,index=i,seed=seed,mode=operator,policy=policy)
        genetics.verify(a,b,c,e)
        children.append(c);events.append(e)
    assert len({x.individual_id for x in children})==POPULATION
    return tuple(children),events

def life(genome,case):
    env,layout,energy,count,angle,timing=case
    factory=None if count!=2 else lambda w,e,l,h:food.plan(w,e,l,h,angle,timing)
    r,_,_=food.integrated.episode(genome,env,layout,initial_energy=energy,
        cost_mode='work',food_count=count,food_plan_factory=factory)
    return r

def evaluate(population,contexts,cache):
    scores={}
    for x in population:
        h=x.genome.fingerprint
        key=(h,contexts)
        if key not in cache:
            episodes=[life(x.genome,case) for case in contexts]
            aggregate=score(episodes)
            for energy in (10.,25.,90.):
                subset=[r for r,c in zip(episodes,contexts) if c[2]==energy]
                if subset:aggregate[f'survival_E{int(energy)}']=sum(r['survived'] for r in subset)/len(subset)
            for i,r in enumerate(episodes):
                aggregate[f'case_{i}_survival']=int(r['survived'])
                aggregate[f'case_{i}_energy']=r['final_energy']
            cache[key]=aggregate
        scores[h]=cache[key]
    return scores

def describe(population,scores):
    n=len(population)
    metrics={k:sum(scores[x.genome.fingerprint][k] for x in population)/n for k in next(iter(scores.values()))}
    frequencies={k:{str(v):sum(getattr(x.genome,k)==v for x in population)/n for v in choices}
        for k,choices in genetics.CATEGORICAL.items()}
    continuous={}
    for k in genetics.CONTINUOUS:
        vals=[getattr(x.genome,k) for x in population]
        continuous[k]=dict(mean=sum(vals)/n,min=min(vals),max=max(vals))
    active=[x.genome for x in population if x.genome.satiety_enabled]
    active_satiety={k:sum(getattr(g,k) for g in active)/len(active) if active else None
        for k in ('satiety_threshold','satiety_sensitivity')}
    return dict(metrics=metrics,allele_frequencies=frequencies,continuous=continuous,
        active_satiety=active_satiety,distinct=len(scores),
        neural_diversity=len({x.genome.neural for x in population}))

def run(seed,mode):
    population=initial(seed);cache={};history=[]
    assert set(TRAIN).isdisjoint(HOLDOUT)
    for generation in range(GENERATIONS+1):
        scores=evaluate(population,TRAIN,cache)
        entry=dict(generation=generation,**describe(population,scores),
            individuals=[x.record() for x in population],scores=scores)
        history.append(entry)
        if generation<GENERATIONS:
            population,entry['births']=reproduce(population,scores,mode,seed,generation+1)
        print(f'{seed} {mode} generation {generation} complete',flush=True)
    # Held-out data read only after final generation, never influences breeding.
    first=initial(seed)
    first_test=evaluate(first,HOLDOUT,cache)
    final_test=evaluate(population,HOLDOUT,cache)
    return dict(seed=seed,mode=mode,history=history,
        heldout_initial=describe(first,first_test),heldout_final=describe(population,final_test),
        physiology='integrated_work_R29B',train=TRAIN,holdout=HOLDOUT,
        unique_evaluations=len(cache),diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--out',required=True);p.add_argument('--approve-selection',action='store_true')
    a=p.parse_args()
    if not a.approve_selection:p.error('Explicit experiment review required before execution')
    result=run(a.seed,a.mode)
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(genetics.canonical(result))
    print(json.dumps({k:v for k,v in result.items() if k!='history'},indent=2))
