"""MutantFly: rare birth mutations, no fitness ranking or structural changes."""
import argparse,hashlib,json,random,math
from dataclasses import asdict,replace
from pathlib import Path
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30a_sustainability as audit
m=life.m
g=m.genetics
SEEDS=life.SEEDS
CONTEXTS=(48200,48201,48300,48301)
INTERVALS=(2,3,5)
HORIZON=2400
LIMIT=48
ARMS=('off','rare')
PROBABILITY=.05
REPLICATES=(0,1)
REPRO={'threshold':(30.,90.,3.),'emission':(0.,1.,.05),
       'sensitivity':(0.,2.,.08),'investment':(8.,20.,1.),'cooldown':(5.,60.,2.)}

def perturb(old,lo,hi,sigma,rng):
    # Reflect at bounds rather than clipping to a point mass.
    x=old+rng.gauss(0.,sigma)
    w=hi-lo
    return lo+w-abs((x-lo)%(2*w)-w)

def transform(a,b,child,event,salt,probability=PROBABILITY):
    if not 0<=probability<=1:raise ValueError('probability')
    # Independent stream from crossover and ecology. Only a committed birth calls this.
    key=dict(domain='R30B-v1',birth=event['birth_key'],salt=salt)
    rng=random.Random(int(g.fingerprint(key),16))
    if rng.random()>=probability:return child,event
    c=child.individual;genome=c.genome;genes=child.genes
    p=rng.random();event=dict(event)
    if p<.6:
        idx=rng.randrange(len(genome.neural));v=list(genome.neural);old=v[idx]
        new=old+rng.gauss(0.,.025);v[idx]=new
        genome=replace(genome,neural=tuple(v));locus=f'neural:{idx}'
    elif p<.7:
        locus=rng.choice(tuple(g.CATEGORICAL));old=getattr(genome,locus)
        new=rng.choice(tuple(x for x in g.CATEGORICAL[locus] if x!=old))
        genome=replace(genome,**{locus:new})
    elif p<.85:
        locus=rng.choice(tuple(g.CONTINUOUS));lo,hi,sigma=g.CONTINUOUS[locus]
        old=getattr(genome,locus);new=perturb(old,lo,hi,sigma,rng)
        genome=replace(genome,**{locus:new})
    else:
        k=rng.choice(tuple(REPRO));lo,hi,sigma=REPRO[k]
        old=getattr(genes,k);new=perturb(old,lo,hi,sigma,rng)
        genes=replace(genes,**{k:new});locus='repro:'+k
    if new==old:return child,event
    change=dict(locus=locus,before=old,after=new)
    if locus.startswith('repro:'):
        event['reproductive_mutations']=[change]
    else:event['mutations']=[change]
    event['reproductive_genes']=asdict(genes)
    event['child_hash']=genome.fingerprint
    event['rare_mutation']=dict(change,variant_id=g.fingerprint(dict(key=key,change=change)))
    c=replace(c,genome=genome)
    a,b=sorted((a,b),key=lambda o:o.id)
    g.verify(a.individual,b.individual,c,event)
    for k,d in event['reproductive_donors'].items():
        inherited=getattr((a,b)[d].genes,k)
        expected=new if locus=='repro:'+k else inherited
        assert getattr(genes,k)==expected
    return replace(child,individual=c,genes=genes),event

def pedigree(r):
    """Track origin of each mutated allele, not just shared numeric value.
    Whole-circuit inheritance means all neural variants follow the same donor.
    """
    carriers={'A-0':{},'A-1':{}}
    variants={};parent_counts={}
    for birth in r['births']:
        e=birth['event'];a,b=e['parents'];k=birth['child']
        parents=(carriers[a],carriers[b])
        tags={}
        for locus in sorted(set(parents[0])|set(parents[1])):
            if locus.startswith('neural:'):donor=e['donors']['neural_blocks'][0]
            elif locus.startswith('repro:'):donor=e['reproductive_donors'][locus[6:]]
            else:donor=e['donors']['loci'][locus]
            if locus in parents[donor]:tags[locus]=parents[donor][locus]
        if 'rare_mutation' in e:
            v=e['rare_mutation'];vid=v['variant_id']
            assert vid not in variants
            variants[vid]=dict(v,origin=k,born=birth['time'],generation=birth['generation'])
            tags[v['locus']]=vid
        carriers[k]=tags
        for p in (a,b):parent_counts[p]=parent_counts.get(p,0)+1
    by_id={o['id']:o for o in r['records']}
    assert set(carriers)==set(by_id)
    for vid,v in variants.items():
        ids=[k for k,tags in carriers.items() if vid in tags.values()]
        origin=v['origin']
        v.update(carriers=len(ids),transmitted=len(ids)-1,
            carrier_reproduction=sum(parent_counts.get(k,0) for k in ids),
            origin_reproduced=bool(parent_counts.get(origin,0)),
            final_carriers=sum(by_id[k]['alive'] for k in ids),
            max_generation=max(by_id[k]['generation'] for k in ids),
            carrier_ids=ids)
    return dict(variants=variants,carrier_tags=carriers,
        mutated_births=len(variants),transmitted_variants=sum(v['transmitted']>0 for v in variants.values()),
        surviving_variants=sum(v['final_carriers']>0 for v in variants.values()),
        living_carriers=sum(bool(carriers[k]) and v['alive'] for k,v in by_id.items()))

def trial(seed,env,interval,arm,rep,horizon=HORIZON):
    # Replicates vary only mutation draws, not founder/environment/crossover.
    # The OFF run is identical across replicates and is computed once.
    hook=None if arm=='off' else lambda a,b,c,e:transform(a,b,c,e,salt=rep)
    r=life.episode(seed,env,interval,'pheromone',horizon=horizon,limit=LIMIT,birth_transform=hook)
    assert abs(180-r['cost']+r['gain']-6*len(r['births'])-r['energy'])<1e-6
    assert r['supplied']==len(range(0,round(r['seconds']/life.DT),20*interval))
    assert len(r['records'])==len(r['deaths'])+r['alive']
    r.update(arm=arm,rep=rep,**pedigree(r))
    if arm=='off':assert r['mutated_births']==0
    assert r['mutated_births']<=len(r['births'])
    return r

def shard(seed,out):
    rows=[]
    for env in CONTEXTS:
        for interval in INTERVALS:
            rows.append(trial(seed,env,interval,'off',0))
            for rep in REPLICATES:rows.append(trial(seed,env,interval,'rare',rep))
            print(seed,env,interval,'complete',flush=True)
    path=Path(out);path.mkdir(parents=True,exist_ok=True)
    (path/f'{seed}.json').write_text(g.canonical(rows))

def summarize(rows):
    n=len(rows);full=[r for r in rows if r['reason']!='safety_cap']
    variants=[v for r in rows for v in r['variants'].values()]
    births=sum(len(r['births']) for r in rows)
    return dict(n=n,censored=n-len(full),births=births,mutations=len(variants),
        mutation_fraction=len(variants)/births if births else None,
        transmitted=sum(v['transmitted']>0 for v in variants),
        surviving_variants=sum(v['final_carriers']>0 for v in variants),
        max_carriers=max((v['carriers'] for v in variants),default=0),
        living_carriers=sum(r['living_carriers'] for r in full),
        max_generation=max(r['max_generation'] for r in rows),
        g2=sum(r['max_generation']>=2 for r in rows)/n,
        extinction=sum(r['alive']==0 for r in full)/len(full) if full else None,
        alive_at_end=sum(r['alive'] for r in full)/len(full) if full else None,
        variant_classes={k:sum((v['locus'].split(':')[0] if ':' in v['locus'] else
            ('categorical' if v['locus'] in g.CATEGORICAL else 'continuous'))==k for v in variants)
            for k in ('neural','repro','categorical','continuous')})

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        expected={(seed,e,i,a,rep) for e in CONTEXTS for i in INTERVALS for a in ARMS
            for rep in ((0,) if a=='off' else REPLICATES)}
        assert len(part)==len(expected)
        assert {(r['seed'],r['env'],r['interval'],r['arm'],r['rep']) for r in part}==expected
        rows.extend(part)
    summary={f'{i}/{a}':summarize([r for r in rows if (r['interval'],r['arm'])==(i,a)])
        for i in INTERVALS for a in ARMS}
    return dict(summary=summary,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--combine')
    p.add_argument('--out',required=True);a=p.parse_args()
    if a.combine:
        r=combine(a.combine);Path(a.out).write_text(g.canonical(r));print(json.dumps(r['summary'],indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
