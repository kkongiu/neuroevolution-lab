"""R30B2: retrospective mutation catalog and counterfactual assays, not selection."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from neuroevolution import flyloop_r30b as source, flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_integrated as integrated
m=source.m
g=source.g
SEEDS=source.SEEDS
SOLO=((48400,0,10.),(48400,0,90.),(48401,1,10.),(48401,1,90.))
SOCIAL=((48402,2),(48403,5))
HORIZON=1200

def founders(seed):
    base=replace(life.enc.dna.founder(seed,'turn',True),satiety_enabled=True,
        satiety_threshold=50.,satiety_sensitivity=.06)
    return {f'A-{i}':(g.Individual(f'A-{i}',0,(),base if i==0 else replace(base,brake='constant')),
        m.ReproductiveGenes()) for i in range(2)}

def reconstruct(row):
    bank=founders(row['seed']);records={o['id']:o for o in row['records']}
    found=[]
    for birth in row['births']:
        e=birth['event'];k=e['birth_key'];a,b=(bank[p] for p in e['parents'])
        original,ev=g.birth(a[0],b[0],generation=k['generation'],index=k['index'],seed=k['seed'],
            policy=g.OFF,mode=k['mode'])
        assert original.individual_id==birth['child']
        assert ev['donors']==e['donors'] and original.genome.fingerprint==e['inherited_hash']
        before=m.ReproductiveGenes(**{key:getattr((a,b)[d][1],key) for key,d in e['reproductive_donors'].items()})
        after=m.ReproductiveGenes(**e['reproductive_genes'])
        genome=original.genome
        if 'rare_mutation' in e:
            v=e['rare_mutation'];locus=v['locus']
            if locus.startswith('neural:'):
                i=int(locus.split(':')[1]);weights=list(genome.neural)
                assert weights[i]==v['before'];weights[i]=v['after'];genome=replace(genome,neural=tuple(weights))
            elif locus.startswith('repro:'):
                key=locus.split(':')[1]
                assert getattr(before,key)==v['before']
                assert after==replace(before,**{key:v['after']})
            else:
                assert getattr(genome,locus)==v['before'];genome=replace(genome,**{locus:v['after']})
            if not locus.startswith('repro:'):assert before==after
            desc=row['variants'][v['variant_id']]
            found.append(dict(**desc,seed=row['seed'],env=row['env'],interval=row['interval'],rep=row['rep'],
                original=json.loads(original.genome.encode()),mutant=json.loads(genome.encode()),
                original_repro=vars(before),mutant_repro=vars(after),
                origin_record=records[birth['child']]))
        else:assert before==after and not e['mutations']
        child=replace(original,genome=genome)
        g.verify(a[0],b[0],child,dict(e,parents=tuple(e['parents'])))
        assert child.genome.fingerprint==records[birth['child']]['genome']==e['child_hash']
        bank[child.individual_id]=(child,after)
    assert set(bank)==set(records)
    assert len(found)==len(row['variants'])
    return found

def catalog(directory):
    found=[]
    for seed in SEEDS:
        p=list(Path(directory).rglob(f'{seed}.json'));assert len(p)==1
        for row in json.loads(p[0].read_text()):
            found.extend(reconstruct(row))
    assert len(found)==43
    # Mutation IDs identify deterministic events within an aquarium. Identical
    # birth keys/salts can recur across renewal intervals; scope occurrences.
    for v in found:
        v['occurrence_id']=g.fingerprint({k:v[k] for k in ('seed','env','interval','rep','variant_id')})
    assert len({v['occurrence_id'] for v in found})==43
    return sorted(found,key=lambda v:(-v['carriers'],v['occurrence_id']))

def brief(v):
    return {k:v[k] for k in ('occurrence_id','variant_id','seed','env','interval','rep','locus','before','after',
        'born','generation','carriers','transmitted','final_carriers','origin_reproduced','max_generation')}

def solo(genome,env,layout,energy):
    r,_,_=integrated.episode(genome,env,layout,initial_energy=energy,food_count=4)
    return dict(survival=int(r['survived']),meals=len(r['meals']),energy=r['final_energy'],
        cost=r['metabolic_cost'],distance=r['distance'],first_meal=r['first_meal_restricted'],damage=r['thermal_damage'])

def social(seed,genome,genes,env,interval):
    r=life.episode(seed,env,interval,'pheromone',horizon=HORIZON,limit=48,founder_override=(genome,genes))
    focal=next(x for x in r['records'] if x['id']=='A-0')
    descendants=sum('A-0' in b['parents'] for b in r['births'])
    return dict(focal_survival=int(focal['alive']),focal_meals=focal['meals'],focal_energy=focal['energy'],
        focal_lifetime=min(r['seconds'],focal['death'] if focal['death'] is not None else r['seconds']),
        focal_births=descendants,total_births=len(r['births']),alive=r['alive'],max_generation=r['max_generation'],
        capped=int(r['reason']=='safety_cap'))

def compare(rows):
    return {k:sum(r['mutant'][k]-r['original'][k] for r in rows)/len(rows) for k in rows[0]['original']}

def assay(v,cache):
    a,b=(integrated.dna.Genome.decode(g.canonical(v[k])) for k in ('original','mutant'))
    x,y=(m.ReproductiveGenes(**v[k]) for k in ('original_repro','mutant_repro'))
    def memo(key,fn):
        if key not in cache:cache[key]=fn()
        return cache[key]
    singles=[];pairs=[]
    for case in SOLO:
        singles.append(dict(case=case,original=memo(('solo',a.fingerprint,case),lambda:solo(a,*case)),
            mutant=memo(('solo',b.fingerprint,case),lambda:solo(b,*case))))
    for case in SOCIAL:
        def evaluate(genome,genes):
            key=('social',v['seed'],genome.fingerprint,g.canonical(vars(genes)),case)
            return memo(key,lambda:social(v['seed'],genome,genes,*case))
        pairs.append(dict(case=case,original=evaluate(a,x),mutant=evaluate(b,y)))
    if v['locus'].startswith('repro:'):assert all(r['original']==r['mutant'] for r in singles)
    return dict(**brief(v),solo=singles,social=pairs,solo_delta=compare(singles),social_delta=compare(pairs))

def shard(catalog_path,seed,out):
    variants=[v for v in json.loads(Path(catalog_path).read_text()) if v['seed']==seed]
    cache={};rows=[assay(v,cache) for v in variants]
    Path(out).write_text(g.canonical(rows))
    print(seed,len(rows),'variants',len(cache),'unique assays',flush=True)

def combine(directory,catalog_path):
    rows=[]
    for seed in SEEDS:
        p=list(Path(directory).rglob(f'{seed}.json'));assert len(p)==1
        rows.extend(json.loads(p[0].read_text()))
    expected=json.loads(Path(catalog_path).read_text())
    assert len(rows)==len(expected)==43
    assert {v['occurrence_id'] for v in rows}=={v['occurrence_id'] for v in expected}
    rows.sort(key=lambda v:(-v['carriers'],v['occurrence_id']))
    return dict(variants=rows,summary=[{k:v[k] for k in ('occurrence_id','variant_id','locus','before','after','carriers','final_carriers','solo_delta','social_delta')} for v in rows])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--catalog-from');p.add_argument('--catalog')
    p.add_argument('--seed',type=int);p.add_argument('--combine');p.add_argument('--out',required=True);a=p.parse_args()
    if a.catalog_from:
        r=catalog(a.catalog_from);Path(a.out).write_text(g.canonical(r));print(json.dumps([brief(v) for v in r],indent=2))
    elif a.combine:
        r=combine(a.combine,a.catalog);Path(a.out).write_text(g.canonical(r));print(json.dumps(r['summary'],indent=2))
    else:shard(a.catalog,a.seed,a.out)
