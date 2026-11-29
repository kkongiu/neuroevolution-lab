"""R29D: 50 generations with exact pilot regression and untouched final suite."""
import argparse,json
from pathlib import Path
from neuroevolution import flyloop_r29c as s

GENERATION=50
CHUNK=10
FRESH=s.suite(((47100,0),(47101,1),(47102,0),(47103,1)))
assert {c[0] for c in FRESH}.isdisjoint({c[0] for c in s.TRAIN+s.HOLDOUT})

def restore(records):
    pop=tuple(s.genetics.Individual(r['individual_id'],r['generation'],tuple(r['parents']),
        s.dna.Genome.decode(s.genetics.canonical(r['genome']))) for r in records)
    assert all(x.genome.fingerprint==r['genome_hash'] for x,r in zip(pop,records))
    assert len(pop)==s.POPULATION and len({x.individual_id for x in pop})==s.POPULATION
    return pop

def entry(pop,cache,g):
    scores=s.evaluate(pop,s.TRAIN,cache)
    return dict(generation=g,**s.describe(pop,scores),individuals=[x.record() for x in pop],scores=scores)

def advance(seed,mode,end,previous=None,pilot=None):
    assert end in range(CHUNK,GENERATION+1,CHUNK)
    if previous is None:
        assert end==CHUNK and pilot is not None
        assert (pilot['seed'],pilot['mode'])==(seed,mode)
        pop=s.initial(seed);history=[];cache={}
    else:
        assert (previous['seed'],previous['mode'],previous['next_generation'])==(seed,mode,end-CHUNK)
        pop=restore(previous['population']);history=previous['history']
        cache={(h,s.TRAIN):v for h,v in previous['train_cache'].items()}
        assert len(history)==end-CHUNK
    for g in range(end-CHUNK,end):
        row=entry(pop,cache,g)
        if g<=5:
            expected=pilot['history'][g]
            assert s.genetics.canonical(row)==s.genetics.canonical({k:v for k,v in expected.items() if k!='births'})
        pop,row['births']=s.reproduce(pop,row['scores'],mode,seed,g+1)
        if g<5:assert s.genetics.canonical(row['births'])==s.genetics.canonical(expected['births'])
        history.append(row)
        print(seed,mode,'generation',g,'complete',flush=True)
    result=dict(seed=seed,mode=mode,next_generation=end,history=history,
        population=[x.record() for x in pop],train_cache={h:v for (h,ctx),v in cache.items()},
        pilot_exact=True)
    if end==GENERATION:
        history.append(entry(pop,cache,end))
        result['train_cache']={h:v for (h,ctx),v in cache.items()}
        # Only after all reproduction has finished. No holdout feedback.
        tests={}
        for g in (0,5,10,20,30,40,50):
            p=restore(history[g]['individuals'])
            scores=s.evaluate(p,FRESH,cache)
            tests[str(g)]=s.describe(p,scores)
        result.update(fresh=FRESH,heldout=tests,
            unique_lives=12*len(cache),completed=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=s.MODES,required=True);p.add_argument('--end',type=int,required=True)
    p.add_argument('--previous');p.add_argument('--pilot');p.add_argument('--out',required=True)
    a=p.parse_args()
    load=lambda path:json.loads(Path(path).read_text()) if path else None
    r=advance(a.seed,a.mode,a.end,load(a.previous),load(a.pilot))
    Path(a.out).write_text(s.genetics.canonical(r))
    print(json.dumps(dict(seed=a.seed,mode=a.mode,next_generation=a.end,
        distinct=r['history'][-1]['distinct'],metrics=r['history'][-1]['metrics'],
        pilot_exact=r['pilot_exact']),indent=2))
