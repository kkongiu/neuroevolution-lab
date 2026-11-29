"""Summarize G50 without influencing selection."""
import argparse,json
from pathlib import Path
from neuroevolution import flyloop_r29d as m

def combine(directory):
    out={}
    for seed in (2803,2804):
        for mode in m.s.MODES:
            p=Path(directory)/f'g50-{seed}-{mode}'/'first.json'
            r=json.loads(p.read_text())
            assert r['completed'] and r['pilot_exact']
            assert (r['seed'],r['mode'],r['next_generation'])==(seed,mode,50)
            assert [h['generation'] for h in r['history']]==list(range(51))
            assert r['fresh']==[list(c) for c in m.FRESH]
            assert set(r['heldout'])=={'0','5','10','20','30','40','50'}
            for h in r['history']:
                assert len(h['individuals'])==48
                if h['generation']<50:assert len(h['births'])==48
            out[f'{seed}/{mode}']=dict(
                heldout=r['heldout'],unique_lives=r['unique_lives'],
                train=[{k:v for k,v in h.items() if k not in ('scores','individuals','births')} for h in r['history']])
    for seed in (2803,2804):
        assert all(out[f'{seed}/{mode}']['heldout']['0']==out[f'{seed}/selected_clone']['heldout']['0'] for mode in m.s.MODES)
    return dict(runs=out,unique_lives_per_pass=sum(r['unique_lives'] for r in out.values()),fresh=m.FRESH)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    d=combine(a.directory);Path(a.out).write_text(m.s.genetics.canonical(d))
    print(json.dumps(dict(runs={k:dict(heldout={g:dict(metrics={i:j for i,j in v['metrics'].items() if not i.startswith('case_')},distinct=v['distinct'],
        neural_diversity=v['neural_diversity'],alleles=v['allele_frequencies'],active_satiety=v['active_satiety']) for g,v in r['heldout'].items()},
        train=[dict(g=h['generation'],survival=h['metrics']['survival'],energy=h['metrics']['energy'],distinct=h['distinct']) for h in r['train']])
        for k,r in d['runs'].items()},unique_lives_per_pass=d['unique_lives_per_pass']),indent=2))
