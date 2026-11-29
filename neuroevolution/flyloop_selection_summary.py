"""Aggregate independent R29C pilots; no further selection."""
import argparse,json
from pathlib import Path
from neuroevolution import flyloop_r29c as s

def combine(directory):
    runs={}
    for seed in (2803,2804):
        for mode in s.MODES:
            path=Path(directory)/f'selection-{seed}-{mode}'/'first.json'
            r=json.loads(path.read_text())
            assert (r['seed'],r['mode'])==(seed,mode)
            assert r['train']==[list(x) for x in s.TRAIN] and r['holdout']==[list(x) for x in s.HOLDOUT]
            assert [h['generation'] for h in r['history']]==list(range(s.GENERATIONS+1))
            for h in r['history']:
                assert len(h['individuals'])==s.POPULATION
                assert len({x['individual_id'] for x in h['individuals']})==s.POPULATION
                assert set(h['scores'])=={x['genome_hash'] for x in h['individuals']}
                if h['generation']<s.GENERATIONS:assert len(h['births'])==s.POPULATION
            runs[seed,mode]=r
    for seed in (2803,2804):
        a=runs[seed,s.MODES[0]]
        for mode in s.MODES[1:]:
            b=runs[seed,mode]
            assert a['history'][0]['individuals']==b['history'][0]['individuals']
            assert a['heldout_initial']==b['heldout_initial']
    metrics=('survival','repeated','energy','damage','cost','meals','distance','first_meal',
             'survival_E10','survival_E25','survival_E90')
    result={}
    for (seed,mode),r in runs.items():
        first=r['heldout_initial']['metrics'];last=r['heldout_final']['metrics']
        result[f'{seed}/{mode}']=dict(
            heldout_initial={k:first[k] for k in metrics},
            heldout_final={k:last[k] for k in metrics},
            heldout_delta={k:last[k]-first[k] for k in metrics},
            case_survival_delta=[last[f'case_{i}_survival']-first[f'case_{i}_survival'] for i in range(12)],
            history=[dict(generation=h['generation'],metrics={k:h['metrics'][k] for k in metrics},
                distinct=h['distinct'],neural_diversity=h['neural_diversity'],
                allele_frequencies=h['allele_frequencies'],active_satiety=h['active_satiety'],
                continuous=h['continuous']) for h in r['history']],
            unique_evaluations=r['unique_evaluations'])
    comparisons={}
    for seed in (2803,2804):
        selected=result[f'{seed}/selected_mutation']['heldout_final']
        comparisons[str(seed)]={mode:{k:selected[k]-result[f'{seed}/{mode}']['heldout_final'][k] for k in metrics}
            for mode in ('selected_clone','neutral_mutation')}
    return dict(runs=result,comparisons=comparisons,
        actual_unique_lives_per_pass=sum(r['unique_evaluations']*12 for r in runs.values()),
        train=s.TRAIN,holdout=s.HOLDOUT,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    d=combine(a.directory)
    Path(a.out).write_text(s.genetics.canonical(d))
    print(json.dumps(dict(runs={k:{**{i:j for i,j in v.items() if i!='history'},
        'history':[dict(generation=h['generation'],survival=h['metrics']['survival'],
        energy=h['metrics']['energy'],distinct=h['distinct'],neural_diversity=h['neural_diversity'],
        satiety_enabled=h['allele_frequencies']['satiety_enabled'],active_satiety=h['active_satiety']) for h in v['history']]}
        for k,v in d['runs'].items()},comparisons=d['comparisons'],
        actual_unique_lives_per_pass=d['actual_unique_lives_per_pass']),indent=2))
