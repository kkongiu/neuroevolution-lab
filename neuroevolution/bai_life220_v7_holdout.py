"""LIFE220: independent holdout of frozen policies in native simulated ecology."""
import argparse, json, statistics as st, platform, time
from pathlib import Path
from neuroevolution.bai_life217_online_rl import trial as rl_trial
from neuroevolution.bai_life219_direction_ablation import trial as fixed_trial
REF=48200
TARGET=(48919,49031)
ENVS=(REF,)+TARGET
CONDS=('flicker','burst')
ARMS=('native','short','relative','bandit','recall')
CONTROLS=ARMS[:-1]
SEEDS=range(260000,260016)
HORIZON=120
def trial(s,e,c,a,horizon=HORIZON):
    return (rl_trial if a=='bandit' else fixed_trial)(s,e,c,a,horizon)
def interval(xs):
    m=st.mean(xs);h=2.131450*st.stdev(xs)/4
    return dict(mean=m,lo=m-h,hi=m+h)
def geometry(r):
    return tuple(sorted(set(tuple(p[1]) for p in r['pulses'])))
def summarize(rows, elapsed):
    ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
    assert len(rows)==len(ix)==480 and set(ix)=={(s,e,c,a) for s in SEEDS for e in ENVS for c in CONDS for a in ARMS}
    def eff(r):return r['gain']/r['cost']
    metrics=dict(eff=eff,net=lambda r:r['gain']-r['cost'],survival=lambda r:r['alive']/2,
        contact=lambda r:r['contacts']+r['wall'],wall=lambda r:r['wall'],peer_ticks=lambda r:r['contacts'],
        peer_onsets=lambda r:r['peer_onsets'],meals=lambda r:r['meals'])
    means={}; effects={}; retention={}; absolute={}; checks={}
    g={str(e):geometry(ix[SEEDS.start,e,'flicker','native']) for e in ENVS}
    shape=all(geometry(ix[s,e,c,b])==g[str(e)] for s in SEEDS for e in ENVS for c in CONDS for b in ARMS)
    schedule=all(ix[s,e,c,b]['pulses']==ix[s,e,'flicker','native']['pulses'] for s in SEEDS for e in ENVS for c in CONDS for b in ARMS)
    assert all(0<=r['peer_onsets']<=r['contacts'] and r['decisions']>0 for r in rows)
    for c in CONDS:
        means[c]={str(e):{a:{k:st.mean(fn(ix[s,e,c,a]) for s in SEEDS) for k,fn in metrics.items()}
                        for a in ARMS} for e in ENVS}
        def aggregate(s,a,fn):
            return st.mean(fn(ix[s,e,c,a]) for e in TARGET)
        effects[c]={}
        for b in CONTROLS:
            effects[c][b]={k:interval([aggregate(s,'recall',fn)-aggregate(s,b,fn) for s in SEEDS])
                           for k,fn in metrics.items()}
            effects[c][b]['margin_eff']=interval([aggregate(s,'recall',eff)-1.05*aggregate(s,b,eff) for s in SEEDS])
        retention[c]=interval([aggregate(s,'recall',eff)-.85*eff(ix[s,REF,c,'recall']) for s in SEEDS])
        absolute[c]={k:interval([aggregate(s,'recall',fn) for s in SEEDS])
                    for k,fn in metrics.items() if k in ('eff','net','survival','meals')}
        d=effects[c]; x=absolute[c]
        checks[c]=dict(**{'beats_'+b:d[b]['margin_eff']['lo']>0 for b in CONTROLS},
                       retention=retention[c]['lo']>0,
                       survival=x['survival']['mean']>=.95 and d['native']['survival']['lo']>-.05,
                       contact=d['native']['contact']['hi']<5, net=x['net']['lo']>0)
    return dict(stage=220,records=len(rows),horizon=HORIZON,geometry=g,means=means,effects=effects,
      retention=retention,absolute=absolute,gates=dict(grid=True,conservation=True,
      schedule=schedule,geometry=shape and len(set(g.values()))==3,**checks),
      compute=dict(seconds=elapsed,python=platform.python_version(),libc=platform.libc_ver(),
      platform=platform.platform(),decisions=sum(r['decisions'] for r in rows)),
      wasted_exploration_measured=False,promotion=False)
def test():
    s=260900
    y={e:trial(s,e,'flicker','native',32) for e in ENVS}
    assert len({geometry(x) for x in y.values()})==3
    for e in ENVS:
        p=y[e]['pulses']
        for c in CONDS:
            for a in ARMS:
                x=trial(s,e,c,a,32)
                assert p==x['pulses'] and 0<=x['peer_onsets']<=x['contacts']
                if a in ('native','short','recall'):
                    old=rl_trial(s,e,c,a,32)
                    assert x=={k:v for k,v in old.items() if k not in ('assignments','updates')}
    q=[dict(y[e],seed=seed,env=e,condition=c,arm=a)
       for seed in SEEDS for e in ENVS for c in CONDS for a in ARMS]
    z=summarize(q,0.)
    assert z['records']==480 and z['gates']['geometry'] and z['gates']['schedule']
    assert not any(z['gates'][c]['beats_'+b] for b in CONTROLS for c in CONDS)
    print('Four fixed/matched policy contracts, distinct geometry, and strict holdout reducer passed.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life220-output');a=p.parse_args()
    if a.mode=='test':test()
    else:
        start=time.perf_counter();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        rows=[trial(s,e,c,b) for s in SEEDS for e in ENVS for c in CONDS for b in ARMS]
        for name,obj in [('world-ledgers.json',rows),('summary.json',summarize(rows,time.perf_counter()-start))]:
            (out/name).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
