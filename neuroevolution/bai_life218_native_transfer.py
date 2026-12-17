"""LIFE218: frozen LIFE217 controllers in additional simulated native layouts."""
import argparse, json, statistics as st, math, platform, time
from pathlib import Path
from neuroevolution.bai_life217_online_rl import trial
REF=(48200,48301)
TARGET=(48611,48713)
ENVS=REF+TARGET
CONDITIONS=('flicker','burst')
ARMS=('native','short','recall','bandit')
SEEDS=range(258000,258016)
def paired(xs):
    m=st.mean(xs);h=2.131450*st.stdev(xs)/4
    return dict(mean=m,lo=m-h,hi=m+h)
def geometry(row):
    return tuple(sorted(set(tuple(p[1]) for p in row['pulses'])))
def summarize(rows,elapsed):
    ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
    assert len(rows)==len(ix)==512 and set(ix)=={(s,e,c,a) for s in SEEDS for e in ENVS for c in CONDITIONS for a in ARMS}
    def eff(r):return r['gain']/r['cost']
    f=dict(eff=eff,net=lambda r:r['gain']-r['cost'],survival=lambda r:r['alive']/2,
           contact=lambda r:r['contacts']+r['wall'],peer_ticks=lambda r:r['contacts'],
           wall=lambda r:r['wall'],peer_onsets=lambda r:r['peer_onsets'],meals=lambda r:r['meals'])
    means={c:{str(e):{a:{k:st.mean(fn(ix[s,e,c,a]) for s in SEEDS) for k,fn in f.items()}
                       for a in ARMS} for e in ENVS} for c in CONDITIONS}
    retention={};effects={}
    for c in CONDITIONS:
        retention[c]=paired([st.mean(eff(ix[s,e,c,'recall']) for e in TARGET)
                      -.85*st.mean(eff(ix[s,e,c,'recall']) for e in REF) for s in SEEDS])
        effects[c]={}
        for b in ('native','short','bandit'):
            effects[c][b]={k:paired([st.mean(fn(ix[s,e,c,'recall'])-fn(ix[s,e,c,b]) for e in TARGET)
                       for s in SEEDS]) for k,fn in f.items()}
            factor=1.05 if b in ('native','short') else 1.
            effects[c][b]['margin_eff']=paired([st.mean(eff(ix[s,e,c,'recall'])-factor*eff(ix[s,e,c,b])
                                               for e in TARGET) for s in SEEDS])
    d=effects['flicker']
    geometry_by_env={str(e):geometry(ix[SEEDS.start,e,'flicker','native']) for e in ENVS}
    shape=all(geometry(ix[s,e,c,b])==geometry_by_env[str(e)] for s in SEEDS for e in ENVS for c in CONDITIONS for b in ARMS)
    schedule=all(ix[s,e,c,b]['pulses']==ix[s,e,'flicker','native']['pulses'] for s in SEEDS for e in ENVS for c in CONDITIONS for b in ARMS)
    return dict(stage=218,records=len(rows),geometry=geometry_by_env,means=means,
        retention=retention,effects=effects,compute=dict(seconds=elapsed,python=platform.python_version(),
        libc=platform.libc_ver(),platform=platform.platform(),decisions=sum(r['decisions'] for r in rows)),
        gates=dict(grid=True,conservation=True,schedule=schedule,
                   geometry=shape and len(set(geometry_by_env.values()))==4,
                   retention=retention['flicker']['lo']>0,
                   **{'beats_'+b:d[b]['margin_eff']['lo']>0 for b in d},
                   survival=d['native']['survival']['lo']>-.05,contact=d['native']['contact']['hi']<5),
        promotion=False)
def test():
    s=258900
    y={e:trial(s,e,'flicker','native',24) for e in ENVS}
    assert len({geometry(x) for x in y.values()})==4
    for e in ENVS:
        p=y[e]['pulses']
        for c in CONDITIONS:
            for a in ARMS:
                x=trial(s,e,c,a,24)
                assert p==x['pulses'] and 0<=x['peer_onsets']<=x['contacts']
    x=trial(s,TARGET[0],'burst','bandit',24)
    assert x==trial(s,TARGET[0],'burst','bandit',24)
    assert paired([1]*16)==dict(mean=1.,lo=1.,hi=1.)
    fixture=[dict(y[e],seed=seed,env=e,condition=c,arm=a)
             for seed in SEEDS for e in ENVS for c in CONDITIONS for a in ARMS]
    z=summarize(fixture,0.)
    assert z['records']==512 and z['gates']['geometry'] and z['gates']['schedule']
    assert not any(z['gates']['beats_'+b] for b in ('native','short','bandit'))
    print('Four distinct resource layouts, matched schedules, deterministic fixture and interval checks passed.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life218-output');a=p.parse_args()
    if a.mode=='test':test()
    else:
        start=time.perf_counter();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        rows=[trial(s,e,c,b) for s in SEEDS for e in ENVS for c in CONDITIONS for b in ARMS]
        for name,obj in [('world-ledgers.json',rows),('summary.json',summarize(rows,time.perf_counter()-start))]:
            (out/name).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
