import json, math, statistics as st, itertools
from pathlib import Path
src=Path(__file__).parent
read=lambda k:json.loads((src/(k+'.json')).read_text())
rows,pairs,summary=map(read,('worlds','paired','summary'))
f=lambda vals:math.fsum(vals)
near=lambda a,b:math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-11)
assert len(rows)==96 and len(pairs)==48 and summary['episodes']==96 and not summary['promotion']
keys=[(s,w,d) for s,w,d in itertools.product(range(276000,276012),(52709,52813),(5,12))]
ix={(r['seed'],r['world'],r['dose'],r['arm']):r for r in rows}
assert set(ix)=={(*k,a) for k in keys for a in ('native','local')}
support=[]
for r in rows:
    fs=[]
    rec={p['id']:p for p in r['records']}
    assert set(rec)=={'A-0','A-1'}
    assert sum(p['alive'] for p in rec.values())==r['alive']
    assert all(near(90+p['gain']-p['cost'],p['energy']) for p in rec.values())
    support.append([r['arm'],r['metrics']['repeat_no_meal']>0])
    for s in r['spatial']:
        p=s['path']; w=s['windows']
        assert p[0][0]==0 and p[0][1]==next(z[2:4] for z in r['founders'] if z[0]==s['id'])
        assert all(t==i for i,(t,_) in enumerate(p)) and p[-1][0]<=180
        assert all(isinstance(v,int) and v>=0 and int(k)%20==0 for k,v in w.items())
        assert sum(w.values())==rec[s['id']]['meals']
        for scale in (1.,.5):
            c=[tuple(math.floor(z/scale) for z in xy) for _,xy in p]
            e=[]
            for i in range(1,len(c)):
                k=str((i-1)//20*20)
                if k not in w:continue
                old=next((j for j in range(i-1,max(-1,i-21),-1) if c[j]==c[i]),None)
                e.append((math.dist(p[i][1],p[i-1][1]),old is not None and i-old>=2 and c[i-1]!=c[i],w[k]==0))
            got=dict(total=f(x for x,_,_ in e),repeat=f(x for x,b,_ in e if b),no_meal=f(x for x,_,m in e if m),repeat_no_meal=f(x for x,b,m in e if b and m),steps=len(e),reentries=sum(b for _,b,_ in e))
            assert all(near(v,s['metrics'][str(scale)][k]) for k,v in got.items())
        fs.append(s['metrics'])
    want={k:f(a['1.0'][k] for a in fs) for k in fs[0]['1.0']}
    want.update(fine_repeat=f(a['0.5']['repeat'] for a in fs),fine_no_meal_repeat=f(a['0.5']['repeat_no_meal'] for a in fs),
        net=f(p['gain']-p['cost'] for p in rec.values()),meals=sum(p['meals'] for p in rec.values()),both=int(r['alive']==2))
    assert all(near(v,r['metrics'][k]) for k,v in want.items())
for k,p in zip(keys,pairs,strict=True):
    assert [p[n] for n in ('seed','world','dose')]==list(k)
    a,b=(ix[(*k,s)] for s in ('native','local'))
    assert a['founders']==b['founders'] and a['pulses']==b['pulses']
    assert all(near(b['metrics'][m]-v,p[m]) for m,v in a['metrics'].items())
for a,tot in summary['arm_totals'].items():
    assert all(near(v,f(r['metrics'][k] for r in rows if r['arm']==a)) for k,v in tot.items())
for k,got in summary['paired_delta_mean_ci'].items():
    values=[st.mean(p[k] for p in pairs if p['seed']==s) for s in range(276000,276012)]
    m=st.mean(values); h=2.200985*st.stdev(values)/math.sqrt(12)
    assert all(near(a,b) for a,b in zip(got,(m,m-h,m+h),strict=True))
print('LIFE236 verified: 96 worlds, 192 paths, 384 grid reconstructions, 48 pairs, 8 intervals')
print({a:sum(k==a and v for k,v in support) for a in ('native','local')})
for r in rows:
    for s in r['spatial']:s.pop('path')
(src/'worlds-compact.json').write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n')
