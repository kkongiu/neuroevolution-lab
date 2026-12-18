from pathlib import Path
import collections,itertools,json,math,statistics as st,sys
p=Path(sys.argv[1]);W,S=[json.loads((p/(i+'.json')).read_text()) for i in ('worlds','summary')]
seen={};cov=collections.Counter();arms=collections.Counter();groups=collections.defaultdict(list);counts=collections.Counter();led=[]
for w in W:
    k=tuple(w[i] for i in ('seed','world','dose','arm'));assert k not in seen;seen[k]=w
    assert len(w['windows'])==10 and len({(u['id'],u['t']) for u in w['windows']})==10
    assert all(abs(90+r['gain']-r['cost']-r['energy'])<1e-6 for r in w['records'])
    for u in w['windows']:
        cov[u['status']]+=1
        if u['status']!='supported':continue
        assert 20<=u['t']*5-u['anchor_tick']<=60
        y={n:int(x is not None and x<=.55) for n,x in u['distances'].items()}
        assert y==u['hits'] and all((x is None)==(u['food_count']==0) for x in u['distances'].values())
        arms[w['arm']]+=1;groups[w['seed']].append(y);counts.update(y)
        counts.update(target_only=int(y['memory'] and not y['stay']),stay_only=int(y['stay'] and not y['memory']))
    led.append([k,w['meals'],w['alive'],w['contacts'],w['windows']])
assert set(seen)==set(itertools.product(range(289100,289112),(54503,54521,54557),(3,9),('native','local')))
for (s,w,d,a),r in seen.items():
    c=seen[s,w,d,'local' if a=='native' else 'native']
    assert all(r[k]==c[k] for k in ('pulses','founders'))
assert cov==S['coverage'] and arms==S['by_arm'] and counts==S['counts']
for n in ('stay','rotated'):
    z={str(s):st.mean(y['memory']-(y[n] if n=='stay' else sum(y[i] for i in ('left','right','opposite'))/3) for y in g) for s,g in groups.items()}
    m=st.mean(z.values());h=2.262*st.stdev(z.values())/math.sqrt(len(z))
    assert S['effects'][n]==dict(mean=m,low=m-h,high=m+h,by_seed=z)
assert S['gate']==(cov['supported']>=120 and sum(len(g)>=4 for g in groups.values())>=10 and min(arms.values())>=20 and all(e['mean']>=.05 and e['low']>0 for e in S['effects'].values()))
assert not S['promotion']
(p/'ledger.json').write_text(json.dumps({'fields':['key','meals','alive','contacts','windows'],'rows':led},separators=(',',':'))+'\n')
print(f'Verified {len(seen)} worlds, {sum(cov.values())} windows; {counts}')
