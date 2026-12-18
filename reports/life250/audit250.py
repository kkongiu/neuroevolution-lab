import collections,itertools,json,math,statistics as st,sys
from pathlib import Path
src=Path(sys.argv[1]);W,S=[json.loads((src/(n+'.json')).read_text()) for n in ('worlds','summary')]
seen=set();effects=collections.defaultdict(list);active=collections.defaultdict(set);ticks=collections.Counter();offered=0;ledger=[]
for r in W:
    a=r['intact'];w=a['world'];k=tuple(w[i] for i in ('seed','world','dose','arm'));assert k not in seen;seen.add(k)
    t=a['time'];offered+=t is not None
    for name,x in r.items():
        z=x['world'];assert x['time']==t and all(z[i]==w[i] for i in ('seed','world','dose','arm','founders','pulses'))
        assert all(abs(90+f['gain']-f['cost']-f['energy'])<1e-6 for f in z['records'])
        if t is None:assert x==a
        else:assert [s for s in x['snap'] if s['t']<=t]==[s for s in a['snap'] if s['t']<=t]
        c=x['counts'];assert c.get('seen',0)==c.get('applied',0)+c.get('blocked',0)<=80
        if name!='intact':
            n=c.get('applied',0);ticks[name]+=n
            if n:active[name].add(k)
    b=r['memory'];y=b['world']
    for name in ('intact','sham'):
        c=r[name];z=c['world']
        v=((y['gain']-y['cost'])-(z['gain']-z['cost']),y['meals']-z['meals'],
           int(y['alive']==2)-int(z['alive']==2),b['contact_rate']-c['contact_rate'],
           b['counts'].get('focal_meals8',0)-c['counts'].get('focal_meals8',0))
        for f,d in zip(('pair_net','meals','both','contact_rate','focal_meals8'),v,strict=True):effects[name,f,k[0]].append(d)
    ledger.append([k,t,[[v['world'][f] for f in ('gain','cost','meals','alive')]+[v['contact_rate'],v['counts']] for v in (r['intact'],r['memory'],r['sham'])]])
assert seen==set(itertools.product(range(290100,290112),(54601,54617,54629),(3,9),('native','local')))
assert offered==S['offered'] and len(W)==S['groups']==144 and S['episodes']==432 and ticks==S['applied_ticks']
for n in ('memory','sham'):
    assert S['active'][n]==len(active[n]) and S['active_seeds'][n]==len({k[0] for k in active[n]})
for n in ('intact','sham'):
    for f in ('pair_net','meals','both','contact_rate','focal_meals8'):
        d=[st.mean(effects[n,f,s]) for s in range(290100,290112)]
        m=st.mean(d);h=2.200985*st.stdev(d)/math.sqrt(len(d))
        assert S['effects'][n][f]==dict(mean=m,low=m-h,high=m+h,by_seed=d)
assert S['gate']==(min(S['active'].values())>=24 and min(S['active_seeds'].values())>=10 and all(v['pair_net']['mean']>=1 and v['pair_net']['low']>0 and v['meals']['low']>=-.25 and v['both']['low']>=-.05 and v['contact_rate']['high']<=.015 for v in S['effects'].values()))
assert not S['promotion']
(src/'ledger.json').write_text(json.dumps({'key':['seed','world','dose','arm'],'variant_order':['intact','memory','sham'],'fields':['gain','cost','meals','alive','contact_rate','counts'],'rows':ledger},separators=(',',':'))+'\n')
print(f'Verified {len(seen)} matched sets / {3*len(seen)} episodes; gate={S["gate"]}')
