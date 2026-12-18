import itertools,json,math,statistics as st,sys
from pathlib import Path
from collections import Counter,defaultdict
d=Path(sys.argv[1])
rows=json.loads((d/'worlds.json').read_text())
s=json.loads((d/'summary.json').read_text())
seeds=range(287100,287112)
variants=('native_control','alert','timing_sham')
seen=set(); counts=Counter(); active=defaultdict(set); offers=defaultdict(lambda:defaultdict(Counter)); effects=defaultdict(list)
for row in rows:
    a=row['native_control']; w=a['world']; seed=w['seed']
    k=tuple(w[n] for n in ('seed','world','dose','arm')); assert k not in seen; seen.add(k)
    for n in variants:
        b=row[n]; v=b['world']
        assert all(w[f]==v[f] for f in ('seed','world','dose','arm','founders','pulses'))
        assert all(abs(90+f['gain']-f['cost']-f['energy'])<1e-6 for f in v['records'])
        if n=='native_control': continue
        t=b['time'];offers[k[1:]][n][t]+=1
        if n=='alert':assert t==a['trigger']
        applied=b['counts'].get('applied',0);counts[n]+=applied
        if applied:active[n].add(k);assert t in (20,50,80)
        if t is None:assert a==b
        else:assert [x for x in b['snap'] if x['t']<=t]==[x for x in a['snap'] if x['t']<=t]
    b=row['alert'];v=b['world']
    for n in ('native_control','timing_sham'):
        c=row[n]; z=c['world']
        for field,val in dict(pair_net=(v['gain']-v['cost'])-(z['gain']-z['cost']), meals=v['meals']-z['meals'],
                both=int(v['alive']==2)-int(z['alive']==2), contact_rate=b['contact_rate']-c['contact_rate']).items():
            effects[n,field,seed].append(val)
assert seen==set(itertools.product(seeds,(54311,54331,54361),(3,9),('native','local')))
assert all(t['alert']==t['timing_sham'] for t in offers.values())
assert s['offered']==sum(r['alert']['time'] is not None for r in rows)==36
assert s['groups']==len(rows)==144 and s['episodes']==3*len(rows)
assert s['active']==len(active['alert'])==14 and s['sham_active']==len(active['timing_sham'])==25
assert counts==s['applied_ticks']
for n in ('native_control','timing_sham'):
    for f in ('pair_net','meals','both','contact_rate'):
        v=[st.mean(effects[n,f,i]) for i in seeds]; m=st.mean(v); h=2.200985*st.stdev(v)/math.sqrt(len(v))
        assert s['effects'][n][f]==dict(mean=m,low=m-h,high=m+h,by_seed=v)
assert not s['gate'] and not s['promotion']
print('432 outcomes checked; active seeds:', {k:len({x[0] for x in a}) for k,a in active.items()})
