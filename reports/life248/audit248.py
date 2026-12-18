import itertools,json,math,statistics as st,sys
from collections import Counter,defaultdict
from pathlib import Path
src=Path(sys.argv[1]);W,S=[json.loads((src/(n+'.json')).read_text()) for n in ('worlds','summary')]
seen={};cov=Counter();arms=Counter();groups=defaultdict(list);ledger=[]
for r in W:
    key=tuple(r[k] for k in ('seed','world','dose','arm'));assert key not in seen;seen[key]=r
    assert {(p['id'],t) for p in r['records'] for t in (20,40,60,80,100)}=={(u['id'],u['t']) for u in r['windows']} and len(r['windows'])==10
    assert all(abs(90+p['gain']-p['cost']-p['energy'])<1e-6 for p in r['records'])
    for u in r['windows']:
        cov[u['status']]+=1
        if u['status']!='supported':continue
        arms[r['arm']]+=1; rates=u['rates']; tr=complex(*u['truth'])
        assert 20<=len(rates)<=60 and u['anchor_tick']==u['t']*5-len(rates)
        steps=[(round(v/.02)*.004,round(w/.15)*.03) for v,w in rates]
        heading=path=0
        for dl,da in steps:
            path+=dl*complex(math.cos(heading+da/2),math.sin(heading+da/2));heading+=da
        q=-path*complex(math.cos(heading),-math.sin(heading))
        err={'zero':abs(tr),'speed_only':abs(tr+sum(dl for dl,_ in steps)),'quantized':abs(tr-q)}
        assert all(abs(err[k]-u['error'][k])<1e-12 for k in err)
        groups[r['seed']].append(err)
    ledger.append([key,r['meals'],r['alive'],r['contacts'],[[u['id'],u['t'],u['status'],u.get('anchor_tick'),u.get('error')] for u in r['windows']]])
assert set(seen)==set(itertools.product(range(288100,288112),(54409,54421,54437),(3,9),('native','local')))
for (s,w,d,a),r in seen.items():
    c=seen[s,w,d,'local' if a=='native' else 'native']
    assert all(r[k]==c[k] for k in ('pulses','founders'))
y=sorted(e['quantized'] for g in groups.values() for e in g);q=y[math.ceil(.9*len(y))-1]
assert abs(q-S['p90'])<1e-12 and cov==S['coverage'] and arms==S['by_arm']
for n in ('zero','speed_only'):
    vals={str(s):st.mean(e[n]-e['quantized'] for e in g) for s,g in groups.items()}
    for k,v in vals.items():assert abs(v-S['effects'][n]['by_seed'][k])<1e-12
    m=st.mean(vals.values());h=2.262*st.stdev(vals.values())/math.sqrt(len(vals))
    assert all(abs(v-S['effects'][n][k])<1e-12 for k,v in zip(('mean','low','high'),(m,m-h,m+h)))
assert S['gate']==(len(y)>=120 and sum(len(g)>=4 for g in groups.values())>=10 and min(arms.values())>=20 and q<=.30 and all(e['mean']>=.03 and e['low']>0 for e in S['effects'].values()))
assert not S['promotion']
(src/'ledger.json').write_text(json.dumps({'fields':['key','meals','alive','contacts','windows'],'window_fields':['id','seconds','status','anchor_tick','error'],'rows':ledger},separators=(',',':'))+'\n')
print(f'Independent audit: {len(W)} worlds, {sum(cov.values())} windows, {len(y)} validated vectors.')
