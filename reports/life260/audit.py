import json,itertools,statistics as st,math
from collections import defaultdict
s=json.load(open('summary.json'));rs=json.load(open('worlds.json'));idx={(r['seed'],r['world']):r for r in rs}
assert len(rs)==len(idx)==24 and set(idx)==set(itertools.product(range(300100,300112),(55603,55639)))
a=defaultdict(list);out=[]
for k,r in idx.items():
 g=r['schedules'];assert set(g)=={'regular','uneven'}
 ref=g['regular']['local']; scheduled=ref['pulses']
 assert all(q[0]==200*i for i,q in enumerate(scheduled)) and len(scheduled)*3==ref['scheduled_food_units']==108
 for b in g:
  assert set(g[b])=={'local','coarse'}
  for x in g[b].values():
   assert x['founders']==ref['founders'] and x['scheduled_food_units']==ref['scheduled_food_units']
   expected=[[t+(120 if b=='uneven' and i%2 else 0),p,q] for i,(t,p,q) in enumerate(scheduled)]
   assert x['pulses']==expected and all(0<=q[0]<7200 for q in expected)
   assert sum(row['meals'] for row in x['records'])==x['meals']<=x['supplied']<=x['scheduled_food_units']
   assert x['alive']==sum(row['alive'] for row in x['records'])
   assert math.isclose(x['energy'],sum(row['energy'] for row in x['records']),abs_tol=1e-6)
   for y in x['records']:assert math.isclose(y['energy'],90+y['gain']-y['cost'],abs_tol=1e-6)
   assert x['min_final']==min(row['energy'] if row['alive'] else 0 for row in x['records'])
   assert x['balanced']==(x['reason']=='horizon' and x['seconds']==720 and x['alive']==2 and x['min_final']>=90-1e-6)
   if x['tail_neutral']:
    assert x['balanced'] and len([m for m in x['minute_checks'] if m['time']>=540])>=3
    assert all(len(m['energy'])==2 and min(m['energy'].values())>=90-1e-6 for m in x['minute_checks'] if m['time']>=540)
  x,y=g[b]['coarse'],g[b]['local']
  for m,v in [('min_reserve',x['min_final']-y['min_final']),('meals',x['meals']-y['meals']),('net',x['energy']-y['energy']),('alive',int(x['alive']==2)-int(y['alive']==2))]:a[b,m,k[0]].append(v)
 out.append(dict(seed=k[0],world=k[1],schedules={b:{n:{h:x[h] for h in ('energy','records','meals','alive','seconds','balanced','tail_neutral','min_final','supplied','scheduled_food_units','offers')} for n,x in g[b].items()} for b in g}))
for b in ('regular','uneven'):
 e=s['effects'][b]
 for m in ('min_reserve','meals','net','alive'):
  v=[st.mean(a[b,m,k]) for k in range(300100,300112)]; mean=st.mean(v); h=2.200985*st.stdev(v)/math.sqrt(12)
  assert v==e[m]['by_seed'] and all(abs(e[m][k]-x)<1e-10 for k,x in [('mean',mean),('low',mean-h),('high',mean+h)])
 assert e['gate']==(e['min_reserve']['mean']>=10 and e['min_reserve']['low']>0 and e['meals']['low']>0 and e['net']['low']>=-2 and e['alive']['low']>=-.05)
 for arm in ('local','coarse'):
  g=[r['schedules'][b][arm] for r in rs];n=len(g)
  live=sum(x['alive']==2 for x in g);ne=sum(x['balanced'] for x in g);tail=sum(x['tail_neutral'] for x in g);net=st.mean(x['energy']-180 for x in g)
  c=dict(episodes=n,both_alive=live,both_neutral=ne,tail_neutral=tail,net_mean=net,
    offered_seeds=len({r['seed'] for r in rs if r['schedules'][b][arm]['offers']}),
    diagnostic_ready=live/n>=.95 and ne/n>=.85 and tail/n>=.80 and net>=0)
  assert c==s['cells'][f'{b}/{arm}']
assert s['transfer']==all(s['effects'][b]['gate'] and s['cells'][f'{b}/coarse']['offered_seeds']>=10 for b in ('regular','uneven')) and not s['promotion']
open('compact.json','w').write(json.dumps(out,separators=(',',':'))+'\n')
print('24 blocks, 96 ledgers, all planned pulses and four strata verified')
