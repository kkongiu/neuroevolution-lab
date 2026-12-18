import itertools,json,statistics,math
rows=json.load(open('worlds.json'));s=json.load(open('summary.json'))
ix={(r['seed'],r['world'],r['dose'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==144 and set(ix)==set(itertools.product(range(296100,296112),(55201,55217,55243),(3,9),('native','local')))
for (i,w,d,a),r in ix.items():
 other=ix[i,w,d,'local' if a=='native' else 'native']
 assert all(r[k]==other[k] for k in ('founders','pulses','scheduled_food_units'))
 assert r['scheduled_food_units']==d*len(r['pulses'])
 assert sum(x['meals'] for x in r['records'])==r['meals']<=r['supplied']<=r['scheduled_food_units']
 assert sum(x['alive'] for x in r['records'])==r['alive']
 for x in r['records']:assert math.isclose(90+x['gain']-x['cost'],x['energy'],abs_tol=1e-6)
 assert math.isclose(sum(x['energy'] for x in r['records']),r['energy'],abs_tol=1e-6)
 assert math.isclose(r['energy']-180,r['pair_net'],abs_tol=1e-9)
 assert r['impossible_bound']==(12*r['scheduled_food_units']<r['cost_floor']-1e-6)
 assert r['neutral_pair']==(r['reason']=='horizon' and abs(r['seconds']-720)<1e-6 and r['alive']==2 and min(x['energy'] for x in r['records'])>=90-1e-6)
 if r['neutral_tail']:
  tail=[x for x in r['minute_checks'] if x['time']>=540]; assert r['neutral_pair'] and len(tail)>=3
  assert all(len(x['energy'])==2 and min(x['energy'].values())>=90-1e-6 for x in tail)
for d,a in itertools.product((3,9),('native','local')):
 g=[r for r in rows if (r['dose'],r['arm'])==(d,a)]; n=len(g)
 l=sum(r['alive']==2 and abs(r['seconds']-720)<=1e-6 for r in g)
 q=sum(r['neutral_pair'] for r in g); t=sum(r['neutral_tail'] for r in g); m=statistics.mean(r['pair_net'] for r in g)
 calc=dict(episodes=n,both_live=l,both_neutral=q,neutral_tail=t,pair_net_mean=m,impossible_intake_floor=sum(r['impossible_bound'] for r in g),diagnostic_ready=l/n>=.95 and q/n>=.85 and t/n>=.8 and m>=0)
 assert calc==s['cells'][f'{d}/{a}']
print('144 ledgers and four strata verified; tail flags checked against archived minute samples')
