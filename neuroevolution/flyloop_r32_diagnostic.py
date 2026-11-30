import json, collections
from pathlib import Path
from neuroevolution import flyloop_r31a as ledger
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r31b as replay

def run():
    print(json.dumps(dict(dt=life.DT,ticks_per_legacy_unit=4,legacy_seconds=4*life.DT,
        requested_86400_actual=86400*4*life.DT,food_pulse_seconds=40*life.DT)),flush=True)
    rows=[]
    for seed,env in [(35100,48200),(42101,48301)]:
        for arm in ('off','rare'):
            r,l=ledger.episode(seed,env,2,arm,1,2400,live_limit=48)
            replay.replay(json.loads(json.dumps(l)))
            assert r['reason']!='horizon' or abs(r['seconds']-2400*4*life.DT)<1e-8
            deaths=collections.Counter(d['cause'] for d in r['deaths'])
            juvenile=sum(o['death'] is not None and o['age']<life.m.MATURITY for o in r['records'])
            last_birth=max((b['time'] for b in r['births']),default=None)
            row=dict(seed=seed,env=env,arm=arm,seconds=r['seconds'],alive=r['alive'],
                births=len(r['births']),deaths=dict(deaths),juvenile_deaths=juvenile,
                last_birth=last_birth,peak=r['peak'],supplied=r['supplied'],meals=r['meals'],
                generation=r['max_generation'],survivors=[o for o in r['records'] if o['alive']],
                trace=r['trace'])
            rows.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='trace'}),flush=True)
    Path('diagnostic.json').write_text(json.dumps(rows,allow_nan=False))
if __name__=='__main__':run()
