"""Passive physiological audit of frozen native ecology; no policy changes."""
import argparse, hashlib, json, math, platform, statistics as st, time
from pathlib import Path
from unittest.mock import patch
from neuroevolution.bai_life219_direction_ablation import trial as frozen
from neuroevolution import flyloop_r33b as sim
from neuroevolution import flyloop_motor_cost as costs
src=Path(__file__).with_name('bai_life219_direction_ablation.py').read_bytes()
assert hashlib.sha1(b'blob '+str(len(src)).encode()+b'\0'+src).hexdigest()=='c2a4072ca27f4f8009f4c485ae7d600e2a5793ae'
SEEDS=range(261000,261016)
ENVS=(49157,49271)
CONDS=('steady','flicker','burst')
ARMS=('native','recall')
HORIZONS=(120,360)
ground=sim.aq.ground_model
BASE=ground.r1.ENERGY_PER_TICK/ground.r12.SUBSTEPS
REST=costs.REST_COST
DT=sim.DT
def close(a,b,tol=1e-7):return math.isclose(a,b,abs_tol=tol,rel_tol=0.)
def components(cmd,lw,yw):
    return REST,.20*DT*cmd[0]**2+.20*lw/(1.8*1.2),.05*DT*cmd[1]**2+.05*yw/(.30*2.)
def audit(seed,env,condition,arm,horizon):
    data={k:0. for k in ('basal','rest','linear','yaw','clipped','debit','wall_cost','previous_contact_cost','peer_cost','path_before_peer_rollback')}
    count=0; last={}
    real_integrate=ground.ground_integrate
    real_separate=sim.separate
    def integrate(w,cmd,cost_policy=None,**kwargs):
        nonlocal count
        assert cost_policy is sim.enc.COST
        assert kwargs.get('basal_scale',1.)==1.
        energy=w.body.energy
        prior=bool(w.body.prev_collision)
        observed=[]
        def measure(command,speed,linear_work,yaw_work):
            ans=cost_policy(command,speed,linear_work,yaw_work)
            part=components(command,linear_work,yaw_work)
            assert all(math.isfinite(x) and x>=0 for x in part)
            assert close(ans,sum(part),1e-10)
            observed.append(part)
            return ans
        result=real_integrate(w,cmd,measure,**kwargs)
        assert len(observed)==1
        rest,linear,yaw=observed[0]
        requested=BASE+rest+linear+yaw
        actual=result['metabolic_cost']
        expected=min(energy,requested)
        assert close(actual,expected,1e-9)
        assert close(result['food_gain'],0.)
        for k,v in zip(('basal','rest','linear','yaw','clipped','debit'),(BASE,rest,linear,yaw,max(0.,requested-energy),actual)):
            data[k]+=v
        data['wall_cost']+=actual*bool(result['collision'])
        data['previous_contact_cost']+=actual*prior
        data['path_before_peer_rollback']+=result['moved']
        last[id(w)]=actual
        count+=1
        return result
    def separate(agents,old,collision_pairs=None):
        hit=real_separate(agents,old,collision_pairs)
        for a in agents:
            if a.individual.individual_id in hit:
                data['peer_cost']+=last[id(a.w)]
        return hit
    with patch.object(ground,'ground_integrate',integrate),patch.object(sim,'separate',separate):
        result=frozen(seed,env,condition,arm,horizon)
    requested=sum(data[k] for k in ('basal','rest','linear','yaw'))
    assert close(requested-data['clipped'],data['debit'],1e-6)
    assert close(data['debit'],result['cost'],1e-6)
    assert all(0<=data[k]<=data['debit']+1e-6 for k in ('wall_cost','previous_contact_cost','peer_cost'))
    return dict(result,horizon=horizon,audit=dict(data,steps=count,food_upper=12*result['scheduled_food_units'],
        scheduled_basal=2*round(horizon/DT)*(BASE+REST)))
def interval(xs):
    m=st.mean(xs);h=2.131450*st.stdev(xs)/4
    return dict(mean=m,lo=m-h,hi=m+h)
def physical(r):
    return {k:v for k,v in r.items() if k not in ('arm','recalls','audit')}
def metrics(r):
    a=r['audit'];h=r['horizon']
    return dict(net=r['gain']-r['cost'],net_per_scheduled_second=(r['gain']-r['cost'])/h,
        gain=r['gain'],cost=r['cost'],alive=r['alive']/2,seconds=r['seconds'],meals=r['meals'],
        stock_remaining=r['supplied']-r['meals'],captured_fraction=r['meals']/max(1,r['supplied']),
        peer_ticks=r['contacts'],peer_onsets=r['peer_onsets'],wall=r['wall'],**a)
def summarize(rows,elapsed):
    ix={(r['seed'],r['env'],r['condition'],r['arm'],r['horizon']):r for r in rows}
    expected={(s,e,c,a,h) for s in SEEDS for e in ENVS for c in CONDS for a in ARMS for h in HORIZONS}
    assert len(rows)==len(ix)==len(expected)==384 and set(ix)==expected
    means={};effects={}
    for h in HORIZONS:
        for c in CONDS:
            key=f'{h}/{c}'
            means[key]={a:{k:st.mean(metrics(ix[s,e,c,a,h])[k] for s in SEEDS for e in ENVS)
                for k in metrics(rows[0])} for a in ARMS}
            effects[key]={k:interval([st.mean(metrics(ix[s,e,c,'recall',h])[k]-metrics(ix[s,e,c,'native',h])[k]
                for e in ENVS) for s in SEEDS]) for k in metrics(rows[0])}
    gates=dict(grid=True,
        conservation=all(close(180-r['cost']+r['gain'],r['energy'],1e-6) and
            0<=r['meals']<=r['supplied']<=r['scheduled_food_units'] and
            all(close(90-p['cost']+p['gain'],p['energy'],1e-6) for p in r['records']) for r in rows),
        decomposition=all(close(sum(r['audit'][k] for k in ('basal','rest','linear','yaw'))-r['audit']['clipped'],r['cost'],1e-6) for r in rows),
        schedule=all(r['pulses']==ix[r['seed'],r['env'],'steady','native',r['horizon']]['pulses'] for r in rows),
        intact=all(physical(ix[s,e,'steady','native',h'])==physical(ix[s,e,'steady','recall',h]) for s in SEEDS for e in ENVS for h in HORIZONS),
        contact=all(0<=r['peer_onsets']<=r['contacts'] and all(0<=r['audit'][k]<=r['cost']+1e-6 for k in ('wall_cost','previous_contact_cost','peer_cost')) for r in rows))
    return dict(stage=221,records=len(rows),means=means,effects=effects,gates=gates,
        compute=dict(seconds=elapsed,python=platform.python_version(),libc=platform.libc_ver(),platform=platform.platform()),promotion=False)
def test():
    assert close(sum(components((0.,0.),0.,0.)),REST)
    for c in CONDS:
        for a in ARMS:
            r=audit(261900,ENVS[0],c,a,32)
            old=frozen(261900,ENVS[0],c,a,32)
            assert {k:v for k,v in r.items() if k not in ('audit','horizon')}==old
            assert r==audit(261900,ENVS[0],c,a,32)
    assert min(.001,BASE+REST)==.001
    print('LIFE221 passive instrumentation parity, cost formula and deterministic fixtures passed')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('test','run'));p.add_argument('out',nargs='?',default='life221-output');args=p.parse_args()
    if args.mode=='test':test()
    else:
        start=time.perf_counter();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
        rows=[audit(s,e,c,a,h) for s in SEEDS for e in ENVS for c in CONDS for a in ARMS for h in HORIZONS]
        summary=summarize(rows,time.perf_counter()-start)
        for name,obj in [('world-ledgers.json',rows),('summary.json',summary)]:
            (out/name).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
        print(json.dumps(dict(records=len(rows),gates=summary['gates'],means=summary['means']),allow_nan=False))
