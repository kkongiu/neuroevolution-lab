"""R26C: isolate visually gated forward throttle caps."""
import argparse,gzip,json,math,random
from pathlib import Path
from types import MethodType
from neuroevolution import flyloop_r24b as g
from neuroevolution import flyloop_r1 as r1, flyloop_r18a as r, flyloop_r19d as d, flyloop_r20b as b, flyloop_r12 as r12

SEEDS=tuple(range(35100,35112))+tuple(range(41100,41112))
ANGLES=(0,45,-45,90,-90,135,-135,180)
DISTANCES=(.8,1.5,3.)
FOOD_RADIUS=.25
SPEEDS=(0.,.6)
CUES=('soft','additive','size','turn','both','constant')
DT=r12.MICRO_DT
HORIZON=150

def bearing(w,source):
    q=w.body
    return r.wrap(math.atan2(source[1]-q.y,source[0]-q.x)-q.heading)

def retina(w,eye,source,radius=FOOD_RADIUS):
    """Fraction of each sector occupied by a circular silhouette, not range."""
    if not w.food:return (0.,)*eye.sectors
    q=w.body
    dx,dy=source[0]-q.x,source[1]-q.y
    length=math.hypot(dx,dy)
    if length<=radius:return (1.,)*eye.sectors
    center=r.wrap(math.atan2(dy,dx)-q.heading)
    half=math.asin(radius/length)
    values=[]
    for axis in eye.centers:
        lo,hi=axis-eye.width/2,axis+eye.width/2
        overlap=sum(max(0.,min(hi,center+shift+half)-max(lo,center+shift-half))
                    for shift in (-2*math.pi,0.,2*math.pi))
        values.append(min(1.,overlap/eye.width))
    return tuple(values)

from neuroevolution import flyloop_r26b as previous

def fuse(odor,vision,mode):
    return previous.fuse(odor,vision,'soft' if mode=='soft' else 'additive')

def throttle_cap(vision,steer,mode):
    width=sum(vision)
    if width<=1e-9 or mode in ('soft','additive'):return 1.
    size=max(.35,1./(1.+1.5*width))
    turn=1.-.65*abs(steer)
    return {'size':size,'turn':turn,'both':min(size,turn),'constant':.60}[mode]

def motor(base,prox,odor,vision,wo,eye,mode):
    cmd,cue,alpha=previous.motor(base,prox,odor,vision,wo,eye,'soft' if mode=='soft' else 'additive')
    cap=throttle_cap(vision,cmd[1],mode)
    return (min(cmd[0],cap),cmd[1]),cue,alpha,cmd[0],cap

def episode(seed,angle,initial_distance,speed,cue_mode,horizon=HORIZON):
    w=r.WindowWorld(45100,0,'free')
    q=w.body;q.x=q.y=11.;q.heading=0.;q.speed=speed;q.turn=0.;q.energy=50.
    w.visited={(11,11)}
    source=(11+initial_distance*math.cos(math.radians(angle)),11+initial_distance*math.sin(math.radians(angle)))
    w.initial_food=(source,);w.food=[source]
    w.micro_integrate=MethodType(g.ground_integrate,w)
    eye=r.CompoundEye();brain=r1.Circuit(seed,'recurrent')
    trace=[];distance=rotation=reverse=0.;last_sign=flips=misses=0
    steer_correct=[];steer_opposed=[];visual_seen=0;first_steering=None
    alignment=0. if abs(angle)<=20 else None
    near=None;inside=False;meal=None;min_dist=initial_distance;cost=gain=0.;contacts=0
    first_speed=[];first_throttle=[];first_turn=[];first_closing=[]
    initial_cue=None;near_speeds=[];near_closing=[];near_commands=[]
    visual_weights=[];transitions=0;last_mode=None;visible_steps=0
    for t in range(horizon):
        if not w.food or q.energy<=0 or q.integrity<=0:break
        prox,_=eye.observe(w,masked=True)
        _,odor=b.odor(w,eye,False)
        _,wo=b.weights('adaptive',1-q.energy/100.,.5)
        vision=retina(w,eye,source)
        fused,alpha=fuse(odor,vision,cue_mode)
        cue=tuple(wo*x for x in fused)
        mode=None if alpha is None else alpha>=.5
        if last_mode is not None and mode is not None:transitions+=int(mode!=last_mode)
        last_mode=mode
        if initial_cue is None:
            initial_cue=dict(peak=max(cue),bearing=sum(v*a for v,a in zip(cue,eye.centers))/sum(cue) if sum(cue)>0 else None)
        obs=w.perceive()
        base,_,_=brain.forward((obs[0],*eye.pooled(prox),*obs[4:]))
        cmd,cue,alpha,raw_throttle,cap=motor(base,prox,odor,vision,wo,eye,cue_mode)
        if first_steering is None:first_steering=cmd[1]
        if sum(vision)>1e-9:
            visual_seen+=1
            err0=bearing(w,source)
            if abs(err0)>math.radians(5):
                steer_correct.append(cmd[1]*err0>0.)
                steer_opposed.append(cmd[1]*err0<0.)
        for _ in range(r12.SUBSTEPS):
            if not w.food or q.energy<=0 or q.integrity<=0:break
            x,y,h=q.x,q.y,q.heading;old_dist=math.dist((x,y),source)
            st=w.micro_integrate(cmd)
            tick=len(trace)+1;time=tick*DT
            if alpha is not None:visual_weights.append(alpha)
            visible_steps+=int(sum(vision)>1e-9)
            dist=math.dist((q.x,q.y),source);err=bearing(w,source)
            moved=math.dist((x,y),(q.x,q.y));distance+=moved
            rotation+=abs(r.wrap(q.heading-h))
            signed=((q.x-x)*math.cos(q.heading)+(q.y-y)*math.sin(q.heading))/DT
            closing=(old_dist-dist)/DT
            reverse+=DT if signed<-.02 else 0.
            sign=1 if q.turn>.1 else -1 if q.turn<-.1 else 0
            if sign:
                flips+=int(last_sign!=0 and sign!=last_sign);last_sign=sign
            if alignment is None and abs(err)<=math.radians(20):alignment=time
            if dist<=1.:
                if near is None:near=time
                inside=True
            elif inside:
                misses+=1;inside=False
            min_dist=min(min_dist,dist)
            cost+=st['metabolic_cost'];gain+=st['food_gain'];contacts+=st['collision']
            if st['consumed'] is not None:meal=time
            if old_dist<=1.:
                near_speeds.append(abs(signed));near_closing.append(closing);near_commands.append(cmd[0])
            if tick<=4:
                first_speed.append(max(0.,signed));first_throttle.append(cmd[0])
                first_turn.append(abs(q.turn));first_closing.append(closing)
            trace.append(dict(tick=tick,position=(q.x,q.y),heading=q.heading,
                speed=q.speed,signed=signed,turn=q.turn,bearing=err,distance=dist,
                closing=closing,command=cmd,raw_throttle=raw_throttle,throttle_cap=cap,retinal_width=sum(vision),cue=cue,vision=vision,odor=odor,visual_weight=alpha,energy=q.energy,collision=st['collision']))
    assert abs(50-cost+gain-q.energy)<1e-7
    assert (meal is not None)==(not w.food)
    mean=lambda xs:sum(xs)/len(xs) if xs else None
    return dict(seed=seed,angle=angle,initial_distance=initial_distance,speed=speed,cue=cue_mode,
        source=source,start=(11.,11.,0.),initial_cue=initial_cue,steps=len(trace),
        meal=meal,alignment=alignment,near=near,misses=misses,min_dist=min_dist,
        distance=distance,rotation=rotation,reverse_seconds=reverse,flips=flips,contacts=contacts,
        first_speed=mean(first_speed),first_throttle=mean(first_throttle),first_turn=mean(first_turn),
        first_closing=mean(first_closing),first_window_complete=len(first_speed)==4,near_speed=mean(near_speeds),near_closing=mean(near_closing),near_throttle=mean(near_commands),near_steps=len(near_speeds),start_inside=initial_distance<=1.,visual_weight=mean(visual_weights),visual_transitions=transitions if cue_mode in ('hard','soft') else None,visible_fraction=visible_steps/len(trace),restricted_meal_time=meal if meal is not None else horizon*r1.DT,steer_correct=mean(steer_correct),steer_opposed=mean(steer_opposed),steer_samples=len(steer_correct),first_steering=first_steering,visual_seen=visual_seen,trace=trace)

def shard(seed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    with (out/f'{seed}.jsonl.gz').open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as z:
            for angle in ANGLES:
                for initial_distance in DISTANCES:
                    for speed in SPEEDS:
                        for c in CUES:
                            ep=episode(seed,angle,initial_distance,speed,c)
                            z.write((json.dumps(ep,sort_keys=True,separators=(',',':'))+'\n').encode())
                            rows.append({k:v for k,v in ep.items() if k!='trace'})
    (out/f'{seed}-summary.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':')))

def mean(xs):
    xs=list(xs)
    return sum(xs)/len(xs) if xs else None

def aggregate(rows):
    return dict(n=len(rows),meal=mean(x['meal'] is not None for x in rows),
        meal_time=mean(x['meal'] for x in rows if x['meal'] is not None),
        aligned_2s=mean(x['alignment'] is not None and x['alignment']<=2 for x in rows),
        near=mean(x['near'] is not None for x in rows),
        near_miss=mean(x['misses']>0 for x in rows),
        mean_misses=mean(x['misses'] for x in rows),
        min_distance=mean(x['min_dist'] for x in rows),
        first_speed=mean(x['first_speed'] for x in rows),
        first_throttle=mean(x['first_throttle'] for x in rows),
        first_turn=mean(x['first_turn'] for x in rows),
        first_closing=mean(x['first_closing'] for x in rows),
        initial_peak=mean(x['initial_cue']['peak'] for x in rows),
        mean_distance=mean(x['distance'] for x in rows),
        mean_rotation=mean(x['rotation'] for x in rows),
        contacts=mean(x['contacts'] for x in rows),
        restricted_meal_time=mean(x['restricted_meal_time'] for x in rows),
        visual_weight=mean(x['visual_weight'] for x in rows if x['visual_weight'] is not None),
        visual_transitions=mean(x['visual_transitions'] for x in rows if x['visual_transitions'] is not None),
        visible_fraction=mean(x['visible_fraction'] for x in rows),
        near_speed=mean(x['near_speed'] for x in rows if x['near_speed'] is not None),
        near_closing=mean(x['near_closing'] for x in rows if x['near_closing'] is not None),
        near_throttle=mean(x['near_throttle'] for x in rows if x['near_throttle'] is not None),
        near_speed_n=sum(x['near_speed'] is not None for x in rows),
        steer_correct=mean(x['steer_correct'] for x in rows if x['steer_correct'] is not None),
        steer_opposed=mean(x['steer_opposed'] for x in rows if x['steer_opposed'] is not None),
        first_steering=mean(abs(x['first_steering']) for x in rows),
        reverse_fraction=sum(x['reverse_seconds'] for x in rows)/sum(x['steps']*DT for x in rows),
        flips_per_minute=60*sum(x['flips'] for x in rows)/sum(x['steps']*DT for x in rows))

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}-summary.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        assert len(part)==288
        assert {(x['seed'],x['angle'],x['initial_distance'],x['speed'],x['cue']) for x in part}=={(seed,a,d,s,c) for a in ANGLES for d in DISTANCES for s in SPEEDS for c in CUES}
        rows.extend(part)
    assert all(x['first_window_complete'] for x in rows)
    summary={};detail={};contrasts={}
    for cohort,seeds in (('all',SEEDS),('old',SEEDS[:12]),('new',SEEDS[12:])):
        summary[cohort]={};detail[cohort]={};contrasts[cohort]={}
        for dist in DISTANCES:
            summary[cohort][str(dist)]={};detail[cohort][str(dist)]={};contrasts[cohort][str(dist)]={}
            for c in CUES:
                scope=[x for x in rows if x['seed'] in seeds and x['initial_distance']==dist and x['cue']==c]
                summary[cohort][str(dist)][c]=aggregate(scope)
                detail[cohort][str(dist)][c]={str(s):{str(a):aggregate([x for x in scope if x['speed']==s and x['angle']==a]) for a in ANGLES} for s in SPEEDS}
            for arm in ('size','turn','both','constant'):
                differences={}
                for reference in ('additive','soft'):
                    for metric in ('meal','misses','restricted_meal_time'):
                        ds=[]
                        for seed in seeds:
                            subset=[x for x in rows if x['seed']==seed and x['initial_distance']==dist]
                            def score(x):
                                return float(x['meal'] is not None) if metric=='meal' else float(x['misses']>0) if metric=='misses' else x[metric]
                            ds.append(mean(score(x) for x in subset if x['cue']==arm)-mean(score(x) for x in subset if x['cue']==reference))
                        rng=random.Random(2602)
                        boot=sorted(mean(rng.choices(ds,k=len(ds))) for _ in range(2000))
                        differences[reference+'_'+metric]=dict(delta=mean(ds),interval=[boot[50],boot[1949]])
                contrasts[cohort][str(dist)][arm]=differences
    lateral={str(dist):{c:aggregate([x for x in rows if x['initial_distance']==dist and abs(x['angle']) in (90,135) and x['cue']==c]) for c in CUES} for dist in DISTANCES}
    return dict(summary=summary,detail=detail,contrasts=contrasts,lateral=lateral,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out');p.add_argument('--combine');a=p.parse_args()
    if a.combine:print(json.dumps(combine(a.combine),indent=2))
    else:
        assert a.seed in SEEDS
        shard(a.seed,a.out)
