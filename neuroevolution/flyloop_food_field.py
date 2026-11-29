"""Homogeneous food: equal calories, fixed sites, deterministic supply."""
import math,random
from neuroevolution import flyloop_r25b as visual, flyloop_r20b as olfactory

COUNTS=(1,2,4,8)
def plan(w,environment,index,horizon,count):
    if count not in COUNTS:raise ValueError(count)
    origin=w.initial_food[0]
    cx,cy=w.lamp
    angle=math.atan2(origin[1]-cy,origin[0]-cx)
    radius=math.dist(origin,w.lamp)
    sites=(origin,)+tuple((cx+radius*math.cos(angle+2*math.pi*i/count),
                           cy+radius*math.sin(angle+2*math.pi*i/count)) for i in range(1,count))
    assert len(set(sites))==count
    assert all(not w.blocked(*p) for p in sites)
    # Keep the first source, pulse times and total energy identical.
    # Shuffle each remaining round with independent environment-only RNG.
    rng=random.Random(environment*17311+index*7919+2901)
    order=list(range(count));schedule=[]
    for i,tick in enumerate(range(0,horizon*4,200)):
        if i and i%count==0:
            rng.shuffle(order)
        schedule.append((tick,sites[order[i%count]],12.))
    return tuple(schedule)

def odor(w,eye):
    sites=tuple(sorted(set(w.food)))
    if not sites:return (0.,)*eye.sectors,(0.,)*eye.sectors
    if len(sites)==1 and sites[0]==w.initial_food[0]:
        return olfactory.odor(w,eye,False)
    q=w.body
    samples=tuple(max(max(0.,1-math.dist(p,(q.x+.25*math.cos(q.heading+a),
                  q.y+.25*math.sin(q.heading+a)))/8.) for p in sites) for a in eye.centers)
    lo,hi=min(samples),max(samples)
    return samples,tuple((x-lo)*hi/(hi-lo) for x in samples) if hi-lo>1e-9 else (0.,)*eye.sectors

def retina(w,eye):
    sites=tuple(sorted(set(w.food)))
    if not sites:return (0.,)*eye.sectors
    if len(sites)==1:return visual.retina(w,eye,sites[0])
    q=w.body;intervals=[]
    for p in sites:
        dx,dy=p[0]-q.x,p[1]-q.y
        length=math.hypot(dx,dy)
        if length<=visual.FOOD_RADIUS:return (1.,)*eye.sectors
        center=visual.r.wrap(math.atan2(dy,dx)-q.heading)
        half=math.asin(visual.FOOD_RADIUS/length)
        intervals.extend((center+shift-half,center+shift+half) for shift in (-2*math.pi,0.,2*math.pi))
    result=[]
    for axis in eye.centers:
        lo,hi=axis-eye.width/2,axis+eye.width/2
        clipped=sorted((max(lo,a),min(hi,b)) for a,b in intervals if min(hi,b)>max(lo,a))
        end=lo;total=0.
        for a,b in clipped:
            if b>end:total+=b-max(a,end);end=b
        result.append(min(1.,max(0.,total/eye.width)))
    return tuple(result)
