"""R30A2: paired encounter diagnostic; stop at first birth, not population ecology."""
import argparse,json,math,random
from dataclasses import replace
from pathlib import Path
from neuroevolution import flyloop_r30a as mating, flyloop_integrated as integrated
from neuroevolution import flyloop_food_field as fields
from neuroevolution import flyloop_energy_curves as curves, flyloop_motor_cost as costs
from neuroevolution import flyloop_r28a as dna

aq=integrated.aq
DT=aq.DT
ANGLES=tuple(i*math.pi/4 for i in range(8))
SEEDS=(35100,35101,35102,35103,42100,42101,42102,42103)
CONTEXTS=(48100,48101,48102,48103)
DISTANCES=(2.,4.,7.)
ENERGIES=(60.,90.)
MODES=('off','pheromone')
HORIZON=300
COST=costs.policy('work')

def motivation(o,samples):
    if not mating.available(o) or max(samples)<=0.:return 0.,(0.,0.)
    x=sum(v*math.cos(a) for a,v in zip(ANGLES,samples))
    y=sum(v*math.sin(a) for a,v in zip(ANGLES,samples))
    if math.hypot(x,y)<1e-10:return 0.,(0.,0.)
    bearing=math.atan2(y,x)
    # Direction from chemical contrast alone. Slow while turning, rotate toward rear cues.
    drive=min(1.,max(0.,(o.energy-o.genes.threshold)/20.+.25))
    weight=drive*min(1.,2.*max(samples))
    return weight,(max(0.,math.cos(bearing)),math.tanh(3*bearing))

class Agent:
    def __init__(self,individual,env,index,position,heading,energy):
        self.individual=individual;self.genes=mating.ReproductiveGenes()
        self.w=aq.parent.world(env,index,energy,'adaptive_hot')
        b=self.w.body;b.x,b.y=position;b.heading=heading
        self.w.visited={(int(b.x),int(b.y))}
        self.eye=aq.r.CompoundEye();self.brain=dna.brain(individual.genome)
        self.reflex=integrated.CapacityReflex() if individual.genome.inertial else None
        if self.reflex:self.reflex.begin(b.speed,b.heading,b.turn)
        self.baseline=(0.,0.);self.motivation=0.;self.cost=0.;self.gain=0.;self.meals=0
        self.damage=0.;self.distance=0.;self.refractory=0.
    def state(self,t):
        b=self.w.body
        return mating.Organism(self.individual,self.genes,(b.x,b.y),b.energy,30.+t,self.refractory,b.integrity)
    def decide(self,food,snapshot,t,mode):
        w=self.w;g=self.individual.genome;w.food=list(food)
        prox,light=self.eye.observe(w);_,odor=fields.odor(w,self.eye)
        vision=fields.retina(w,self.eye)
        wl,wo=aq.b.weights('adaptive',1-w.body.energy/100.,.1)
        obs=w.perceive();base,_,_=self.brain.forward((obs[0],*self.eye.pooled(prox),*obs[4:]))
        ordinary,*_=dna.motor(g,base,prox,light,odor,vision,wl,wo,self.eye,g.sensory)
        self.baseline=ordinary
        self.motivation=0.;self.partner=(0.,0.)
        if mode=='pheromone':
            samples=mating.sectors(self.state(t),snapshot,w.body.heading,ANGLES)
            self.motivation,self.partner=motivation(self.state(t),samples)
    def move(self,*,forward_scale=1.,basal_scale=1.):
        w=self.w;b=w.body;g=self.individual.genome
        temp,sensors=aq.c.thermal_sense(w,1.)
        # Preserve ancestral thermal/contact override; satiety affects food/ordinary drive only.
        ordinary=self.baseline
        if g.satiety_enabled and not b.prev_collision:ordinary=dna.activity(g,ordinary,b.energy)
        alpha=self.motivation if not b.prev_collision else 0.
        request=tuple((1-alpha)*x+alpha*y for x,y in zip(ordinary,self.partner))
        cmd,urgency=aq.c.protect(request,temp,sensors,'priority')
        if urgency>0. or b.prev_collision:cmd,_=aq.c.protect(self.baseline,temp,sensors,'priority')
        capacity=curves.capacity(b.energy,'late')
        cmd=tuple(x*capacity for x in cmd)
        if self.reflex:cmd=self.reflex.command_limited(cmd,capacity,urgency>0. or bool(b.prev_collision))
        w.food=[] # feeding resolved once for the shared pool after both moves
        cost=COST if basal_scale==1. else costs.policy('work',basal_scale=basal_scale)
        st=aq.ground_model.ground_integrate(w,cmd,cost,forward_scale=forward_scale,basal_scale=basal_scale)
        self.cost+=st['metabolic_cost']
        return st
    def finish(self,old,st,contact):
        b=self.w.body
        self.distance+=math.dist(old,(b.x,b.y))
        if self.reflex:self.reflex.observe(b.speed,b.heading,b.turn,DT,bool(st['collision'] or contact))
        loss=min(b.integrity,8*max(0.,aq.c.heat(self.w,b.x,b.y,1.)-.65)*DT)
        b.integrity-=loss;self.damage+=loss

def episode(seed,env,distance,energy,mode,horizon=HORIZON):
    rng=random.Random(seed*17311+env*7919)
    angle=rng.uniform(-math.pi,math.pi)
    center=(11.+4*math.cos(angle),11.+4*math.sin(angle))
    axis=(-math.sin(angle),math.cos(angle))
    agents=[]
    for i,sign in enumerate((-1,1)):
        pos=tuple(x+sign*distance/2*y for x,y in zip(center,axis))
        g=replace(dna.founder(seed,'turn',True),satiety_enabled=True,satiety_threshold=50.,satiety_sensitivity=.06)
        individual=mating.genetics.Individual(f'A-{i}',0,(),g)
        agents.append(Agent(individual,env,0,pos,rng.uniform(-math.pi,math.pi),energy))
    plan=fields.plan(agents[0].w,env,0,horizon,4)
    food=[];cursor=0;contacts=0;birth=None;first_contact=None;trace=[]
    initial=2*energy;min_distance=distance;supplied=0;tick=0
    for tick0 in range(horizon*4):
        tick=tick0+1;t=tick0*DT
        if any(not a.state(t).alive for a in agents):tick=tick0;break
        while cursor<len(plan) and plan[cursor][0]==tick0:
            food.append(plan[cursor][1]);cursor+=1;supplied+=1
        snapshot=tuple(a.state(t) for a in agents)
        if tick0%4==0:
            for a in agents:a.decide(food,snapshot,t,mode)
        old=[a.state(t).position for a in agents]
        steps=[a.move() for a in agents]
        contact=math.dist(*(a.state(t).position for a in agents))<.6
        if contact:
            contacts+=1
            for a,p in zip(agents,old):
                b=a.w.body;b.x,b.y=p;b.speed=0.;b.prev_collision=1
        # Shared portions: nearest eligible agent wins each; at most one meal per microstep.
        fed=set()
        for p in list(food):
            candidates=[a for a in agents if a.individual.individual_id not in fed and
                a.state(t).alive and a.w.body.energy<95. and math.dist(a.state(t).position,p)<=.55]
            if not candidates:continue
            a=min(candidates,key=lambda a:(math.dist(a.state(t).position,p),a.individual.individual_id))
            gain=min(12.,100.-a.w.body.energy);a.w.body.energy+=gain;a.gain+=gain;a.meals+=1
            fed.add(a.individual.individual_id);food.remove(p)
        for a,p,st in zip(agents,old,steps):a.finish(p,st,contact)
        current=tuple(a.state(tick*DT) for a in agents)
        gap=math.dist(*(o.position for o in current));min_distance=min(min_distance,gap)
        if gap<=mating.CONTACT and first_contact is None:first_contact=tick*DT
        if tick%20==0:trace.append(dict(tick=tick,positions=[o.position for o in current],energy=[o.energy for o in current],drive=[a.motivation for a in agents]))
        if mating.compatible(*current):
            pa,pb,child,event=mating.reproduce(*current,seed=env*100000+seed,index=0)
            birth=dict(tick=tick,child=child.record(),parents=[pa.record(),pb.record()],event=event)
            assert abs(initial-sum(a.cost for a in agents)+sum(a.gain for a in agents)-pa.energy-pb.energy-child.energy-2*mating.OVERHEAD)<1e-7
            break
    assert supplied==len(food)+sum(a.meals for a in agents)
    assert abs(initial-sum(a.cost for a in agents)+sum(a.gain for a in agents)-sum(a.w.body.energy for a in agents))<1e-7
    return dict(seed=seed,env=env,distance=distance,energy=energy,mode=mode,steps=tick,
        contact=first_contact is not None,first_contact=first_contact,birth=birth,
        min_distance=min_distance,contacts=contacts,meals=sum(a.meals for a in agents),
        cost=sum(a.cost for a in agents),damage=sum(a.damage for a in agents),
        final_energy=sum(a.w.body.energy for a in agents),trace=trace)

def run():
    rows=[episode(s,e,d,q,m) for s in SEEDS for e in CONTEXTS for d in DISTANCES for q in ENERGIES for m in MODES]
    summary={}
    for d in DISTANCES:
        for q in ENERGIES:
            for m in MODES:
                rr=[r for r in rows if (r['distance'],r['energy'],r['mode'])==(d,q,m)]
                n=len(rr);summary[f'{d}/{q}/{m}']=dict(n=n,contact=sum(r['contact'] for r in rr)/n,
                    birth=sum(r['birth'] is not None for r in rr)/n,
                    restricted_birth_time=sum(r['steps']*DT if r['birth'] else HORIZON*4*DT for r in rr)/n,
                    min_distance=sum(r['min_distance'] for r in rr)/n,
                    meals=sum(r['meals'] for r in rr)/n,cost=sum(r['cost'] for r in rr)/n)
    return dict(summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    r=run();Path(a.out).write_text(mating.genetics.canonical(r));print(json.dumps(r['summary'],indent=2))
