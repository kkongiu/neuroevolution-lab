"""R27B: model-based, bounded instinctive inertial feedback."""
import argparse,json,math
from pathlib import Path
from neuroevolution import flyloop_r24a as plant, flyloop_r26d as aquarium
from neuroevolution.flyloop_r27a import InertialSensor

DT=.05
SUB=.005
def clamp(x,lo,hi):return min(hi,max(lo,x))
def dead(x,threshold):return 0. if abs(x)<=threshold else math.copysign(abs(x)-threshold,x)

class Reflex:
    """Efference copy predicts intended inertial readings; actual IMU closes loop.
    No position or absolute orientation input to the controller. The nominal
    plant runs in its own frame. Positive propulsion never exceeds request.
    """
    def __init__(self,model='ground'):
        self.model=model
        self.updates=0
    def reset(self,speed,yaw):
        self.reference=plant.State(v=speed,vx=speed,omega=yaw)
        self.expected=InertialSensor(speed,0.)
        self.yaw_error=0.
        self.angle_error=0.
        self.accel_error=0.
        self.lateral_error=0.
    def command(self,request,bypass=False):
        self.bypass=bypass
        # Predict intended motion using the original request, not correction.
        for _ in range(10):plant.step(self.reference,request,self.model,SUB)
        r=self.reference
        self.prediction=self.expected.sample(r.vx,r.vy,r.heading,r.omega,DT)
        if bypass:return request
        steer=clamp(request[1]+clamp(.65*dead(self.yaw_error,.005)+.8*dead(self.angle_error,.005),-.4,.4),-1.,1.)
        # Only reduce positive propulsion under unexpected acceleration/load.
        load=max(0.,self.accel_error-.08,abs(self.lateral_error)-.12)
        throttle=max(0.,request[0]-min(.3,.18*load)) if request[0]>0 else request[0]
        result=(throttle,steer)
        self.updates+=int(result!=request)
        return result
    def feedback(self,reading,speed=None,contact=False):
        if self.bypass or contact:
            # Ground-only use of existing signed speed proprioception for reset.
            self.reset(speed if speed is not None else self.reference.v,reading.yaw_rate)
            return
        p=self.prediction
        self.yaw_error=p.yaw_rate-reading.yaw_rate
        self.angle_error=clamp(.995*self.angle_error+DT*self.yaw_error,-.6,.6)
        self.accel_error=.65*self.accel_error+.35*(reading.forward_acceleration-p.forward_acceleration)
        self.lateral_error=.65*self.lateral_error+.35*(reading.lateral_acceleration-p.lateral_acceleration)

class GroundReflex(Reflex):
    """Aquarium sensor adapter: passes only inertial readings into reflex."""
    def begin(self,speed,heading,yaw):
        self.sensor=InertialSensor(speed*math.cos(heading),speed*math.sin(heading))
        self.reset(speed,yaw)
        self.updates=0
    def observe(self,speed,heading,yaw,dt,contact):
        assert dt==DT
        reading=self.sensor.sample(speed*math.cos(heading),speed*math.sin(heading),heading,yaw,dt)
        self.feedback(reading,speed,contact)

def bench(model,case,mode,enabled):
    """Same commands; deterministic impulses at t=2,4,6 s.
    Yaw disturbances alter angular velocity, not heading instantaneously.
    Longitudinal impulses alter velocity, not location. Air lateral impulse
    is intentionally diagnostic only, not a claim of lateral stabilization.
    """
    s=plant.State()
    sensor=InertialSensor(0.,0.)
    ctrl=Reflex(model);ctrl.reset(0.,0.)
    trace=[]
    for i in range(160):
        t=i*DT
        request=plant.commands(case,(i//4)*.2)
        if enabled:cmd=ctrl.command(request)
        else:cmd=request
        if i in (40,80,120):
            sign=1 if i!=80 else -1
            if mode=='yaw':s.omega+=sign*.9
            elif mode=='forward':
                impulse=sign*.4
                s.vx+=impulse*math.cos(s.heading);s.vy+=impulse*math.sin(s.heading)
                s.v=s.vx*math.cos(s.heading)+s.vy*math.sin(s.heading)
            elif mode=='lateral' and model=='air':
                s.vx-=sign*.4*math.sin(s.heading);s.vy+=sign*.4*math.cos(s.heading)
        for _ in range(10):plant.step(s,cmd,model,SUB)
        reading=sensor.sample(s.vx,s.vy,s.heading,s.omega,DT)
        if enabled:ctrl.feedback(reading)
        trace.append(dict(t=(i+1)*DT,x=s.x,y=s.y,heading=s.heading,yaw=s.omega,vx=s.vx,vy=s.vy,
            request=request,command=cmd,forward_acceleration=reading.forward_acceleration,lateral_acceleration=reading.lateral_acceleration))
    return trace,ctrl.updates

def score(trace,reference):
    n=len(trace)
    return dict(yaw_rmse=math.sqrt(sum((a['yaw']-b['yaw'])**2 for a,b in zip(trace,reference))/n),
        heading_rmse=math.sqrt(sum((a['heading']-b['heading'])**2 for a,b in zip(trace,reference))/n),
        velocity_rmse=math.sqrt(sum((a['vx']-b['vx'])**2+(a['vy']-b['vy'])**2 for a,b in zip(trace,reference))/n),
        final_position_error=math.hypot(trace[-1]['x']-reference[-1]['x'],trace[-1]['y']-reference[-1]['y']))

def run():
    rows=[]
    for model in ('ground','air'):
        for case in ('straight','pivot','turn_0.5_1','alternating'):
            reference,_=bench(model,case,'none',False)
            for mode in ('none','yaw','forward')+ (('lateral',) if model=='air' else ()):
                for enabled in (False,True):
                    trace,updates=bench(model,case,mode,enabled)
                    if mode=='none':assert trace==reference and updates==0
                    rows.append(dict(model=model,case=case,disturbance=mode,enabled=enabled,
                        corrections=updates,**score(trace,reference),trace=trace))
    aquatic=[]
    for seed in (35106,42100):
        for env in (45100,45101):
            for layout in (0,1):
                for arm in ('turn','constant'):
                    base=aquarium.episode(seed,env,layout,arm)
                    ctrl=GroundReflex()
                    active=aquarium.episode(seed,env,layout,arm,reflex=ctrl)
                    aquatic.append(dict(seed=seed,env=env,layout=layout,arm=arm,
                        identical=base==active,corrections=ctrl.updates,
                        baseline_survived=base['survived'],active_survived=active['survived'],
                        baseline_meals=len(base['meals']),active_meals=len(active['meals']),
                        baseline_energy=base['final_energy'],active_energy=active['final_energy'],
                        baseline_distance=base['distance'],active_distance=active['distance']))
    return dict(bench=rows,aquarium=aquatic,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    result=run();path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False))
    print(json.dumps(dict(bench=[{k:v for k,v in row.items() if k!='trace'} for row in result['bench']],aquarium=result['aquarium'],diagnostic_only=True),indent=2))
