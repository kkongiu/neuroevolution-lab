"""R27A: passive planar IMU; never writes a motor command."""
import argparse,json,math
from dataclasses import dataclass,asdict
from pathlib import Path
from neuroevolution import flyloop_r24a as plant, flyloop_r26d as aquarium

@dataclass(frozen=True)
class Reading:
    forward_acceleration:float
    lateral_acceleration:float
    yaw_rate:float

class InertialSensor:
    """Ideal interval-averaged planar acceleration projected into end body frame.
    Velocity vector and heading are physical transduction inputs, not neural outputs.
    No global position, absolute heading, speed or integrated navigation output.
    """
    def __init__(self,vx,vy):
        self._previous=(vx,vy)
    def sample(self,vx,vy,heading,yaw_rate,dt):
        if not all(math.isfinite(x) for x in (vx,vy,heading,yaw_rate,dt,*self._previous)) or dt<=0:
            raise ValueError("invalid inertial sample")
        ax=(vx-self._previous[0])/dt
        ay=(vy-self._previous[1])/dt
        c,s=math.cos(heading),math.sin(heading)
        result=Reading(ax*c+ay*s,-ax*s+ay*c,yaw_rate)
        self._previous=(vx,vy)
        return result

class GroundObserver:
    """Passive observer, with one readout after each 50 ms ground update."""
    def begin(self,speed,heading,yaw_rate):
        self.sensor=InertialSensor(speed*math.cos(heading),speed*math.sin(heading))
        self.trace=[]
        self.elapsed=0.
    def observe(self,speed,heading,yaw_rate,dt):
        result=self.sensor.sample(speed*math.cos(heading),speed*math.sin(heading),heading,yaw_rate,dt)
        self.elapsed+=dt
        self.trace.append(dict(t=self.elapsed,**asdict(result)))
        return result

def peaks(readings):
    return {key:max((abs(x[key]) for x in readings),default=0.) for key in
            ('forward_acceleration','lateral_acceleration','yaw_rate')}

def bench(model,case):
    # Sample the true velocity vector, including air slip, at 50 ms intervals.
    dt=.005
    s=plant.State()
    sensor=InertialSensor(s.vx,s.vy)
    trace=[]
    for i in range(1600):
        plant.step(s,plant.commands(case,(i//40)*.2),model,dt)
        if (i+1)%10==0:
            reading=sensor.sample(s.vx,s.vy,s.heading,s.omega,.05)
            trace.append(dict(t=(i+1)*dt,**asdict(reading)))
    return dict(model=model,case=case,peaks=peaks(trace),trace=trace)

def run():
    benches=[bench(model,case) for model in ('ground','air') for case in plant.CASES]
    rows=[]
    for seed in (35106,42100):
        for env in (45100,45101):
            for layout in (0,1):
                for arm in aquarium.ARMS:
                    base=aquarium.episode(seed,env,layout,arm)
                    observer=GroundObserver()
                    sensed=aquarium.episode(seed,env,layout,arm,observer=observer)
                    assert base==sensed,(seed,env,layout,arm)
                    assert len(observer.trace)==base['steps']
                    assert all(math.isfinite(v) for x in observer.trace for v in x.values())
                    rows.append(dict(genome=seed,environment=env,layout=layout,arm=arm,
                        identical=True,steps=base['steps'],survived=base['survived'],
                        meals=len(base['meals']),peaks=peaks(observer.trace),imu=observer.trace))
    return dict(bench=benches,aquarium=rows,behavior_identical=True,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    a=p.parse_args()
    result=run()
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False))
    print(json.dumps(dict(bench=[{k:v for k,v in x.items() if k!='trace'} for x in result['bench']],
        aquarium=[{k:v for k,v in x.items() if k!='imu'} for x in result['aquarium']],
        behavior_identical=True,diagnostic_only=True),indent=2))
