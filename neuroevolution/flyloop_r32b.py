import json
from pathlib import Path
from neuroevolution import flyloop_r30a_lifecycle as life
if __name__=='__main__':
    frames=[]
    args=(35100,48200,2,'pheromone')
    baseline=life.episode(*args,horizon=120)
    observed=life.episode(*args,horizon=120,observer=frames.append)
    assert baseline==observed
    assert frames
    Path('frames.json').write_text(json.dumps(frames,allow_nan=False))
    html=Path('viewer.html').read_text().replace('/*DATA*/[]',json.dumps(frames,allow_nan=False))
    Path('replay.html').write_text(html)
    print('neutrality PASS; frames',len(frames))
