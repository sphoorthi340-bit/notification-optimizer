"""Bounded branch replay from actual task simulators; no public shared server."""
import copy
import hashlib
import json
import random
import subprocess
from pathlib import Path
from server.simulator import (SchedulerSimulator, NegotiatorSimulator, ArchivistSimulator,
                             FirefighterSimulator, SommelierSimulator)
ROOT=Path(__file__).resolve().parents[1]
TASKS={'scheduler':(SchedulerSimulator,7),'negotiator':(NegotiatorSimulator,7),
       'archivist':(ArchivistSimulator,3),'firefighter':(FirefighterSimulator,2),'sommelier':(SommelierSimulator,3)}

def choices(task,obs):
    if task=='scheduler':return [('Spend one send',{'decision':'send'}),('Hold',{'decision':'skip'})]
    if task=='negotiator':return [('Send promo',{'decision':'send','notification_type':'promo'}),('Hold',{'decision':'skip'})]
    if task=='firefighter':
        q=obs['notification_queue'];critical=next(i['id'] for i in q if i['urgency']==1);secondary=next(i['id'] for i in q if i['urgency']==2)
        return [('Send critical + schedule second',{'send_now_id':critical,'schedule_id':secondary,'discard_ids':[i['id'] for i in q if i['age_mins']>60]}),('Send secondary',{'send_now_id':secondary}),('Hold',{'decision':'skip'})]
    return [('Hold',{'decision':'skip'})]+[(f'Send {t}',{'decision':'send','notification_type':t}) for t in ['social','promo','system','reco']]

def export():
    result={'seed':42,'source_base':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'simulator_sha256':hashlib.sha256((ROOT/'server/simulator.py').read_bytes()).hexdigest(),'tasks':{}}
    for task,(kind,depth) in TASKS.items():
        random.seed(42);sim=kind();obs=sim.reset();nodes=[]
        def walk(sim,obs,rng,remaining,total,terminal=False):
            index=len(nodes);node={'observation':obs,'total':round(total,8),'terminal':terminal,'limit':remaining==0 and not terminal,'choices':[]};nodes.append(node)
            if remaining and not terminal:
                for label,action in choices(task,obs):
                    random.setstate(rng);child=copy.deepcopy(sim);after,reward,done=child.step(action);child_rng=random.getstate()
                    nxt=walk(child,after,child_rng,remaining-1,total+reward,done)
                    node['choices'].append(dict(label=label,action=action,reward=reward,next=nxt))
            return index
        walk(sim,obs,random.getstate(),depth,0)
        result['tasks'][task]={'max_replay_steps':depth,'nodes':nodes}
    return result

if __name__=='__main__':
    (ROOT/'docs/lab/replay.json').write_text(json.dumps(export(),separators=(',',':'))+'\n')
