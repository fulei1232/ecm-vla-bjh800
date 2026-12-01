"""Causal proprioceptive receipt memory; no count/fruit/oracle inputs."""
from collections import deque
import numpy as np
from memory_management.count_decision import ReleaseTrigger

class ReceiptMemory:
    def __init__(self,basket,gap_threshold):
        if not np.isfinite(gap_threshold) or gap_threshold<0:raise ValueError('invalid calibrated threshold')
        self.basket=dict(basket);self.threshold=float(gap_threshold);self.reset()
    def reset(self):
        self.trigger=ReleaseTrigger(self.basket);self.k=0;self.last_t=None;self.closed=deque(maxlen=5);self.was_closing=False;self.score=None;self.events=[]
    def observe(self,t,executed_gripper,fingers,tcp):
        if t==self.last_t:return None
        q=np.asarray(fingers,float)
        if q.shape!=(2,) or not np.isfinite(q).all():raise ValueError('invalid finger observation')
        if executed_gripper is not None:
            command=float(executed_gripper)
            if command<0:
                if not self.was_closing:self.closed.clear();self.score=None
                # EG2 maps [-1,+1] to [-.01,.04] m per finger, with a closed joint limit of zero.
                empty_gap=2*float(np.clip(.025*command+.015,0,.04))
                self.closed.append(float(q.sum())-empty_gap);self.was_closing=True
            elif command>0:
                if self.was_closing:self.score=float(np.median(self.closed)) if len(self.closed)==5 else None
                self.was_closing=False
            else:
                self.closed.clear();self.was_closing=False;self.score=None
        released=self.trigger.observe(t,executed_gripper,q,tcp);self.last_t=t
        if not released:return None
        accepted=self.score is not None and self.score>=self.threshold
        if accepted:self.k+=1
        event=dict(t=int(t),cycle=self.trigger.cycle,closed_gap_score=self.score,accepted=bool(accepted),count=self.k)
        self.events.append(event);return event

def self_check():
    basket=dict(center=[0,0,0],inner_half=[1,1],height=.1);m=ReceiptMemory(basket,.025);tcp=[0,0,.2]
    m.observe(0,None,[.04,.04],tcp)
    for t in range(1,6):m.observe(t,-1,[.025,.025],tcp)
    for t in range(6,9):m.observe(t,1,[.04,.04],tcp)
    assert m.k==1 and m.observe(8,1,[.04,.04],tcp) is None
    for t in range(9,14):m.observe(t,-1,[0,0],tcp)
    for t in range(14,17):m.observe(t,1,[.04,.04],tcp)
    assert m.k==1 and not m.events[-1]['accepted']
    for t in range(17,22):m.observe(t,-.1,[.0125,.0125],tcp)
    for t in range(22,25):m.observe(t,1,[.04,.04],tcp)
    assert m.k==1 and not m.events[-1]['accepted']
    m.reset();assert m.k==0 and not m.events
    return dict(positive_write=True,empty_no_write=True,partial_empty_no_write=True,duplicate_idempotent=True,reset_zero=True)

if __name__=='__main__':print(self_check())
