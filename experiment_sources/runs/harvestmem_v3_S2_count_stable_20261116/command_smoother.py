"""Uniform joint-target low-pass filter; no task, phase or termination inputs."""
import numpy as np

class CommandSmoother:
    def __init__(self,alpha):
        if not 0<alpha<=1:raise ValueError('alpha must be in (0,1]')
        self.alpha=float(alpha)
        self.reset()

    def reset(self):
        self.previous=None

    def __call__(self,executed_actions,current_state):
        actions=np.asarray(executed_actions).copy()
        if self.previous is None:self.previous=np.asarray(current_state)[:7].copy()
        for action in actions:
            self.previous=self.alpha*action[:7]+(1-self.alpha)*self.previous
            action[:7]=self.previous
        return actions
