"""A coupled library-sampling instance with a known first transition.

Only the simulator accesses hidden states. Batched collection returns the
same observed stage-two tuples as independent three-step rollouts.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .core import TabularZeroSumMG
from .coupled_lock import CoupledLockGame
from .coordinate import FittedStage,fit_coordinate_pe


@dataclass
class EntryPolicy:
    entry_probability: float
    name: str
    def action_probabilities(self,h,x):
        if h:
            return np.ones(8)/8
        out=np.zeros(8)
        out[0]=1-self.entry_probability
        out[4]=self.entry_probability
        return out
    def action(self,h,x,rng):
        return int(rng.integers(8)) if h else 4*int(rng.random()<self.entry_probability)


def make_library(size):
    if size<4: raise ValueError('library needs at least four distinct policies')
    probabilities=[1.]+[(i-2)/size**3 for i in range(2,size+1)]
    return [EntryPolicy(r,f'behavior_{i}') for i,r in enumerate(probabilities)]


def library_latent(theta,signal=.04):
    if theta not in (-1,1) or not 0<signal<=.05: raise ValueError('invalid instance')
    p=np.zeros((2,2,4,2,2))
    for a in range(4):
        d,u=divmod(a,2)
        p[0,:,a,:,1]=d
        for b in range(2):
            p[1,1,a,b,1]=.5+theta*signal*(-1)**d+.125*(-1)**(u+b)
    p[...,0]=1-p[...,1]
    reward=np.zeros((3,2,4,2));reward[-1,1]=1
    return TabularZeroSumMG(p,reward,np.array([1.,0.]),'coupled_library')


class LibraryGame(CoupledLockGame):
    def collect_library_observations(self,policies,weights,n,rng):
        """Vectorized simulator; returns observations, actions, public outcomes."""
        chosen=rng.choice(len(policies),size=n,p=weights)
        probabilities=np.asarray([policy.entry_probability for policy in policies])
        state=(rng.random(n)<probabilities[chosen]).astype(np.int64)
        bits=rng.integers(self.width,size=n)
        bits=(bits&~(1 << self.true_coordinate))|(state << self.true_coordinate)
        xs=self.width+bits
        joint=rng.integers(self.J,size=n)
        success=self._latent_game.P[1,state,joint//self.B,joint%self.B,1]
        outcomes=(rng.random(n)<success).astype(float)
        self.training_episodes+=n
        return xs,joint,outcomes


def fit_library_policy(env,decoders,data,tau=1e-4):
    start=perf_counter()
    d,heads=fit_coordinate_pe(*data,decoders,env.J,1,tau)
    root=np.zeros((2,env.J));root[:,4:]=1
    policies=[FittedStage(env,0,decoders[0],root),FittedStage(env,1,d,heads),
              FittedStage(env,2,decoders[0],np.zeros((2,env.J)))]
    return policies,perf_counter()-start
