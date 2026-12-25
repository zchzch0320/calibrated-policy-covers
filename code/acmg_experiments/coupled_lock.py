"""Hidden progress, coupled mixed equilibria, and a public terminal outcome."""
from dataclasses import dataclass
import numpy as np
from .coordinate import CoordinateGame
from .core import TabularZeroSumMG


@dataclass(frozen=True)
class TerminalCoordinateDecoder:
    coordinate: int
    p: int
    horizon: int
    name: str

    def __call__(self, observation):
        x=np.asarray(observation,dtype=np.int64)
        coordinate=np.where(x//(1 << self.p)==self.horizon-1,0,self.coordinate)
        out=(x >> coordinate)&1
        return int(out) if out.ndim==0 else out


class CoupledLockGame(CoordinateGame):
    def observation_id(self, stage, latent, nuisance):
        i=0 if stage==self.H-1 else self.true_coordinate
        low=int(nuisance)&((1 << i)-1)
        high=int(nuisance) >> i
        return stage*self.width+low+(int(latent) << i)+(high << (i+1))

    def _decode_id(self, observation):
        h,x=divmod(int(observation),self.width)
        i=0 if h==self.H-1 else self.true_coordinate
        return h,(x >> i)&1,(x&((1 << i)-1))+((x >> (i+1)) << i)

    def reward_matrix(self, h, observation):
        # Public terminal bit; nonterminal reward does not depend on any decoder.
        reward=(int(observation)&1) if h==self.H-1 else 0
        return np.full((self.A,self.B),reward,dtype=float)

    def sample_candidate(self,h,decoder,probabilities,x,joint,rng):
        z=int(rng.random()<probabilities[decoder(x),joint])
        i=0 if h+1==self.H-1 else decoder.coordinate
        bits=int(rng.integers(self.width))
        bits=(bits&~(1 << i))|(z << i)
        return (h+1)*self.width+bits


def coupled_lock(horizon=8, seed=0):
    if horizon < 3:
        raise ValueError('lock needs at least three stages')
    h=horizon
    alpha=1/h
    p=np.zeros((h-1,2,2,2,2))
    rng=np.random.default_rng(seed+809)
    gate=np.array([[1.,1-alpha],[0.,1.]])
    for t in range(h-1):
        p[t,1,:,:,1]=gate[rng.permutation(2)][:,rng.permutation(2)]
    p[...,0]=1-p[...,1]
    reward=np.zeros((h,2,2,2)); reward[-1,1]=1
    return TabularZeroSumMG(p,reward,np.array([.5,.5]),'coupled_hidden_lock')


def analytic_lock(horizon):
    a=1/horizon
    return dict(uniform_progress=.5*((3-a)/4)**(horizon-1),
                equilibrium_value=.5*(1/(1+a))**(horizon-1),
                max_deviation_vs_uniform=.5*(1-a/2)**(horizon-1),
                min_deviation_vs_uniform=.5*(.5)**(horizon-1),
                uniform_pair_gap=.5*((1-a/2)**(horizon-1)-(.5)**(horizon-1)),
                centralized_max_progress=.5)
