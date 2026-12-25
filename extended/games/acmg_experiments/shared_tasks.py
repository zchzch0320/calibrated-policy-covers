"""Multi-state exact Block games and public tasks for the shared-task study.

Training receives observations and actions only. Latent arrays below belong
to the simulator/evaluator, never to mixture selection or regression.
"""
from dataclasses import dataclass, asdict
from time import perf_counter
import numpy as np
from .core import TabularZeroSumMG
from .pce import ObservationBlockGame, ObservationPolicy
from .calibration_study import CompactSelector
from .coupled_lock import coupled_lock


@dataclass(frozen=True)
class RadixDecoder:
    coordinate: int
    p: int
    horizon: int
    states: int
    name: str

    def __call__(self, observation):
        x = np.asarray(observation, dtype=np.int64)
        coordinate = np.where(x // (self.states**self.p) == self.horizon-1,
                              0, self.coordinate)
        z = (x // (self.states**coordinate)) % self.states
        return int(z) if z.ndim == 0 else z


def branch_game(horizon, states, leak, seed):
    """Action-controlled branch switches with common, known reachability floor.

    A small uniform reset prevents absorbing dead branches. Rows and columns
    are independently permuted; both players control transitions.
    """
    if states < 3 or not 0 < leak < 1:
        raise ValueError('branch games need S>=3 and 0<leak<1')
    rng = np.random.default_rng(seed+781)
    p = np.full((horizon-1, states, 2, 2, states), leak/states)
    for h in range(horizon-1):
        for z in range(states):
            dest = np.array([[z, (z+1) % states], [0, (z+2) % states]])
            if z == 0:
                dest = np.array([[1, 2], [states-1, 0]])
            dest = dest[rng.permutation(2)][:, rng.permutation(2)]
            for a in range(2):
                for b in range(2):
                    p[h,z,a,b,dest[a,b]] += 1-leak
    r = np.zeros((horizon, states, 2, 2)); r[-1,1] = 1
    return TabularZeroSumMG(p,r,np.ones(states)/states,'branch_reset')


class RadixGame(ObservationBlockGame):
    def __init__(self, latent, p=2, true_coordinate=1):
        self.p=p; self.true_coordinate=true_coordinate
        self.width=latent.S**p
        super().__init__(latent, nuisance_size=latent.S**(p-1))
        if not 0 <= true_coordinate < p:
            raise ValueError('bad coordinate')

    def observation_id(self, stage, latent, nuisance):
        coord=0 if stage==self.H-1 else self.true_coordinate
        radix=self.S**coord
        return stage*self.width+(int(nuisance)%radix)+int(latent)*radix+(int(nuisance)//radix)*radix*self.S

    def _decode_id(self, observation):
        h,x=divmod(int(observation),self.width)
        coord=0 if h==self.H-1 else self.true_coordinate; radix=self.S**coord
        return h,(x//radix)%self.S,(x%radix)+(x//(radix*self.S))*radix

    def reward_matrix(self,h,x):
        return np.full((self.A,self.B),float(h==self.H-1 and int(x)%self.S==1))

    def rollout_batch(self,policies,selected,rng,forced_stage=None):
        n=len(selected); latent=rng.choice(self.S,size=n,p=self._latent_game.d0)
        obs=np.empty((n,self.H),dtype=np.int32); acts=np.empty_like(obs)
        for h in range(self.H):
            coord=0 if h==self.H-1 else self.true_coordinate; radix=self.S**coord
            bits=rng.integers(self.width,size=n)
            bits += (latent-(bits//radix)%self.S)*radix
            x=h*self.width+bits; obs[:,h]=x; joint=rng.integers(self.J,size=n)
            if h != forced_stage:
                for index in np.unique(selected):
                    selector=policies[int(index)].selectors[h]
                    if selector is None: continue
                    loc=np.flatnonzero(selected==index)
                    unique,inverse=np.unique(x[loc],return_inverse=True)
                    chosen=np.asarray([selector(int(v)) for v in unique])
                    joint[loc]=chosen[inverse]
            acts[:,h]=joint
            if h<self.H-1:
                cdf=np.cumsum(self._latent_game.P[h,latent,joint//self.B,joint%self.B],axis=1)
                latent=(rng.random(n)[:,None]>cdf).sum(axis=1).clip(max=self.S-1)
        self.training_episodes+=n
        return obs,acts


class PublicTask:
    def __init__(self,env,task):
        self.base=env; self.task=task
        for k in ['H','S','A','B','J','p','width','nuisance_size']:
            setattr(self,k,getattr(env,k))
        # Fixed task bank, independent of environment/provider seeds or results.
        if task < self.S:
            self.terminal=np.eye(self.S)[(task+1)%self.S]
        else:
            self.terminal=np.random.default_rng(99000+task).uniform(0,1,self.S)

    def reward_matrix(self,h,x):
        if h==self.H-1:
            return np.full((self.A,self.B),self.terminal[int(x)%self.S])
        if self.task>=self.S:
            matrix=np.array([[.2,.8],[.7,.1]]) if self.task%2 else np.eye(2)
            return .25*matrix/(self.H-1)
        return np.zeros((self.A,self.B))

    def observation_id(self,*args): return self.base.observation_id(*args)

    def evaluate_augmented_game(self):
        game=self.base.evaluate_augmented_game(); reward=np.empty_like(game.R)
        for h in range(self.H):
            for z in range(self.S):
                for k in range(self.nuisance_size):
                    reward[h,z*self.nuisance_size+k]=self.reward_matrix(h,self.observation_id(h,z,k))
        return TabularZeroSumMG(game.P,reward,game.d0,'public_task_'+str(self.task))


def make_case(family,horizon,states,leak,seed):
    latent=coupled_lock(horizon,seed) if family=='lock' else branch_game(horizon,states,leak,seed)
    p=4 if states==2 else 2
    env=RadixGame(latent,p,seed%p)
    ds=[RadixDecoder(i,p,horizon,states,str(i)) for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(ds)
    return env,ds


def compact_covers(covers):
    """Serialize fitted policy heads as inert arrays, and restore callables."""
    encoded=[]; restored=[]
    for stage in covers:
        records=[]; policies=[]
        for policy in stage:
            selectors=[]; restored_selectors=[]
            for selector in policy.selectors:
                if selector is None:
                    selectors.append(None); restored_selectors.append(None); continue
                ds=[]; heads=[]
                for function in selector.__defaults__[0]:
                    pred,fixed=function.__defaults__
                    ds.append(pred.decoder); heads.append(pred.table[:,pred.decoder(fixed)].tolist())
                selectors.append(dict(decoders=[asdict(d) for d in ds],heads=heads))
                restored_selectors.append(CompactSelector(ds,np.asarray(heads)))
            records.append(dict(H=policy.n_stages,J=policy.n_joint_actions,name=policy.name,selectors=selectors))
            policies.append(ObservationPolicy(policy.n_stages,policy.n_joint_actions,restored_selectors,policy.name))
        encoded.append(records); restored.append(policies)
    return encoded,restored


def return_weights(env,covers,raw,n):
    """Restricted empirical-return selector for the predeclared task 0.

    Uses only the same calibration trajectories and public terminal outcomes.
    This is not an implementation of all adaptive exploration algorithms.
    """
    start=perf_counter(); weights=[]
    for h,cover in enumerate(covers):
        w=np.ones(len(cover))/len(cover)
        if 0<h<env.H-1:
            scores=np.array([(raw[f'x_{h}_{i}'][:n,-1]%env.S==1).mean() for i in range(len(cover))])
            w=(scores==scores.max()).astype(float); w/=w.sum()
        weights.append(w)
    return weights,dict(optimization_seconds=perf_counter()-start,status='ok',stages=[],failures=[])
