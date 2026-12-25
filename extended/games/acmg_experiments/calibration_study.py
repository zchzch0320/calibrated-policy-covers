"""Observable-data calibration controls, shared fitting, and evaluator diagnostics."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from .coordinate import FittedStage, fit_coordinate_pe
from .coupled_lock import CoupledLockGame, TerminalCoordinateDecoder
from .core import TabularZeroSumMG, best_response_max, best_response_min, state_action_occupancy
from .mixture_baselines import frequency_weights, empirical_objective
from .pce import ObservationPolicy


def l1_values_gradient(d, w, alpha=.01, states=2):
    """One constraint per candidate decoder and library member."""
    f = np.asarray(d).reshape(-1, states, len(w))
    mixture = np.einsum('fsm,m->fs', f, w)
    denominator = mixture[:, :, None] + alpha*f
    ratio = np.divide(f*f, denominator, out=np.zeros_like(f), where=denominator > 0)
    slope = np.divide(f*f, denominator**2, out=np.zeros_like(f), where=denominator > 0)
    values = ratio.sum(axis=1).ravel()
    gradient = -np.einsum('fsi,fsj->fij', slope, f).reshape(-1, len(w))
    return values, gradient


def l1_weights(d, alpha=.01, states=2):
    d = np.asarray(d, dtype=float); m = d.shape[1]
    if states < 2 or d.shape[0] % states or alpha <= 0:
        raise ValueError('invalid event grouping or regularization')
    w0 = np.full(m, 1/m)
    x0 = np.r_[w0, l1_values_gradient(d, w0, alpha, states)[0].max()]
    def constraints(x):
        return x[-1] - l1_values_gradient(d, x[:-1], alpha, states)[0]
    def jacobian(x):
        return np.c_[-l1_values_gradient(d, x[:-1], alpha, states)[1],
                     np.ones((d.shape[0]//states)*m)]
    result = minimize(lambda x: x[-1], x0, jac=lambda x: np.r_[np.zeros(m), 1.],
                      method='SLSQP', bounds=[(0., 1.)]*m+[(0., 1/alpha)],
                      constraints=[dict(type='eq', fun=lambda x: x[:-1].sum()-1,
                                        jac=lambda x: np.r_[np.ones(m), 0.]),
                                   dict(type='ineq', fun=constraints, jac=jacobian)],
                      options=dict(maxiter=2000, ftol=1e-10))
    feasible = (np.isfinite(result.x).all() and abs(result.x[:-1].sum()-1)<1e-7
                and result.x[:-1].min()>=-1e-8 and constraints(result.x).min()>=-1e-6)
    if not result.success or not feasible:
        raise RuntimeError('L1 optimizer: '+str(result.message))
    w = np.maximum(result.x[:-1], 0); w /= w.sum()
    return w, dict(iterations=int(result.nit), objective=float(l1_values_gradient(d,w,alpha,states)[0].max()))


@dataclass
class CompactSelector:
    decoders: list
    heads: np.ndarray
    def __call__(self, x):
        return int(np.argmax([head[decoder(x)] for head,decoder in zip(self.heads,self.decoders)]))


def encode_covers(covers):
    """Serialize the provider's predictors without code objects or private paths."""
    stages = []
    for cover in covers:
        policies = []
        for policy in cover:
            selectors=[]
            for selector in policy.selectors:
                if selector is None:
                    selectors.append(None); continue
                decoders=[]; heads=[]
                for function in selector.__defaults__[0]:
                    pred, fixed = function.__defaults__
                    decoder=pred.decoder
                    decoders.append(dict(coordinate=decoder.coordinate,p=decoder.p,
                                         horizon=decoder.horizon,name=decoder.name))
                    heads.append(pred.table[:,pred.decoder(fixed)].tolist())
                selectors.append(dict(decoders=decoders,heads=heads))
            policies.append(dict(H=policy.n_stages,J=policy.n_joint_actions,
                                 name=policy.name,selectors=selectors))
        stages.append(policies)
    return stages


def decode_covers(encoded):
    return [[ObservationPolicy(p['H'],p['J'],
                [None if s is None else CompactSelector(
                    [TerminalCoordinateDecoder(**d) for d in s['decoders']],np.asarray(s['heads']))
                 for s in p['selectors']],p['name']) for p in cover] for cover in encoded]


class StudyGame(CoupledLockGame):
    def rollout_batch(self, policies, selected, rng, forced_stage=None):
        """Simulator boundary: return observations/actions only, charge full episodes.

        Selectors are evaluated on observed inputs, not all possible observations.
        Internal latent draws are never returned to the learning code.
        """
        n=len(selected); latent=rng.choice(self.S,size=n,p=self._latent_game.d0)
        observations=np.empty((n,self.H),dtype=np.int32)
        actions=np.empty((n,self.H),dtype=np.int16)
        for h in range(self.H):
            bits=rng.integers(self.width,size=n)
            coordinate=0 if h==self.H-1 else self.true_coordinate
            bits=(bits & ~(1 << coordinate)) | (latent << coordinate)
            x=h*self.width+bits; observations[:,h]=x
            joint=rng.integers(self.J,size=n)
            if h!=forced_stage:
                for index in np.unique(selected):
                    selector=policies[int(index)].selectors[h]
                    if selector is None: continue
                    where=np.flatnonzero(selected==index)
                    unique,inverse=np.unique(x[where],return_inverse=True)
                    chosen=np.asarray([selector(int(v)) for v in unique])
                    joint[where]=chosen[inverse]
            actions[:,h]=joint
            if h<self.H-1:
                chance=self._latent_game.P[h,latent,joint//self.B,joint%self.B,1]
                latent=(rng.random(n)<chance).astype(int)
        self.training_episodes+=n
        return observations,actions


def collect_calibration(env,covers,counts,seed):
    raw={}; cumulative={int(n):0. for n in counts}
    for h in range(1,env.H-1):
        for i,policy in enumerate(covers[h]):
            rng=np.random.default_rng(np.random.SeedSequence([seed,h,i]))
            obs=[]; acts=[]; elapsed=0.; previous=0
            for n in sorted(counts):
                start=perf_counter()
                x,a=env.rollout_batch([policy],np.zeros(n-previous,dtype=int),rng)
                obs.append(x); acts.append(a); elapsed+=perf_counter()-start
                cumulative[int(n)]+=elapsed; previous=n
            raw[f'x_{h}_{i}']=np.concatenate(obs)
            raw[f'a_{h}_{i}']=np.concatenate(acts)
    return raw,cumulative


def frequency_table(raw,covers,decoders,n,states=2):
    start=perf_counter(); tables=[]
    for h,cover in enumerate(covers):
        if h in (0,len(covers)-1): tables.append(None); continue
        d=np.zeros((len(decoders)*states,len(cover)))
        for i in range(len(cover)):
            xs=raw[f'x_{h}_{i}'][:n,h]
            for k,decoder in enumerate(decoders):
                d[k*states:(k+1)*states,i]=np.bincount(decoder(xs),minlength=states)/n
        tables.append(d)
    return tables,perf_counter()-start


def choose_weights(covers,tables,method,beta=.005,states=2,alpha=.01):
    start=perf_counter(); weights=[]; records=[]; failures=[]
    for h,(cover,d) in enumerate(zip(covers,tables)):
        if d is None or method=='equal':
            weights.append(np.full(len(cover),1/len(cover))); continue
        info={}
        try:
            if method=='l1': w,info=l1_weights(d,alpha,states)
            else: w=frequency_weights(d,method,beta)
        except Exception as exc:
            w=np.full(len(cover),1/len(cover))
            failures.append(dict(stage=h,error=type(exc).__name__+': '+str(exc)))
        score=empirical_objective(d,w,beta)
        threshold=7/(10*min(states,len(cover)))
        records.append(dict(stage=h,empirical_t=score,passes_numerical_threshold=score>=threshold-1e-9,**info))
        weights.append(w)
    return weights,dict(optimization_seconds=perf_counter()-start,stages=records,
                        failures=failures,status='equal_fallback' if failures else 'ok')


def collect_histograms(env,covers,weights,counts,seed,chunk=4096):
    """Independent stage buffers; shared prefixes across fixed allocations.

    Integer (current observation, action, successor) counts are sufficient
    for exact replay of every squared-loss fit in this finite experiment.
    """
    counts=sorted(set(int(n) for n in counts)); snapshots={n:[] for n in counts}
    seconds={n:0. for n in counts}
    for h in range(env.H-1):
        rng=np.random.default_rng(np.random.SeedSequence([seed,h]))
        hist=np.zeros((env.width,env.J,env.width),dtype=np.int64)
        used=0; elapsed=0.
        for n in counts:
            while used<n:
                batch=min(chunk,n-used); start=perf_counter()
                selected=rng.choice(len(covers[h]),size=batch,p=weights[h])
                xs,actions=env.rollout_batch(covers[h],selected,rng,forced_stage=h)
                index=(xs[:,h]%env.width*env.J+actions[:,h])*env.width+xs[:,h+1]%env.width
                hist+=np.bincount(index,minlength=hist.size).reshape(hist.shape)
                used+=batch; elapsed+=perf_counter()-start
            snapshots[n].append(hist.copy()); seconds[n]+=elapsed
    return {n:np.asarray(v) for n,v in snapshots.items()},seconds


class TaskView:
    """Public rewards on a common environment; reward queries reveal no decoder."""
    def __init__(self,env,task):
        self.base=env; self.task=task
        for name in ['H','S','A','B','J','p','width','nuisance_size']:
            setattr(self,name,getattr(env,name))
    def reward_matrix(self,h,x):
        bit=int(x)&1
        if self.task=='success': value=bit if h==self.H-1 else 0.
        elif self.task=='failure': value=1-bit if h==self.H-1 else 0.
        elif self.task=='action_tradeoff':
            if h<self.H-1: return .5/(self.H-1)*np.eye(self.A,self.B)
            value=.5*bit
        else: raise ValueError(self.task)
        return np.full((self.A,self.B),value,dtype=float)
    def observation_id(self,*args): return self.base.observation_id(*args)
    def evaluate_augmented_game(self):
        game=self.base.evaluate_augmented_game(); reward=np.empty_like(game.R)
        for h in range(self.H):
            for z in range(self.S):
                for k in range(self.nuisance_size):
                    reward[h,z*self.nuisance_size+k]=self.reward_matrix(h,self.observation_id(h,z,k))
        return TabularZeroSumMG(game.P,reward,game.d0,self.task)


def fit_histograms(env,decoders,histograms,tau=1e-4):
    start=perf_counter(); policies=[None]*env.H
    policies[-1]=FittedStage(env,env.H-1,decoders[0],np.zeros((env.S,env.J)))
    for h in range(env.H-2,-1,-1):
        hist=np.asarray(histograms[h]); n=int(hist.sum())
        if n<=0: raise ValueError('empty fitting buffer')
        current=h*env.width+np.arange(env.width)
        # Query only successors observed in this buffer.
        next_counts=hist.sum(axis=(0,1)); values=np.zeros(env.width)
        for y in np.flatnonzero(next_counts):
            values[y]=policies[h+1].solve((h+1)*env.width+int(y))[2]
        counts=hist.sum(axis=2); sums=np.einsum('xjy,y->xj',hist,values)
        best=None; bound=env.H-h-1; bins=max(1,int(np.ceil(bound/tau))); step=bound/bins
        for decoder in decoders:
            z=decoder(current); nz=np.zeros((env.S,env.J)); sy=np.zeros((env.S,env.J))
            np.add.at(nz,z,counts); np.add.at(sy,z,sums)
            means=np.divide(sy,nz,out=np.zeros_like(sy),where=nz>0)
            heads=np.clip(np.round(means/step)*step,0,bound)
            risk=float(np.sum(hist*(heads[z,:,None]-values[None,None,:])**2)/n)
            if best is None or risk<best[0]-1e-14: best=(risk,decoder,heads)
        policies[h]=FittedStage(env,h,best[1],best[2])
    # Include every decoder cell's local solve in learner time. Repeated
    # radix digits cover all cells without knowing the true coordinate.
    repeated_digit=sum(env.S**j for j in range(env.p))
    for h,p in enumerate(policies):
        for digit in range(env.S): p.solve(h*env.width+digit*repeated_digit)
    return policies,perf_counter()-start


def evaluate_responses(env,policies,mixtures):
    """Evaluator only: exact true dynamic responses and Bellman residuals."""
    game=env.evaluate_augmented_game()
    pi=np.zeros((env.H,game.S,env.A)); nu=np.zeros((env.H,game.S,env.B))
    q=np.zeros_like(game.R); v=np.zeros((env.H+1,game.S))
    for h in range(env.H):
        for z in range(env.S):
            for k in range(env.nuisance_size):
                s=z*env.nuisance_size+k; x=env.observation_id(h,z,k)
                pi[h,s],nu[h,s],v[h,s]=policies[h].solve(x); q[h,s]=policies[h].q(x)
    bp,upper=best_response_max(game,nu); bn,lower=best_response_min(game,pi)
    _,mu_plus=state_action_occupancy(game,bp,nu)
    _,mu_minus=state_action_occupancy(game,pi,bn)
    target=game.R.copy()
    for h in range(env.H-1): target[h]+=np.einsum('sabx,x->sab',game.P[h],v[h+1])
    error=np.abs(q-target)
    plus=np.sum(mu_plus*error,axis=(1,2,3)); minus=np.sum(mu_minus*error,axis=(1,2,3))
    delta_plus=np.max(np.einsum('hsab,hsb->hsa',q,nu),axis=2)-v[:-1]
    delta_minus=v[:-1]-np.min(np.einsum('hsa,hsab->hsb',pi,q),axis=2)
    local=float(np.sum(mu_plus.sum(axis=(2,3))*delta_plus)+np.sum(mu_minus.sum(axis=(2,3))*delta_minus))
    fitting_mse=[]
    for h in range(env.H):
        rho=np.repeat(np.asarray(mixtures[h])/env.nuisance_size,env.nuisance_size)[:,None,None]/env.J
        fitting_mse.append(float(np.sum(rho*error[h]**2)))
    gap=float(upper-lower); certificate=float(plus.sum()+minus.sum()+local)
    if gap>certificate+1e-8: raise AssertionError('backward certificate failed')
    return dict(true_gap=gap,br_plus_residual=float(plus.sum()),br_minus_residual=float(minus.sum()),
                br_residual_sum=float(plus.sum()+minus.sum()),local_residual=local,
                certificate=certificate,sampling_mse_sum=float(sum(fitting_mse)),
                plus_by_stage=plus.tolist(),minus_by_stage=minus.tolist(),sampling_mse_by_stage=fitting_mse)


def fitted_state(policies):
    return [dict(coordinate=p.decoder.coordinate,heads=p.heads.tolist()) for p in policies]


def mixture_diagnostics(population,weights):
    mixtures=[]; ratios=[]
    for stage,w in zip(population['weighted_cover_stages'],weights):
        q=np.asarray(stage['cover_occupancies'])@w; mixtures.append(q.tolist())
        if stage['stage']<len(weights)-1:
            maximum=np.asarray(stage['max_reach']); mask=maximum>1e-12
            ratios.extend((q[mask]/maximum[mask]).tolist())
    return mixtures,float(min(ratios))
