"""Unknown transition-selected entrance; learners only receive public tuples.

Root actions are M distinct public labels. Stage two has four maximizer
and two minimizer actions. No policy object stores a reach probability.
"""
from time import perf_counter
import numpy as np
from .coordinate import fit_coordinate_pe,solve_small_matrix
from .mixture_baselines import frequency_weights


class UnknownEntrySimulator:
    def __init__(self,m,p,hidden_entry,hidden_coordinate,theta,signal=.04):
        self.m,self.p=m,p
        self._entry=int(hidden_entry);self._coordinate=int(hidden_coordinate)
        self._theta=theta;self._signal=signal
        self.training_episodes=0
        if not (m>=4 and 0<=hidden_entry<m and 0<=hidden_coordinate<p and theta in [-1,1]):
            raise ValueError('invalid instance')

    def sample(self,root_actions,rng):
        """Observed stage-two tuples from full independent three-stage episodes."""
        root_actions=np.asarray(root_actions,dtype=int);n=len(root_actions)
        state=(root_actions==self._entry).astype(np.int64)
        bits=rng.integers(1 << self.p,size=n)
        bits=(bits&~(1 << self._coordinate))|(state << self._coordinate)
        x=(1 << self.p)+bits
        joint=rng.integers(8,size=n);d=(joint//2)//2;u=(joint//2)%2;b=joint%2
        success=state*(.5+self._theta*self._signal*(-1.)**d+.125*(-1.)**(u+b))
        outcome=(rng.random(n)<success).astype(float)
        self.training_episodes+=n
        return x,joint,outcome

    def evaluate(self,root_action,decoder,heads,weights):
        """Evaluator-only access, called after learning is complete."""
        nuisance=np.arange(1 << self.p)
        xs=(1 << self.p)+nuisance[((nuisance >> self._coordinate)&1)==1]
        d,u=np.divmod(np.arange(4),2)
        true=.5+self._theta*self._signal*(-1.)**d[:,None]+.125*(-1.)**(u[:,None]+np.arange(2)[None,:])
        answers={z:solve_small_matrix(heads[z].reshape(4,2)) for z in [0,1]}
        upper=[];lower=[]
        for x in xs:
            pi,nu,_=answers[decoder(int(x))]
            upper.append(float(np.max(true@nu)))
            lower.append(float(np.min(pi@true)))
        entered=float(root_action==self._entry)
        q=float(weights[self._entry])
        return dict(true_gap=float(np.mean(upper)-entered*np.mean(lower)),
                    coverage_ratio=min(q,1-q),informative_ratio=q,
                    root_correct=bool(entered),game_value=.5+self._signal)


def calibrate_unknown(sample,m,decoders,n,seed):
    """The sample callback exposes no transition, state, or evaluator fields."""
    start=perf_counter();rng=np.random.default_rng(seed)
    frequencies=np.zeros((2*len(decoders),m));rewards=np.zeros(m)
    for i in range(m):
        xs,_,outcome=sample(np.full(n,i),rng)
        rewards[i]=np.mean(outcome)
        for k,decoder in enumerate(decoders):
            frequencies[2*k:2*k+2,i]=np.bincount(decoder(xs),minlength=2)/n
    return frequencies,rewards,dict(calibration_episodes=m*n,
                                    collection_seconds=perf_counter()-start,
                                    n_per_policy=n,frequencies=frequencies.tolist(),
                                    observed_return_means=rewards.tolist())


def select_unknown_weights(frequencies,returns,method,beta=.005):
    start=perf_counter()
    if method=='return_best':
        w=np.zeros(len(returns));w[int(np.argmax(returns))]=1
    else:
        w=frequency_weights(frequencies,method,beta)
    return w,perf_counter()-start


def fit_unknown_from_observations(roots,observations,decoders,m,calibration_returns=None,tau=1e-4):
    """Uses public outcomes to select a root action and fits the 4 x 2 matrix."""
    xs,joint,y=observations
    if calibration_returns is None:
        count=np.bincount(roots,minlength=m);total=np.bincount(roots,weights=y,minlength=m)
        means=np.divide(total,count,out=np.zeros(m),where=count>0)
    else:
        means=calibration_returns
    root=int(np.argmax(means))
    decoder,heads=fit_coordinate_pe(xs,joint,y,decoders,8,1,tau)
    # Charge both local solves to training, before any evaluator is called.
    for z in [0,1]:solve_small_matrix(heads[z].reshape(4,2))
    return root,decoder,heads
