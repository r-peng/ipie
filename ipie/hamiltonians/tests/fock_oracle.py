"""Fock-space oracle for the LAFQMC decomposition tests (FB1, FB2).

Fock: the operators E^s_pq = c+_ps c_qs on the determinants of a sector (spin orbital
2p+s, the bitstring convention of ipie.hamiltonians.bitstring_utils); channels built from
density operators I + d rho_x, independently of SumOfRotationBase.rotation_matrix.
"""
import itertools

import numpy as np

from ipie.hamiltonians.bitstring_utils import string_act
from ipie.hamiltonians.sor_base import ONE_BODY, KAPPA
from ipie.qmc.tests.lafqmc_golden import golden


class Fock:
    """E^s_pq = c+_ps c_qs on the determinants of a sector (spin orbital 2p+s)."""

    def __init__(self,M,nelec,sector=True):
        self.M = M
        self.basis = golden.configs(M,nelec,sector=sector)
        D = len(self.basis)
        index = {cf:i for i,cf in enumerate(self.basis)}
        self.E = np.zeros((2,M,M,D,D))
        for s,p,q in itertools.product((0,1),range(M),range(M)):
            for j,cf in enumerate(self.basis):
                cf2,sign = string_act(cf,[(2*p+s,'cre'),(2*q+s,'des')])
                if cf2 is not None:
                    self.E[s,p,q,index[cf2],j] += sign
        self.I = np.eye(D)

    def one_body(self,A,spins=(0,1)):
        return sum(np.einsum('pq,pqij->ij',A,self.E[s]) for s in spins)

    def density(self,x,s):
        return np.einsum('p,q,pqij->ij',x,x,self.E[s])

    def H_cholesky(self,h,chol):
        H = self.one_body(h-.5*np.einsum('gpr,grq->pq',chol,chol))
        for L in chol:
            QL = self.one_body(L)
            H += .5*QL@QL
        return H

    def H_hubbard(self,h,U):
        H = self.one_body(h)
        for i in range(self.M):
            H += U*self.E[0,i,i]@self.E[1,i,i]
        return H

    def channel(self,ham,ix):
        X = ham.basis_host[ham.bix[ix]]
        (s0,s1),(m0,m1),(d0,d1) = ham.spin[ix],ham.mode[ix],ham.d[ix]
        r0 = self.density(X[:,m0],s0)
        if ham.kind[ix]==ONE_BODY:
            return self.I+d0*r0
        if ham.kind[ix]==KAPPA:
            return (self.I+d0*r0)@(self.I-d0*r0)
        return (self.I+d0*r0)@(self.I+d1*self.density(X[:,m1],s1))

    def G(self,ham,rows=None):
        rows = range(ham.nterms) if rows is None else rows
        return sum(ham.a_raw[ix]*self.channel(ham,ix) for ix in rows)

def assert_exact(ham,F,H,tol=1e-10):
    X = F.G(ham)+H
    lam = np.trace(X)/X.shape[0]
    assert np.linalg.norm(X-lam*F.I)<=tol*np.linalg.norm(X),'sum a_i U_i is not Lambda - H'
    assert abs(lam-ham.Lambda)<=tol*max(1.,abs(lam)),f'Lambda {ham.Lambda} vs measured {lam}'

def problem(M,r,seed,scale=0.2):
    rng = np.random.RandomState(seed)
    L = rng.rand(r,M,M)*2-1
    L = (L+L.transpose(0,2,1))*.5*scale
    h = rng.rand(M,M)*2-1
    return .5*(h+h.T),L

def random_shift(r,seed,split):
    rng = np.random.RandomState(seed)
    return rng.uniform(-.1,.1,(r,2) if split else r)

def dropped_rows(full,kept):
    from collections import Counter
    def keys(ham):
        d = np.where(np.isnan(ham.d),-99.,ham.d)
        return [(int(ham.kind[i]),int(ham.bix[i]),*map(int,ham.spin[i]),*map(int,ham.mode[i]),*map(float,d[i]))
                for i in range(ham.nterms)]
    count = Counter(keys(kept))
    rows = []
    for i,k in enumerate(keys(full)):
        if count[k]>0:
            count[k] -= 1
        else:
            rows.append(i)
    assert sum(count.values())==0,'the truncated table has channels the full one lacks'
    return rows

# Format-4 files (tau2 roadmap steps 15-17, ported in FB9): 'per_factor' stores one tau2 per factor,
# 'unit' is saved at unit scale and needs a tau2 at load; file_options gives the load options.
PER_FACTOR_TAU2 = (0.03,0.05,0.08)
UNIT_MAX_AMPLITUDE = 0.5

def file_options(name):
    """The extra QCSOR.from_file options a file of optimized_files needs (the unit-scale one: max_amplitude)."""
    return {'max_amplitude':UNIT_MAX_AMPLITUDE} if name=='unit' else {}

def optimized_files(base):
    """Small optimized files (3 L-BFGS iterations): hybrid (2,1) split and unshifted, ab_only (1,1)
    and aa_only (2,0) tied, and two format-4 files with a tied shift on hybrid (2,1): 'per_factor'
    (tau2 = PER_FACTOR_TAU2) and 'unit' (unit scale, loaded with file_options('unit')); plus the FB0
    golden file ('tied', format 3). name -> (path, nelec, h, chol)."""
    import os
    import numpy as np
    from ipie.hamiltonians.sor_base import QCSOR
    out = {}
    for name,nelec,mode,seed,dt2 in [('split',(2,1),'split',21,0.05),('unshifted',(2,1),False,22,0.05),
                                     ('ab_only',(1,1),'tied',23,0.05),('aa_only',(2,0),'tied',24,0.05),
                                     ('per_factor',(2,1),'tied',25,np.array(PER_FACTOR_TAU2)),
                                     ('unit',(2,1),'tied',26,None)]:
        h,chol = problem(4,3,seed)
        path = os.path.join(str(base),f'{name}.h5')
        QCSOR.optimize_from_cholesky(h,chol,nelec,0.1,dt2,source=path,seed=0,maxiter=3,verbosity=0,
                                     optimize_cholesky_shift=mode,overwrite=True)
        out[name] = (path,nelec,h,chol)
    inputs = golden.case_inputs('file_hybrid_21')
    out['tied'] = (os.path.join(golden.HERE,golden.OPT_FILE),(2,1),inputs['h1e'],inputs['chol'])
    return out
