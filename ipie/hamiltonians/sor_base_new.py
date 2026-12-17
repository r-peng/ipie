"""LAFQMC Hamiltonian decompositions as flat channel tables (Cholesky and Hubbard).

Lambda I - H = sum_i a_i U_i on the (N_up, N_down) sector, with a_i > 0 and each
U_i a product of one or two density exponentials I + d rho_hat in an orthonormal
mode basis (note "LAFQMC", section 1.1). A decomposition is built once by
QCSOR.from_cholesky, QCSOR.from_file or HubbardSOR.from_hubbard and is then
fixed. from_file reads optimize_cholesky files of format 2, 3 and 4; format 4 stores tau2 per
factor and may be at unit scale, and the two-body scale is then chosen at load with tau2= or
max_amplitude= (suggest_tau2 reports that choice without loading; tau2 roadmap steps 15-17,
ported in force-bias roadmap FB9). ham.tau2 holds the (r,) two-body scale of the loaded table.
Its channels are flat arrays in one global order:

  kind[i]     ONE_BODY, SAME_SPIN, OPPOSITE_SPIN or KAPPA (KIND_NAMES)
  bix[i]      index into basis (nb, M, M): Cholesky factor eigenvectors first
              (bix 0..r-1, or the identity for Hubbard), then the one-body
              eigenbases (one shared, or one per spin)
  spin[i]     (s0, s1); s1 = -1 for single-mode channels
  mode[i]     (m0, m1); m1 = -1 for single-mode channels
  d[i]        (d0, d1); d1 = nan for single-mode channels
  a_raw[i]    weight; a = a_raw/denom, denom = sum(a_raw)
  coupling[i] the channel's coefficient in H: -a d (one-body), -a d0 d1 (pairs),
              a d^2 (kappa)

The channel's single-particle map (rotation_matrix): one-body I + d x x^T on its
spin; a pair (I + d0 x0 x0^T)(I + d1 x1 x1^T), on one spin (SAME_SPIN) or with
leg 0 up and leg 1 down (OPPOSITE_SPIN); a KAPPA channel U(d)U(-d) = I - d^2 x x^T
(note eq. 12 at rho_bar = 0: it carries 1/2 lambda^2 rho_hat^2 of a same-spin
diagonal term, D1 of the force-bias roadmap).

Order. Channels are grouped by key (bix, spins) in the order the keys first
appear, then in insertion order: the order the SizeGroup/parse_decomposition
code of f0eda69 produced, so walks with force bias off reproduce it.

Energy integrals. h1 = h - 1/2 sum_g L_g^2 and v0 = 1/2 sum_g L_g^2 (per spin) and
the factor integrals W_g = ell_g ell_g^T are always the physical, unshifted ones;
E0 is a constant added to local energies (e.g. the nuclear repulsion).

Constants. On the sector, sum_i a_raw_i U_i = Lambda - (H - E0) with
Lambda = denom + sum_s mu_s N_s + E_c (mu: the one-body shift; E_c: the
Cholesky-shift constant). With a Cholesky shift mu_gs (tied: mu_g for both
spins), the channels use lambda_gas = ell_ga - mu_gs and the one-body matrix
    h_s = h + sum_g (m_g - mu_gs) L_g,      m_g = sum_s N_s mu_gs,
    E_c = 1/2 sum_g (sum_s N_s mu_gs^2 - m_g^2)
(tied: h + (N-1) sum_g mu_g L_g and E_c = -1/2 N(N-1) sum_g mu_g^2).
With diagonal='fold' the same-spin diagonal terms 1/2 lambda^2 rho_hat^2 = 1/2
lambda^2 rho_hat are folded into h_s (as before); with diagonal='kappa' they are
KAPPA channels and the one-body channels use h_eff,s = h_s - 1/2 sum_kept lambda^2 x x^T.

The walkers (FB4, ipie.walkers.lafqmc_uhf_walkers) read the tables directly; basis_kind
labels each basis ('factor', 'hubbard' or 'one_body').
"""
from dataclasses import dataclass
import os
import json
import math

import numpy as np
from ipie.utils.backend import arraylib as xp
from ipie.utils.backend import to_host
# ipie.utils.linalg, h5py and the optimize_cholesky package are imported inside the
# functions that need them. Optimized decompositions are written by
# ipie.hamiltonians.optimize_cholesky.io.save_decomposition and read by QCSOR.from_file.

ONE_BODY, SAME_SPIN, OPPOSITE_SPIN, KAPPA = 0, 1, 2, 3
KIND_NAMES = ('one_body','same_spin','opposite_spin','kappa')
DECOMP_TYPES = ('all','ab_only','aa_only')
_POLICY_ALIASES = {'auto':'auto','all':'all','hybrid':'all','ab_only':'ab_only','aa_only':'aa_only'}

def decomp_type_for(nelec):
    """The policy the old drivers chose: aa_only for (N>1, 0), ab_only for (1,1), else all."""
    na,nb = nelec
    if na>1 and nb==0:
        return 'aa_only'
    if na==1 and nb==1:
        return 'ab_only'
    return 'all'

def _check_sector(policy,nelec):
    """hybrid is exact on every (N_up,N_down) sector; ab_only only on (1,1);
    aa_only only on sectors with N_down=0."""
    if policy=='ab_only' and tuple(nelec)!=(1,1):
        raise ValueError(f'ab_only decompositions are exact only for nelec=(1,1), not {tuple(nelec)}')
    if policy=='aa_only' and nelec[1]!=0:
        raise ValueError(f'aa_only decompositions are exact only for N_down=0, not {tuple(nelec)}')

def _resolve_policy(policy,nelec):
    if policy not in _POLICY_ALIASES:
        raise ValueError(f'policy must be one of {sorted(_POLICY_ALIASES)}, not {policy!r}')
    policy = _POLICY_ALIASES[policy]
    if policy=='auto':
        return 'all' if nelec is None else decomp_type_for(nelec)
    if policy!='all' and nelec is None:
        raise ValueError(f'policy {policy!r} is exact on one sector only and needs nelec')
    return policy

def _nelec(nelec):
    if nelec is None:
        return None
    nelec = tuple(int(x) for x in nelec)
    if len(nelec)!=2 or min(nelec)<0:
        raise ValueError(f'nelec must be (N_up, N_down), not {nelec}')
    return nelec

def _symmetric(A,name,shape=None):
    A = np.array(A,dtype=np.float64)
    if shape is not None and A.shape!=shape:
        raise ValueError(f'{name} must have shape {shape}, not {A.shape}')
    if not np.all(np.isfinite(A)):
        raise ValueError(f'{name} must be finite')
    scale = max(1.,float(np.max(np.abs(A)))) if A.size else 1.
    if np.max(np.abs(A-np.swapaxes(A,-1,-2)),initial=0.)>1e-10*scale:
        raise ValueError(f'{name} must be symmetric')
    return A

def _positive(value,name):
    value = float(value)
    if not np.isfinite(value) or value<=0.:
        raise ValueError(f'{name} must be finite and positive, not {value}')
    return value

def _per_factor(value,r,name):
    arr = np.atleast_1d(np.asarray(value,dtype=np.float64))
    if arr.size==1:
        arr = np.full(r,float(arr[0]))
    if arr.shape!=(r,) or not np.all(np.isfinite(arr)) or np.any(arr<=0.):
        raise ValueError(f'{name} must be a positive scalar or an array of {r} positive values')
    return arr

def _keep(values,thresh,drop_zero=False):
    """Legacy truncation: keep |value| >= thresh; thresh None keeps everything
    (except exact zeros when drop_zero, where a weight would vanish)."""
    values = np.abs(np.asarray(values))
    if thresh is None:
        return values!=0. if drop_zero else np.ones(values.shape,dtype=bool)
    keep = values>=thresh
    return keep&(values!=0.) if drop_zero else keep

def _thresh_value(t,name):
    if t is None:
        return None
    t = float(t)
    if not np.isfinite(t) or t<0.:
        raise ValueError(f'{name} must be nonnegative or None')
    return t

def _thresh_pair(thresh):
    """(one-body, two-body) truncation thresholds from thresh: a number or None (the same
    for both), or a pair (thresh_one_body, thresh_two_body) of numbers or None.
    None keeps every channel of that part. KAPPA channels follow the two-body value."""
    if thresh is None or np.ndim(thresh)==0:
        t = _thresh_value(thresh,'thresh')
        return t,t
    if len(thresh)!=2:
        raise ValueError('thresh must be a number, None, or a pair (one_body, two_body)')
    return _thresh_value(thresh[0],'thresh (one-body)'),_thresh_value(thresh[1],'thresh (two-body)')

def _pair_coefficients(g,inv_sqrt_tau,uniform):
    """The f0eda69 _get_coeffs, vectorized: (coeff, dp, dq) with coeff*dp*dq = -g.

    coefficient: weight a^2 per pair (a = 1/sqrt(tau)), |dp| = |dq| = sqrt(|g| tau);
    amplitude: weight |g| a^2, |dp| = |dq| = sqrt(tau). dp < 0; dq has the sign of g.
    """
    g = np.asarray(g,dtype=np.float64)
    sqrt_g = np.sqrt(np.fabs(g))
    ep = sqrt_g
    eq = np.where(g>0.,sqrt_g,-sqrt_g)
    if uniform=='coefficient':
        ap = np.full(g.shape,inv_sqrt_tau)
        aq = ap
    else:
        ap = np.fabs(ep)*inv_sqrt_tau
        aq = np.fabs(eq)*inv_sqrt_tau
    return ap*aq,-ep/ap,eq/aq

class _TermTable:
    """Channels grouped by key (bix, spins) in order of first appearance, then in
    insertion order (the order SizeGroup.add_term + parse_decomposition produced)."""

    def __init__(self):
        self._groups = {}
        self.max_dropped = 0.     # largest |coupling| of a two-body or KAPPA source that truncation dropped

    def note_dropped(self,values):
        values = np.abs(np.asarray(values,dtype=np.float64)).reshape(-1)
        if values.size:
            self.max_dropped = max(self.max_dropped,float(values.max()))

    def add(self,kind,bix,spins,modes,d,a):
        a = np.asarray(a,dtype=np.float64).reshape(-1)
        if a.size==0:
            return
        k = len(spins)
        modes = np.asarray(modes,dtype=np.int64).reshape(a.size,k)
        d = np.asarray(d,dtype=np.float64).reshape(a.size,k)
        key = (int(bix),tuple(int(s) for s in spins))
        self._groups.setdefault(key,[]).append((int(kind),modes,d,a))

    def arrays(self):
        kind,bix,spin,mode,d,a,key_id,keys = [],[],[],[],[],[],[],[]
        for kid,(key,blocks) in enumerate(self._groups.items()):
            keys.append(key)
            for kd,m,dd,aa in blocks:
                n = aa.size
                kind.append(np.full(n,kd,dtype=np.int64))
                bix.append(np.full(n,key[0],dtype=np.int64))
                sp = np.full((n,2),-1,dtype=np.int64)
                sp[:,:len(key[1])] = key[1]
                spin.append(sp)
                mm = np.full((n,2),-1,dtype=np.int64)
                mm[:,:m.shape[1]] = m
                mode.append(mm)
                ddd = np.full((n,2),np.nan)
                ddd[:,:dd.shape[1]] = dd
                d.append(ddd)
                a.append(aa)
                key_id.append(np.full(n,kid,dtype=np.int64))
        def cat(chunks,shape,dtype):
            return np.concatenate(chunks) if chunks else np.zeros(shape,dtype=dtype)
        return {'kind':cat(kind,(0,),np.int64),'bix':cat(bix,(0,),np.int64),'spin':cat(spin,(0,2),np.int64),
                'mode':cat(mode,(0,2),np.int64),'d':cat(d,(0,2),np.float64),'a_raw':cat(a,(0,),np.float64),
                'key_id':cat(key_id,(0,),np.int64),'keys':keys,'max_dropped':self.max_dropped}

def _two_branch(table,bix,spins,modes,g,inv_sqrt_tau,uniform):
    """A two-branch source per row of modes: weight coeff/2 each, amplitudes +-(dp, dq)."""
    coeff,dp,dq = _pair_coefficients(g,inv_sqrt_tau,uniform)
    n = coeff.size
    d = np.empty((2*n,2))
    d[0::2,0],d[0::2,1] = dp,dq
    d[1::2,0],d[1::2,1] = -dp,-dq
    kind = OPPOSITE_SPIN if spins[0]!=spins[1] else SAME_SPIN
    table.add(kind,bix,spins,np.repeat(np.asarray(modes).reshape(n,2),2,axis=0),d,np.repeat(coeff/2.,2))

def _check_amplitudes(d,what,limit=1.):
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    if d.size and np.max(np.abs(d))>=limit:
        raise ValueError(f'{what}: largest |d| = {np.max(np.abs(d)):.6g} >= {limit}; reduce the time step')

def _one_body_channels(table,h_eff,mu,tau1,spins,uniform,thresh,bix0,bases,eps_minus_mu):
    """Eigenbases of h_eff[s] (one shared basis if the spins agree) and their channels
    d = -(eps - mu_s) tau1, weight 1/tau1 (coefficient) or |eps - mu_s|/tau1 (amplitude)."""
    shared = len(spins)==1 or (np.array_equal(h_eff[spins[0]],h_eff[spins[1]]) and mu[spins[0]]==mu[spins[1]])
    if shared:
        eps,X = np.linalg.eigh(h_eff[spins[0]])
        bases.append(X)
        eps_minus_mu.append(eps-mu[spins[0]])
        bix = {s:bix0 for s in spins}
        spectra = {s:(eps,X) for s in spins}
    else:
        bix,spectra = {},{}
        for i,s in enumerate(spins):
            eps,X = np.linalg.eigh(h_eff[s])
            bases.append(X)
            eps_minus_mu.append(eps-mu[s])
            bix[s] = bix0+i
            spectra[s] = (eps,X)
    for s in spins:
        e = spectra[s][0]-mu[s]
        keep = _keep(e,thresh,drop_zero=(uniform=='amplitude'))
        e = e[keep]
        if uniform=='coefficient':
            a = np.full(e.size,1./tau1)
        else:
            a = np.fabs(e/tau1)
        d = -e/a
        _check_amplitudes(d,f'one-body channels of spin {s}')
        table.add(ONE_BODY,bix[s],(s,),np.flatnonzero(keep).reshape(-1,1),d.reshape(-1,1),a)
    return bix

def _read_decomposition_file(path):
    """Read and check a file written by optimize_cholesky.io.save_decomposition (format version 2, 3 or 4).

    Version 2 files have no Cholesky shift and one (n,n) h1_X; it is returned
    as (k,n,n) like version 3. chol_lam (the shifted channel eigenvalues) is
    None without a shift. tau2 is returned per factor, (r,): version 4 stores
    it as a dataset, versions 2 and 3 as one attribute. amplitude_scale is
    'physical', or 'unit' for a file saved from a unit-scale run (tau2 = 1).
    """
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("Reading optimized decompositions requires h5py; install it with "
                          "'pip install h5py'") from exc
    from ipie.hamiltonians.optimize_cholesky.io import (FORMAT,READABLE_VERSIONS,POLICY_TO_DECOMP_TYPE,
                                                        AMPLITUDE_SCALES)
    names = ('h1','v0','chol_X','chol_ell','h1_X','h1_eps','a','p1','d1','p2','d2','keys')
    with h5py.File(path,'r') as f:
        fmt,version = f.attrs.get('format'),int(f.attrs.get('format_version',-1))
        if fmt!=FORMAT or version not in READABLE_VERSIONS:
            raise ValueError(f'{path} is not a {FORMAT} file of format_version {READABLE_VERSIONS} '
                             f'(found format={fmt!r}, version={version}); save it with '
                             'optimize_cholesky.io.save_decomposition')
        A = f.attrs
        data = {name:f[name][()] for name in names}
        if version>=4:
            scale = str(A['amplitude_scale'])
            if scale not in AMPLITUDE_SCALES:
                raise ValueError(f'{path}: amplitude_scale {scale!r} is not supported by this reader '
                                 f'(supported: {AMPLITUDE_SCALES})')
            data['tau2'] = np.array(f['tau2'][()],dtype=np.float64)
        else:
            scale = 'physical'
            data['tau2'] = np.full(int(A['nchol']),float(A['tau2']))
        data['amplitude_scale'] = scale
        data['amplitude_bound'] = float(A['amplitude_bound'])
        uniform_tau2 = data['tau2'].size>0 and bool(np.all(data['tau2']==data['tau2'][0]))
        shifted = version>=3 and bool(A['has_cholesky_shift'])
        data['chol_lam'] = f['chol_lam'][()] if shifted else None
        data['cholesky_shift'] = np.array(A['cholesky_shift'],dtype=np.float64) if shifted else None
        data['cholesky_energy'] = float(A['cholesky_energy']) if version>=3 else 0.
        p = f['provenance']
        data['policy'] = str(A['policy'])
        data['decomp_type'] = str(A['decomp_type'])
        data['nelec'] = tuple(int(x) for x in A['nelec']) if bool(A['has_nelec']) else None
        data['nbasis'],data['nchol'] = int(A['nbasis']),int(A['nchol'])
        data['mu'] = np.array(A['mu'],dtype=np.float64)
        data['denom'] = float(A['denom'])
        data['lambda_electronic'] = float(A['lambda_electronic'])
        data['dropped_identity'] = int(A['dropped_identity'])
        data['metadata'] = {
            'path':os.fspath(path),'format':FORMAT,'format_version':version,'created':str(A['created']),
            'policy':data['policy'],'nelec':data['nelec'],'mu':tuple(float(x) for x in data['mu']),
            'tau1':float(A['tau1']),
            'tau2':float(data['tau2'][0]) if uniform_tau2 else data['tau2'].tolist(),
            'partition':str(A['partition']),'amplitude_scale':scale,
            'amplitude_bound':float(A['amplitude_bound']),'denom':data['denom'],
            'denom_all':float(A['denom_all']),'lambda_electronic':data['lambda_electronic'],
            'drop_identity':bool(A['drop_identity']),'dropped_identity':data['dropped_identity'],
            'cholesky_shift':None if data['cholesky_shift'] is None else data['cholesky_shift'].tolist(),
            'cholesky_energy':data['cholesky_energy'],
            'provenance':json.loads(str(p.attrs['record'])),'user':json.loads(str(p.attrs['user_metadata'])),
        }

    n,r = data['nbasis'],data['nchol']
    keys,T,T1 = data['keys'],data['a'].shape[0],data['p1'].shape[0]
    k = data['h1_eps'].shape[0] if data['h1_eps'].ndim==2 else -1
    if version==2 and data['h1_X'].ndim==2 and k>=0:
        data['h1_X'] = np.repeat(data['h1_X'][None],k,axis=0)
    def require(condition,message):
        if not condition:
            raise ValueError(f'{path}: {message}')
    require(data['policy'] in POLICY_TO_DECOMP_TYPE and data['decomp_type']==POLICY_TO_DECOMP_TYPE[data['policy']],
            'inconsistent policy/decomp_type')
    require(data['chol_X'].shape==(r,n,n) and data['chol_ell'].shape==(r,n),'invalid factor arrays')
    require(k>=0 and data['h1_X'].shape==(k,n,n) and data['h1_eps'].shape==(k,n),'invalid h1 basis arrays')
    require(data['h1'].shape==(n,n) and data['v0'].shape==(2,n,n),'invalid h1/v0 arrays')
    require(data['tau2'].shape==(r,) and np.all(np.isfinite(data['tau2'])&(data['tau2']>0)),
            'tau2 must be positive and finite, one value per factor')
    if data['cholesky_shift'] is not None:
        require(data['cholesky_shift'].shape==(r,2) and data['chol_lam'].shape==(2,r,n),
                'invalid Cholesky shift arrays')
        require(data['nelec'] is not None,'a Cholesky shift needs the stored particle numbers')
    require(data['a'].ndim==1 and data['d1'].shape==(T1,) and data['p2'].shape==data['d2'].shape==(T-T1,2),
            'invalid term arrays')
    require(keys.ndim==2 and keys.shape[1]==5,'invalid key table')
    if keys.shape[0]==0:
        require(T==0,'terms without keys')
    else:
        require(keys[0,3]==0 and keys[-1,4]==T and np.all(keys[1:,3]==keys[:-1,4])
                and np.all(keys[:,4]>=keys[:,3]),'key ranges must be contiguous and ordered')
        one = keys[:,2]<0
        n_one = int(np.count_nonzero(one))
        require(np.all(one[:n_one]) and (keys[n_one-1,4]==T1 if n_one else T1==0),
                'one-body keys must come first and cover [0,T1)')
        require(np.all((keys[one,0]>=r)&(keys[one,0]<r+k)) and np.all((keys[~one,0]>=0)&(keys[~one,0]<r)),
                'key basis index out of range')
        require(np.all(np.isin(keys[one,1],(0,1))) and
                all(tuple(sp) in ((0,0),(1,1),(0,1)) for sp in keys[~one,1:3].tolist()),'invalid key spins')
        require(len({tuple(row[:3]) for row in keys.tolist()})==keys.shape[0],'duplicate keys')
    require(np.all((data['p1']>=0)&(data['p1']<n)) and np.all((data['p2']>=0)&(data['p2']<n)),
            'term modes out of range')
    require(np.all(np.isfinite(data['a'])&(data['a']>0)),'weights must be finite and positive')
    return data

def _two_body_factors(keys):
    """Factor index bix of every two-body term, in file order (two-body keys follow the one-body ones)."""
    two = keys[:,2]>=0
    return np.repeat(keys[two,0],keys[two,4]-keys[two,3])


def _truncation_mask(data,thresh1,thresh2):
    """from_file's truncation rule: (keep (T,) or None, largest dropped |eps-mu|, largest dropped |W|).

    It does not depend on tau2: one-body terms are compared by |eps_k - mu_s| with thresh1,
    two-body channels by |ell_a ell_b|, or with a Cholesky shift by their own
    |lambda_a,s lambda_b,s'|, with thresh2. A None threshold keeps every term of its part;
    both None keeps everything (keep is None).
    """
    if thresh1 is None and thresh2 is None:
        return None,0.,0.
    keys,p1,p2 = data['keys'],data['p1'],data['p2']
    T1,T,r = p1.shape[0],data['a'].shape[0],data['nchol']
    one = keys[:,2]<0
    counts = keys[:,4]-keys[:,3]
    keep = np.ones(T,dtype=bool)
    max_eps = max_W = 0.
    if T1>0 and thresh1 is not None:
        bix1 = np.repeat(keys[one,0],counts[one])
        value1 = np.abs(data['h1_eps'][bix1-r,p1])
        keep[:T1] = value1>=thresh1
        if not keep[:T1].all():
            max_eps = float(value1[~keep[:T1]].max())
    if T>T1 and thresh2 is not None:
        bix2 = np.repeat(keys[~one,0],counts[~one])
        if data['chol_lam'] is None:
            ell = data['chol_ell']
            value2 = np.abs(ell[bix2,p2[:,0]]*ell[bix2,p2[:,1]])
        else:
            # Shifted channels: lambda of each leg's own spin (leg 0 is up for (0,1) keys).
            lam = data['chol_lam']
            s0,s1 = np.repeat(keys[~one,1],counts[~one]),np.repeat(keys[~one,2],counts[~one])
            value2 = np.abs(lam[s0,bix2,p2[:,0]]*lam[s1,bix2,p2[:,1]])
        keep[T1:] = value2>=thresh2
        if not keep[T1:].all():
            max_W = float(value2[~keep[T1:]].max())
    return keep,max_eps,max_W


def _factor_kicks(data,keep=None):
    """M_g, the largest unit-scale kick |d|/sqrt(tau2_g) among factor g's kept two-body terms: (r,), 0 for none."""
    T1 = data['p1'].shape[0]
    bix2,d2 = _two_body_factors(data['keys']),np.abs(data['d2'])
    if keep is not None:
        bix2,d2 = bix2[keep[T1:]],d2[keep[T1:]]
    kicks = np.zeros(data['nchol'])
    if d2.size:
        np.maximum.at(kicks,bix2,d2.max(axis=1)/np.sqrt(data['tau2'][bix2]))
    return kicks


def _factor_bands(data):
    """B_g, the largest |lambda| of each rotated factor over the spins its channels use, (r,).

    chol_lam with a Cholesky shift (spin up only for aa_only), else chol_ell.
    Reported for comparison: B_g sets the kick at t=0 under the band rule.
    """
    lam = data['chol_lam']
    if lam is None:
        return np.max(np.abs(data['chol_ell']),axis=1)
    spins = [0] if data['policy']=='aa_only' else [0,1]
    return np.max(np.abs(lam[spins]),axis=(0,2))


def _max_amplitude_value(max_amplitude,bound=1.):
    from ipie.hamiltonians.optimize_cholesky.channels import positive_scale
    c = positive_scale(max_amplitude,'max_amplitude')
    if not c<bound:
        raise ValueError(f'max_amplitude must lie in (0, {bound}): it is the largest two-body |d| after loading')
    return c


def _kick_tau2(kicks,max_amplitude,per_factor):
    """tau2 from the largest kicks: max_amplitude^2/M_g^2 per factor, or one value max_amplitude^2/max(M)^2.

    A factor without a nonzero kick (no kept two-body terms, or only identity
    channels) gets the largest tau2 of the others, so the smallest weights.
    None when no factor has a nonzero kick (nothing to scale).
    """
    live = kicks>0
    if not np.any(live):
        return None
    c2 = max_amplitude*max_amplitude
    if not per_factor:
        return np.full(kicks.shape,c2/float(np.max(kicks))**2)
    tau2 = np.empty(kicks.shape)
    tau2[live] = c2/(kicks[live]*kicks[live])
    tau2[~live] = np.max(tau2[live])
    return tau2


@dataclass(frozen=True)
class Tau2Suggestion:
    """suggest_tau2's report for one file, at one max_amplitude.

    tau2            (r,) suggested values, one per rotated factor
    max_kick        (r,) M_g: the largest unit-scale kick |d|/sqrt(tau2) among factor
                    g's kept two-body terms (0 for none); tau2 = c^2/M_g^2
    band            (r,) B_g: the largest |lambda| of factor g (the rule at t=0)
    two_body_weight sum of the kept two-body weights at tau2 (their part of Lambda)
    one_body_weight sum of the kept one-body weights (tau2 does not change it)
    stored_tau2     (r,) the file's tau2 (ones for a unit-scale file)
    thresh          (one-body, two-body) truncation thresholds used (tau2 depends only on
                    the two-body one)
    """
    tau2: np.ndarray
    max_kick: np.ndarray
    band: np.ndarray
    two_body_weight: float
    one_body_weight: float
    stored_tau2: np.ndarray
    max_amplitude: float
    per_factor: bool
    thresh: object
    amplitude_scale: str


def _suggestion(data,max_amplitude,per_factor,thresh,keep=None):
    thresh = _thresh_pair(thresh)
    if keep is None:
        keep = _truncation_mask(data,*thresh)[0]
    kicks = _factor_kicks(data,keep)
    tau2 = _kick_tau2(kicks,max_amplitude,per_factor)
    stored = data['tau2']
    if tau2 is None:
        tau2 = stored.copy()
    T1 = data['p1'].shape[0]
    a = data['a']
    kept = np.ones(a.shape[0],dtype=bool) if keep is None else keep
    bix2 = _two_body_factors(data['keys'])
    two = a[T1:]*stored[bix2]/tau2[bix2]
    return Tau2Suggestion(tau2,kicks,_factor_bands(data),math.fsum(two[kept[T1:]]),math.fsum(a[:T1][kept[:T1]]),
                          stored.copy(),float(max_amplitude),bool(per_factor),thresh,data['amplitude_scale'])


def suggest_tau2(path,max_amplitude,*,per_factor=True,thresh=1e-6):
    """Suggest the two-body scale tau2 for loading a decomposition file, without loading it.

    tau2_g = max_amplitude^2/M_g^2, with M_g the largest unit-scale kick
    (|d|/sqrt(stored tau2_g)) among factor g's two-body terms that survive the
    truncation thresh (QCSOR.from_file's rule), so the largest |d| of every
    factor is exactly max_amplitude after loading. per_factor=False uses one
    tau2 = max_amplitude^2/max_g(M_g)^2 for every factor. max_amplitude must
    lie in (0, 1); it has no default. thresh as in QCSOR.from_file (a number or None for
    both parts, or a pair (one_body, two_body)); only its two-body value changes tau2.
    Works for unit-scale and physical files;
    QCSOR.from_file(path, max_amplitude=...) applies the same suggestion.
    Returns a Tau2Suggestion (tau2, max_kick, band, two_body_weight, ...).
    """
    c = _max_amplitude_value(max_amplitude)
    if not isinstance(per_factor,(bool,np.bool_)):
        raise TypeError('per_factor must be True or False')
    data = _read_decomposition_file(path)
    return _suggestion(data,_max_amplitude_value(c,data['amplitude_bound']),per_factor,thresh)


def compute_cholesky_shift(chol):
    # computes cholesky shifts as medians of bands
    ell = np.linalg.eigvalsh(chol)                          # (r, n)
    c = np.median(ell, axis=1)
    c[np.abs(c) < 1e-10*np.abs(ell).max()] = 0.0            # medians that are only roundoff
    return ell,c

def compute_h1e_shift(h1e,eri,chol,nelec,dt1,dt2):
    from ipie.hamiltonians.optimize_cholesky.problem import prepare_problem, build_gauge_state
    from ipie.hamiltonians.optimize_cholesky.channels import build_fixed_decomposition
    from ipie.hamiltonians.optimize_cholesky.shift import optimal_shift
    problem = prepare_problem(h1e, eri, chol, nelec=nelec)      # bare h; nelec=None for decomp_type='all'
    dec = build_fixed_decomposition(problem, build_gauge_state(problem.data), dt1, dt2, 0.0)
    mu = optimal_shift(dec, loss_kind="weighted")                # (mu_up, mu_down)
    return mu

def compute_total_commutativity(ham):
    Us = [ham.get_rotation_matrix(ix) for ix in range(ham.nterms)]
    comm2 = 0.0
    weighted_comm2 = 0.0
    weight = 0.0
    for i in range(ham.nterms):
        for j in range(i + 1, ham.nterms):
            pair_comm2 = 0.0
            for Uis, Ujs in zip(Us[i], Us[j]):
                # If None means identity/no action in this spin block,
                # the commutator contribution from this block is zero.
                if Uis is None or Ujs is None:
                    continue
                Cij = np.dot(Uis,Ujs)-np.dot(Ujs,Uis)
                pair_comm2 += np.linalg.norm(Cij, 'fro')**2
            wij = ham.a[i] * ham.a[j]
            comm2 += pair_comm2
            weighted_comm2 += wij * pair_comm2
            weight += wij
    print('comm2=',comm2)
    print('weighted_comm2=',weighted_comm2*ham.asum**2)
    #print('weight=',weight)
    #print('weighted_comm2/weight=',weighted_comm2/weight)

class SumOfRotationBase:
    """A fixed LAFQMC decomposition: flat channel tables plus the energy integrals.

    Built by QCSOR.from_cholesky, QCSOR.from_file or HubbardSOR.from_hubbard. See the
    module docstring for the table layout and the constants.
    """

    def __init__(self,nbasis,*,table,basis,basis_kind,eps_minus_mu,h1,v0,h_sigma,h_eff,mu,
                 nelec,decomp_type,tau1,tau2,thresh,E0=0.,diagonal='fold',chol_ell=None,chol_lam=None,
                 cholesky_shift=None,cholesky_energy=0.,U=None,iprint=0):
        self.nbasis = int(nbasis)
        self.nelec = nelec
        self.decomp_type = decomp_type
        self.thresh = thresh
        self.tau1 = float(tau1)
        self.tau2 = np.atleast_1d(np.asarray(tau2,dtype=np.float64))
        self.diagonal = diagonal
        self.E0 = float(E0)
        self.mu = np.array(mu,dtype=np.float64)
        self.cholesky_shift = None if cholesky_shift is None else np.array(cholesky_shift,dtype=np.float64)
        self.cholesky_energy = float(cholesky_energy)
        self.chol_ell = None if chol_ell is None else np.array(chol_ell)
        self.chol_lam = None if chol_lam is None else np.array(chol_lam)
        self.U = U
        self.nchol = 0 if chol_ell is None else int(self.chol_ell.shape[0])
        self.basis_host = np.array(basis,dtype=np.float64).reshape(-1,self.nbasis,self.nbasis)
        self.basis_kind = list(basis_kind)
        self.eps_minus_mu = [np.array(e) for e in eps_minus_mu]
        self.h1 = xp.asarray(np.array(h1,dtype=np.float64))
        self.v0 = np.array(v0,dtype=np.float64)
        self.h_sigma = np.array(h_sigma,dtype=np.float64)
        self.h_eff = np.array(h_eff,dtype=np.float64)
        self._set_table(table,iprint)

    # ------------------------------------------------------------------ tables
    def _set_table(self,table,iprint=0):
        arrays = table.arrays() if isinstance(table,_TermTable) else table
        self.kind = arrays['kind']
        self.bix = arrays['bix']
        self.spin = arrays['spin']
        self.mode = arrays['mode']
        self.d = arrays['d']
        self.a_raw = arrays['a_raw']
        self._key_id = arrays['key_id']
        self._keys = list(arrays['keys'])
        self.max_dropped_coupling = float(arrays.get('max_dropped',0.))
        self.nterms = int(self.a_raw.size)
        if self.nterms==0:
            raise ValueError('the decomposition has no channels')
        if not np.all(np.isfinite(self.a_raw)&(self.a_raw>0.)):
            raise ValueError('channel weights must be finite and positive')
        single = self.spin[:,1]<0
        d0 = self.d[:,0]
        d1 = np.where(single,0.,self.d[:,1])
        kappa = self.kind==KAPPA
        if np.any((d0<-1.)&~kappa) or np.any(d1<-1.):
            raise ValueError('a channel has d < -1')
        # The amplitude the channel's single-particle map uses on each leg.
        self.d_eff = self.d.copy()
        self.d_eff[kappa,0] = -self.d[kappa,0]**2
        self.coupling = np.where(self.kind==ONE_BODY,-self.a_raw*d0,
                        np.where(kappa,self.a_raw*d0**2,-self.a_raw*d0*d1))
        # complete: truncation dropped no two-body or KAPPA source with a coupling above
        # roundoff, so the channels carry the policy's whole interaction and the
        # closed-form force-bias mean fields apply.
        two = self.kind!=ONE_BODY
        scale = float(np.max(np.abs(self.coupling[two]))) if np.any(two) else 1.
        self.complete = self.max_dropped_coupling<=1e-12*max(1.,scale)
        # Summed as parse_decomposition did (single-mode channels, then pairs), so that a and
        # the sampling probabilities match the f0eda69 values bit for bit.
        self.asum1 = float(self.a_raw[single].sum()) if np.any(single) else 0.
        self.asum2 = float(self.a_raw[~single].sum()) if np.any(~single) else 0.
        self.asum = self.asum1+self.asum2
        self.denom = self.asum
        self.weight_by_kind = {name:float(math.fsum(self.a_raw[self.kind==k])) for k,name in enumerate(KIND_NAMES)}
        self.a = xp.asarray(self.a_raw/self.denom)
        if self.nelec is None:
            if np.any(self.mu!=0.) or self.cholesky_energy!=0.:
                raise ValueError('a one-body or Cholesky shift needs nelec')
            self.Lambda = self.denom
        else:
            self.Lambda = self.denom+float(np.dot(self.mu,self.nelec))+self.cholesky_energy
        if iprint>0:
            print('LAFQMC decomposition:',type(self).__name__,'decomp_type=',self.decomp_type,
                  'diagonal=',self.diagonal)
            print('channels by kind:',{n:int(np.count_nonzero(self.kind==k)) for k,n in enumerate(KIND_NAMES)})
            print('weights by kind:',self.weight_by_kind)
            print('denom=',self.denom,'Lambda=',self.Lambda,'mu=',self.mu,'E_c=',self.cholesky_energy)

    def term_table(self):
        """The channels as plain arrays (a normalized; a_raw; d as stored, d_eff as applied)."""
        return {'a':np.array(to_host(self.a)),'a_raw':self.a_raw.copy(),'kind':self.kind.copy(),
                'bix':self.bix.copy(),'spin':self.spin.copy(),'p':self.mode.copy(),'d':self.d.copy(),
                'd_eff':self.d_eff.copy(),'coupling':self.coupling.copy()}

    def rotation_matrix(self,ix):
        """[U_up, U_down] of channel ix (None: identity on that spin)."""
        X = self.basis_host[self.bix[ix]]
        M = self.nbasis
        def rank1(m,d):
            x = X[:,m]
            return np.eye(M)+d*np.outer(x,x)
        U = [None,None]
        s0,s1 = self.spin[ix]
        m0,m1 = self.mode[ix]
        d0,d1 = self.d_eff[ix]
        if s1<0:
            U[s0] = rank1(m0,d0)
        elif s0!=s1:
            U[s0] = rank1(m0,d0)
            U[s1] = rank1(m1,d1)
        else:
            U[s0] = np.dot(rank1(m0,d0),rank1(m1,d1))
        return U

    def get_rotation_matrix(self,ix):
        return self.rotation_matrix(ix)

def _cholesky_shift_array(cholesky_shift,ell):
    """None, 'median' (compute_cholesky_shift), an (r,) tied or an (r,2) per-spin shift -> (r,2) or None."""
    r = ell.shape[0]
    if cholesky_shift is None:
        return None
    if isinstance(cholesky_shift,str):
        if cholesky_shift!='median':
            raise ValueError("cholesky_shift must be None, 'median' or an (r,) / (r,2) array")
        raise AssertionError('median shifts are resolved by the caller')
    mu = np.array(cholesky_shift,dtype=np.float64)
    if mu.shape==(r,):
        mu = np.tile(mu[:,None],(1,2))
    if mu.shape!=(r,2) or not np.all(np.isfinite(mu)):
        raise ValueError(f'cholesky_shift must have shape ({r},) or ({r},2) and be finite')
    return mu

def _shifted_one_body(h,chol,mu,nelec):
    """h_s = h + sum_g (m_g - mu_gs) L_g and E_c (module docstring); no shift: (h, h), 0."""
    if mu is None:
        return np.stack([h,h]),0.
    N = np.array(nelec,dtype=np.float64)
    m = mu@N
    h_sigma = np.stack([h+np.einsum('g,gpq->pq',m-mu[:,s],chol) for s in (0,1)])
    E_c = .5*float(np.sum(mu**2@N-m**2))
    return h_sigma,E_c

def _factor_channels(table,g,lam,tau,decomp_type,uniform,thresh):
    """Two-body channels of factor g (lam: (2,M) eigenvalues per spin), in the f0eda69 order:
    the up-down diagonal sources, then the pair sources of the policy."""
    M = lam.shape[1]
    a = 1./np.sqrt(tau)
    split = not np.array_equal(lam[0],lam[1])
    if decomp_type!='aa_only':
        gd = lam[0]*lam[1]
        keep = _keep(gd,thresh,drop_zero=(uniform=='amplitude'))
        table.note_dropped(gd[~keep])
        diag = np.flatnonzero(keep)
        _two_branch(table,g,(0,1),np.stack([diag,diag],axis=1),gd[keep],a,uniform)
    p,q = np.triu_indices(M,1)
    if decomp_type=='aa_only':
        gpq = lam[0,p]*lam[0,q]
        keep = _keep(gpq,thresh,drop_zero=(uniform=='amplitude'))
        table.note_dropped(gpq[~keep])
        _two_branch(table,g,(0,0),np.stack([p[keep],q[keep]],axis=1),gpq[keep],a,uniform)
        return
    if decomp_type=='ab_only':
        g_pq,g_qp = lam[0,p]*lam[1,q],lam[0,q]*lam[1,p]
        keep = _keep(np.maximum(np.abs(g_pq),np.abs(g_qp)),thresh,drop_zero=(uniform=='amplitude'))
        if uniform=='amplitude' and split:
            keep &= (g_pq!=0.)&(g_qp!=0.)
        table.note_dropped(np.concatenate([g_pq[~keep],g_qp[~keep]]))
        n = int(np.count_nonzero(keep))
        modes = np.empty((2*n,2),dtype=np.int64)
        modes[0::2] = np.stack([p[keep],q[keep]],axis=1)
        modes[1::2] = np.stack([q[keep],p[keep]],axis=1)
        gg = np.empty(2*n)
        gg[0::2],gg[1::2] = g_pq[keep],g_qp[keep]
        _two_branch(table,g,(0,1),modes,gg,a,uniform)
        return
    # hybrid: one spin quartet per pair p<q.
    if not split:
        gpq = lam[0,p]*lam[0,q]
        keep = _keep(gpq,thresh,drop_zero=(uniform=='amplitude'))
        table.note_dropped(gpq[~keep])
        p,q,gpq = p[keep],q[keep],gpq[keep]
        coeff,dp,dq = _pair_coefficients(gpq,a,uniform)
        dP,dQ = np.stack([dp,dp]),np.stack([dq,dq])          # (spin, pair)
    else:
        if uniform!='coefficient':
            raise ValueError("uniform='amplitude' with a split Cholesky shift is not exact for spin quartets; "
                             "use 'coefficient' or a tied shift")
        # The largest |lambda_ps lambda_qt| over the four spin pairs decides for the whole quartet.
        size = np.max(np.abs(lam[:,None,p]*lam[None,:,q]),axis=(0,1))
        keep = _keep(size,thresh)
        table.note_dropped(size[~keep])
        p,q = p[keep],q[keep]
        # Each leg's amplitude depends only on its own spin, so the quartet's linear
        # terms cancel; the scales are the RMS over spins (= |lambda| when tied).
        gp = np.sqrt(.5*(lam[0,p]**2+lam[1,p]**2))
        gq = np.sqrt(.5*(lam[0,q]**2+lam[1,q]**2))
        sp = np.where(lam[0,p]!=0.,np.sign(lam[0,p]),np.where(lam[1,p]!=0.,np.sign(lam[1,p]),1.))
        base = np.sqrt(gp*gq*tau)
        with np.errstate(divide='ignore',invalid='ignore'):
            dP = np.where(gp>0.,-base*sp*lam[:,p]/gp,0.)
            dQ = np.where(gq>0.,base*sp*lam[:,q]/gq,0.)
        coeff = np.full(p.size,1./tau)
    n = p.size
    modes = np.empty((2*n,2),dtype=np.int64)
    modes[0::2] = np.stack([p,q],axis=1)
    modes[1::2] = np.stack([q,p],axis=1)
    d = np.empty((2*n,2))
    d[0::2,0],d[0::2,1] = -dP[0],-dQ[1]                     # up on p, down on q
    d[1::2,0],d[1::2,1] = -dQ[0],-dP[1]                     # up on q, down on p
    table.add(OPPOSITE_SPIN,g,(0,1),modes,d,np.repeat(coeff,2))
    for s in (0,1):
        table.add(SAME_SPIN,g,(s,s),np.stack([p,q],axis=1),np.stack([dP[s],dQ[s]],axis=1),coeff)

def _kappa_channels(table,g,X,lam,tau_kappa,spins,thresh):
    """KAPPA channels of factor g: one per mode and spin, weight 1/tau_kappa and
    d = |lambda| sqrt(tau_kappa/2), so a d^2 = lambda^2/2. Returns the unfolded
    one-body part 1/2 sum_kept lambda^2 x x^T per spin."""
    unfold = np.zeros((2,)+X.shape)
    for s in spins:
        keep = _keep(lam[s]**2,thresh)
        table.note_dropped(.5*lam[s,~keep]**2)
        d = np.abs(lam[s,keep])*np.sqrt(.5*tau_kappa)
        _check_amplitudes(d,f'kappa channels of factor {g}, spin {s}')
        table.add(KAPPA,g,(s,),np.flatnonzero(keep).reshape(-1,1),d.reshape(-1,1),np.full(d.size,1./tau_kappa))
        Xk = X[:,keep]
        unfold[s] = .5*np.dot(Xk*lam[s,keep]**2,Xk.T)
    return unfold

def _one_body_shift(one_body_shift,h_eff,nelec,default):
    if one_body_shift is None:
        return np.array(default,dtype=np.float64)
    if isinstance(one_body_shift,str):
        if one_body_shift!='midpoint':
            raise ValueError(f"one_body_shift must be None, 'midpoint', 'optimal' or (mu_up, mu_down), not {one_body_shift!r}")
        out = []
        for s in (0,1):
            e = np.linalg.eigvalsh(h_eff[s])
            out.append(.5*(e[0]+e[-1]))
        return np.array(out)
    mu = np.atleast_1d(np.array(one_body_shift,dtype=np.float64))
    if mu.size==1:
        mu = np.repeat(mu,2)
    if mu.shape!=(2,) or not np.all(np.isfinite(mu)):
        raise ValueError('one_body_shift must be a scalar or (mu_up, mu_down)')
    return mu

class QCSOR(SumOfRotationBase):
    """Cholesky decompositions: native (from_cholesky) or optimized-gauge files (from_file)."""

    @classmethod
    def from_cholesky(cls,h1e,chol,nelec=None,tau1=0.1,tau2=0.05,*,policy='auto',uniform_two_body='amplitude',
                      uniform_one_body='coefficient',cholesky_shift=None,one_body_shift=None,diagonal='fold',
                      tau_kappa=None,thresh=1e-6,E0=0.,iprint=0):
        """Decompose H = sum h_pq E_pq + 1/2 sum (pr|qs) E_pr E_qs - normal ordering, (pr|qs) = sum_g L_gpr L_gqs.

        h1e: bare one-body matrix (M,M); chol: symmetric factors (r,M,M); nelec: (N_up, N_down),
        needed for the sector policies and for any shift.

        policy      'auto' (from nelec: aa_only for (N>1,0), ab_only for (1,1), else all), 'all'
                    ('hybrid'), 'ab_only' or 'aa_only'
        tau1, tau2  one-body and two-body steps; tau2 a scalar or one value per factor
        uniform_two_body, uniform_one_body
                    'coefficient': weight 1/tau per source, |d| ~ sqrt(|W| tau);
                    'amplitude': weight |W|/tau, |d| = sqrt(tau) (needs tau2 < 1 for the
                    two-body channels). Defaults: 'amplitude' two-body, 'coefficient' one-body
        cholesky_shift   None, 'median' (each factor's spectral median, tied), (r,) tied or (r,2)
                    per spin; the channels use lambda = ell - mu (module docstring)
        one_body_shift   None (zero), 'midpoint' (centre of each spin's one-body spectrum),
                    'optimal' (the weighted-loss shift of the f0eda69 make_shift; tied or no
                    Cholesky shift, diagonal='fold'; tau2 a scalar or per factor: the weighted
                    loss and its shift do not depend on tau2) or (mu_up, mu_down)
        diagonal    'fold' (same-spin diagonal terms in h_s, as before) or 'kappa' (KAPPA
                    channels, weight 1/tau_kappa per mode and spin; tau_kappa defaults to tau2)
        thresh      a number or None (the same for both parts), or a pair (thresh_one_body,
                    thresh_two_body) of numbers or None. Two-body: drop sources with |W| <
                    thresh_two_body (and KAPPA channels with lambda^2 < thresh_two_body, whose
                    terms then stay folded). One-body: drop channels with |eps - mu| <
                    thresh_one_body. None keeps every channel of that part. Dropping two-body
                    sources or one-body channels is not exact; dropping KAPPA channels is.
        E0          constant added to local energies.

        cholesky_shift='median', one_body_shift='optimal' reproduces the f0eda69 make_shift route
        (with physical energy integrals: E0 is not changed; the shift constants are in Lambda),
        also with a per-factor tau2 (make_shift's mu, then decompose_h2 with variable dt2).
        """
        nelec = _nelec(nelec)
        h = _symmetric(h1e,'h1e')
        M = h.shape[0]
        chol = np.asarray(chol,dtype=np.float64)
        if chol.ndim!=3 or chol.shape[1:]!=(M,M):
            raise ValueError(f'chol must have shape (r,{M},{M})')
        chol = _symmetric(chol,'chol')
        r = chol.shape[0]
        decomp_type = _resolve_policy(policy,nelec)
        if nelec is not None:
            _check_sector(decomp_type,nelec)
        if uniform_two_body not in ('coefficient','amplitude'):
            raise ValueError("uniform_two_body must be 'coefficient' or 'amplitude'")
        if uniform_one_body not in ('coefficient','amplitude'):
            raise ValueError("uniform_one_body must be 'coefficient' or 'amplitude'")
        if diagonal not in ('fold','kappa'):
            raise ValueError("diagonal must be 'fold' or 'kappa'")
        tau1 = _positive(tau1,'tau1')
        tau2 = _per_factor(tau2,r,'tau2')
        tau_kappa = tau2 if tau_kappa is None else _per_factor(tau_kappa,r,'tau_kappa')
        thresh1,thresh2 = _thresh_pair(thresh)

        ell,X = np.linalg.eigh(chol)
        if isinstance(cholesky_shift,str) and cholesky_shift=='median':
            cholesky_shift = compute_cholesky_shift(chol)[1]     # as make_shift did (eigvalsh)
        mu_chol = _cholesky_shift_array(cholesky_shift,ell)
        if mu_chol is not None and nelec is None:
            raise ValueError('a Cholesky shift needs nelec')
        lam = np.stack([ell,ell]) if mu_chol is None else ell[None,:,:]-mu_chol.T[:,:,None]
        h_sigma,E_c = _shifted_one_body(h,chol,mu_chol,nelec)

        table = _TermTable()
        unfold = np.zeros((2,M,M))
        kappa_spins = (0,) if decomp_type=='aa_only' else (0,1)
        for g in range(r):
            _factor_channels(table,g,lam[:,g,:],tau2[g],decomp_type,uniform_two_body,thresh2)
            if diagonal=='kappa':
                unfold += _kappa_channels(table,g,X[g],lam[:,g,:],tau_kappa[g],kappa_spins,thresh2)
        d2 = table.arrays()['d']
        _check_amplitudes(d2,'two-body and kappa channels')
        h_eff = h_sigma-unfold

        if isinstance(one_body_shift,str) and one_body_shift=='optimal':
            mu1 = cls._optimal_one_body_shift(h,chol,mu_chol,nelec,tau1,tau2,diagonal)
        else:
            mu1 = _one_body_shift(one_body_shift,h_eff,nelec,(0.,0.))
        if np.any(mu1!=0.) and nelec is None:
            raise ValueError('a one-body shift needs nelec')
        shared = np.array_equal(h_eff[0],h_eff[1]) and mu1[0]==mu1[1]
        spins = (0,1) if (shared or decomp_type!='aa_only') else (0,)
        bases,eps_minus_mu = list(X),[]
        _one_body_channels(table,h_eff,mu1,tau1,spins,uniform_one_body,thresh1,r,bases,eps_minus_mu)

        L2 = np.einsum('gpr,grq->pq',chol,chol)
        return cls(M,table=table,basis=np.array(bases),basis_kind=['factor']*r+['one_body']*len(eps_minus_mu),
                   eps_minus_mu=eps_minus_mu,h1=np.stack([h-.5*L2]*2),v0=np.stack([.5*L2]*2),
                   h_sigma=h_sigma,h_eff=h_eff,mu=mu1,nelec=nelec,decomp_type=decomp_type,tau1=tau1,tau2=tau2,
                   thresh=(thresh1,thresh2),E0=E0,diagonal=diagonal,chol_ell=ell,chol_lam=lam,cholesky_shift=mu_chol,
                   cholesky_energy=E_c,iprint=iprint)

    @staticmethod
    def _optimal_one_body_shift(h,chol,mu_chol,nelec,tau1,tau2,diagonal):
        """The f0eda69 make_shift one-body shift, in this module's convention.

        make_shift optimized mu for the bare problem (h_t, L') with L'_g = L_g - c_g and
        h_t = h + (N-1) sum_g c_g L'_g; here h_s = h_t + (N-1) sum_g c_g^2 I, so mu moves by that constant.

        tau2 is passed on as one value when it is the same for every factor (as make_shift did),
        else per factor. The weighted loss, and so mu, does not depend on tau2 (each channel's
        a d^2 is tau2-free; tau2 roadmap), so a per-factor tau2 gives make_shift's mu.
        """
        if nelec is None:
            raise ValueError("one_body_shift='optimal' needs nelec")
        if diagonal!='fold':
            raise ValueError("one_body_shift='optimal' is defined for diagonal='fold'")
        if mu_chol is not None and not np.array_equal(mu_chol[:,0],mu_chol[:,1]):
            raise ValueError("one_body_shift='optimal' needs a tied (or no) Cholesky shift")
        c = np.zeros(chol.shape[0]) if mu_chol is None else mu_chol[:,0]
        N = sum(nelec)
        M = h.shape[0]
        Lp = chol-c[:,None,None]*np.eye(M)
        h_t = h+(N-1)*np.einsum('g,gpq->pq',c,Lp)
        dt2 = float(tau2[0]) if np.ptp(tau2)==0. else np.array(tau2,dtype=np.float64)
        mu = compute_h1e_shift(h_t,np.einsum('gpr,gqs->prqs',Lp,Lp),Lp,nelec,tau1,dt2)
        return np.array(mu,dtype=np.float64)+(N-1)*float(np.sum(c**2))

    @classmethod
    def from_file(cls,path,*,nelec=None,parse=True,thresh=1e-6,diagonal='fold',one_body_shift=None,
                  tau_kappa=None,E0=0.,iprint=0,tau2=None,max_amplitude=None,per_factor=True):
        """Load a file written by optimize_cholesky.io.save_decomposition (format version 2, 3 or 4).

        The file's channels are used as stored, in file order, after truncation:
          * thresh is a number or None (the same for both parts), or a pair (thresh_one_body,
            thresh_two_body). It drops one-body channel (k,s) if |eps_k - mu_s| < thresh_one_body,
            and two-body channels with |lambda_a lambda_b| < thresh_two_body over the channel's own
            leg spins (all branches of an unshifted source share it), and KAPPA channels with
            lambda^2 < thresh_two_body (they then stay folded, which is exact). None keeps every
            channel of that part (exact). Other truncation is not exact: the walk then uses H minus
            the dropped terms. It does not depend on tau2.
          * diagonal='kappa' unfolds the same-spin diagonal terms into KAPPA channels (weight
            1/tau_kappa, default the loaded tau2 of each factor) and rebuilds the one-body channels
            from the eigenbases of h_eff,s (coefficient convention, the file's tau1). So does any
            one_body_shift (None: the file's mu; 'midpoint'; (mu_up, mu_down)).

        Two-body scale tau2 of the loaded terms (format 4; tau2 roadmap steps 15-17):
          * tau2=None and max_amplitude=None use the stored values. A unit-scale file (saved from
            a run with tau2=None) stores none that the walk can use, and raises.
          * tau2 = a number or an (r,) array rescales every two-body term of factor g:
            a -> a*stored[g]/tau2[g], d -> d*sqrt(tau2[g]/stored[g]). This is exact (the same
            partitions t), and every kept |d| must stay below the file's amplitude_bound (1); the
            error names the largest tau2 the offending factor allows. One-body terms do not depend
            on tau2.
          * max_amplitude = c in (0, 1) chooses tau2 instead (no default): tau2_g = c^2/M_g^2, with
            M_g the largest unit-scale kick |d|/sqrt(tau2) among factor g's kept two-body terms, so
            every factor's largest |d| is exactly c (suggest_tau2 reports the same values without
            loading). per_factor=False uses one tau2 = c^2/max(M)^2 for all factors. A factor with
            no nonzero kick gets the largest tau2 of the others. tau2 and max_amplitude are exclusive.
          * ham.tau2 is set to the (r,) values of the loaded terms (ham.tau2_suggestion to the
            Tau2Suggestion with max_amplitude). iprint>0 also prints M_g, the band
            B_g = max|lambda_g| and tau2_g per factor, and the two-body part of Lambda.

        nelec defaults to the file's particle numbers. parse=False skips the sector and weight
        checks. Lambda = denom + mu.N + E_c (E_c: the file's cholesky_energy). The energy
        integrals are the physical ones; E0 is added to local energies.
        """
        if tau2 is not None and max_amplitude is not None:
            raise ValueError('pass tau2= or max_amplitude=, not both')
        if not isinstance(per_factor,(bool,np.bool_)):
            raise TypeError('per_factor must be True or False')
        if max_amplitude is None and not per_factor:
            raise ValueError('per_factor is only used with max_amplitude=')
        if max_amplitude is not None:
            max_amplitude = _max_amplitude_value(max_amplitude)
        data = _read_decomposition_file(path)
        n,r = data['nbasis'],data['nchol']
        one_body_spins = sorted({int(row[1]) for row in data['keys'].tolist() if row[2]<0}) or [0]
        if diagonal not in ('fold','kappa'):
            raise ValueError("diagonal must be 'fold' or 'kappa'")
        thresh1,thresh2 = _thresh_pair(thresh)
        stored = data['tau2']
        keep,max_dropped_eps,max_dropped_W = _truncation_mask(data,thresh1,thresh2)
        suggestion = None
        if max_amplitude is not None:
            suggestion = _suggestion(data,_max_amplitude_value(max_amplitude,data['amplitude_bound']),
                                     per_factor,(thresh1,thresh2),keep)
            loaded = suggestion.tau2
        elif tau2 is None:
            if data['amplitude_scale']=='unit':
                raise ValueError(f'{path} was saved at unit scale (optimized with tau2=None): pass '
                                 f'max_amplitude=c (the largest two-body |d|, 0 < c < 1) to choose tau2, or tau2=, '
                                 f'a number or one value per Cholesky factor, shape ({r},)')
            loaded = stored
        else:
            from ipie.hamiltonians.optimize_cholesky.channels import tau2_value
            loaded = np.broadcast_to(np.asarray(tau2_value(tau2,r),dtype=np.float64),(r,)).copy()
        rescale = tau2 is not None or max_amplitude is not None

        a,p1,d1,p2,d2,keys = data['a'],data['p1'],data['d1'],data['p2'],data['d2'],data['keys']
        T1,T = p1.shape[0],a.shape[0]
        expected_denom = data['denom']
        if rescale:
            # Rescale the two-body terms of each factor from the stored tau2 to the loaded one.
            bix2 = _two_body_factors(keys)
            a = np.concatenate([a[:T1],a[T1:]*stored[bix2]/loaded[bix2]])
            d2 = d2*np.sqrt(loaded[bix2]/stored[bix2])[:,None]
            bound = data['amplitude_bound']
            over = (np.abs(d2)>=bound).any(axis=1) if d2.size else np.zeros(0,dtype=bool)
            if keep is not None:
                over &= keep[T1:]                       # terms about to be truncated do not matter
            if np.any(over):
                g = int(bix2[np.flatnonzero(over)[0]])
                mine = (bix2==g) if keep is None else (bix2==g)&keep[T1:]
                kick = float(np.max(np.abs(d2[mine])))/np.sqrt(loaded[g])
                raise ValueError(f'tau2[{g}]={loaded[g]:.6g} gives |d|={kick*np.sqrt(loaded[g]):.6g} >= {bound} on '
                                 f'factor {g}; this factor needs tau2 < {bound**2/kick**2:.6g}')
            # The same reductions as save_decomposition.
            expected_denom = float(a[:T1].sum())+(float(a[T1:].sum()) if T>T1 else 0.)
        truncation = {'thresh':(thresh1,thresh2),'dropped_one_body':0,'dropped_two_body':0,
                      'dropped_weight':0.,'max_dropped_eps':max_dropped_eps,'max_dropped_W':max_dropped_W}
        if keep is not None:
            truncation['dropped_one_body'] = int(T1-np.count_nonzero(keep[:T1]))
            truncation['dropped_two_body'] = int(T-T1-np.count_nonzero(keep[T1:]))
            if not keep.all():
                truncation['dropped_weight'] = math.fsum(a[~keep])
                kept_before = np.concatenate([[0],np.cumsum(keep)])
                keys = np.column_stack([keys[:,:3],kept_before[keys[:,3]],kept_before[keys[:,4]]])
                keys = keys[keys[:,4]>keys[:,3]]
                a,p1,d1 = a[keep],p1[keep[:T1]],d1[keep[:T1]]
                p2,d2 = p2[keep[T1:]],d2[keep[T1:]]
                T1 = p1.shape[0]
                if a.size==0:
                    raise ValueError('thresh dropped every term')

        file_nelec = data['nelec']
        nelec = _nelec(file_nelec if nelec is None else nelec)
        mu_chol = data['cholesky_shift']
        ell,X = data['chol_ell'],data['chol_X']
        lam = np.stack([ell,ell]) if data['chol_lam'] is None else np.array(data['chol_lam'])
        chol = np.einsum('gpa,ga,gqa->gpq',X,ell,X)
        h = data['h1']+data['v0'][0]
        if mu_chol is not None and nelec is None:
            raise ValueError('a Cholesky shift needs the stored particle numbers')
        h_sigma,_ = _shifted_one_body(h,chol,mu_chol,nelec if mu_chol is not None else None)
        mu_file = np.array(data['mu'],dtype=np.float64)
        rebuild = diagonal=='kappa' or one_body_shift is not None

        table = _TermTable()
        bases = list(X)
        eps_minus_mu = []
        if not rebuild:
            for k,eps in enumerate(data['h1_eps']):
                bases.append(np.array(data['h1_X'][k]))
                eps_minus_mu.append(np.array(eps))
        for bix,s0,s1,start,stop in keys.tolist():
            if s1<0:
                if rebuild:
                    continue
                table.add(ONE_BODY,bix,(s0,),p1[start:stop].reshape(-1,1),d1[start:stop].reshape(-1,1),a[start:stop])
            else:
                kind = OPPOSITE_SPIN if s0!=s1 else SAME_SPIN
                table.add(kind,bix,(s0,s1),p2[start-T1:stop-T1],d2[start-T1:stop-T1],a[start:stop])
        table.note_dropped([truncation['max_dropped_W']])
        unfold = np.zeros((2,n,n))
        if diagonal=='kappa':
            tau_kappa = _per_factor(loaded if tau_kappa is None else tau_kappa,r,'tau_kappa')
            kappa_spins = (0,) if data['decomp_type']=='aa_only' else (0,1)
            for g in range(r):
                unfold += _kappa_channels(table,g,X[g],lam[:,g,:],tau_kappa[g],kappa_spins,thresh2)
        h_eff = h_sigma-unfold
        if rebuild:
            mu1 = _one_body_shift(one_body_shift,h_eff,nelec,mu_file)
            if np.any(mu1!=0.) and nelec is None:
                raise ValueError('a one-body shift needs nelec')
            spins = tuple(one_body_spins)
            _one_body_channels(table,h_eff,mu1,data['metadata']['tau1'],spins,'coefficient',thresh1,r,bases,eps_minus_mu)
        else:
            mu1 = mu_file

        ham = cls(n,table=table,basis=np.array(bases),basis_kind=['factor']*r+['one_body']*len(eps_minus_mu),
                  eps_minus_mu=eps_minus_mu,h1=np.stack([data['h1'],data['h1']]),v0=np.array(data['v0']),
                  h_sigma=h_sigma,h_eff=h_eff,mu=mu1,nelec=nelec,decomp_type=data['decomp_type'],
                  tau1=data['metadata']['tau1'],tau2=loaded,thresh=(thresh1,thresh2),E0=E0,
                  diagonal=diagonal,chol_ell=ell,chol_lam=lam,cholesky_shift=mu_chol,
                  cholesky_energy=data['cholesky_energy'],iprint=iprint)
        ham.truncation = truncation
        ham.file_metadata = data['metadata']
        ham.tau2_suggestion = suggestion
        if iprint>0:
            print('optimized decomposition:',os.fspath(path))
            print('policy=',data['policy'],'decomp_type=',ham.decomp_type)
            if keep is not None:
                print('truncation: thresh (one-body, two-body)=',(thresh1,thresh2),
                      'dropped one-body=',truncation['dropped_one_body'],
                      'dropped two-body=',truncation['dropped_two_body'],
                      'dropped weight=',truncation['dropped_weight'])
            print('mu=',data['mu'],'denom (file)=',data['denom'],'lambda_electronic (file)=',data['lambda_electronic'])
            print('amplitude scale (file)=',data['amplitude_scale'],'tau2 (loaded)=',loaded,
                  '' if not rescale else f'(rescaled from {stored})')
            if suggestion is not None:
                print(f'tau2 from max_amplitude={suggestion.max_amplitude} '
                      f'({"per factor" if per_factor else "one value"}):')
                print(f'{"factor":>6} {"M (largest unit kick)":>22} {"B (max |lambda|)":>17} {"tau2":>12}')
                for g in range(r):
                    print(f'{g:>6} {suggestion.max_kick[g]:>22.6g} {suggestion.band[g]:>17.6g} '
                          f'{suggestion.tau2[g]:>12.6g}')
                print('two-body part of Lambda=',suggestion.two_body_weight,
                      'one-body part=',suggestion.one_body_weight)
        if parse:
            if nelec is None:
                raise ValueError('parse=True needs nelec: the optimization stored no particle numbers')
            _check_sector(data['policy'] if data['policy']!='hybrid' else 'all',nelec)
            if mu_chol is not None and nelec!=tuple(file_nelec):
                raise ValueError(f'This decomposition has a Cholesky shift and is exact only on the sector it '
                                 f'was built for, nelec={tuple(file_nelec)}, not {nelec}')
            if not rebuild and diagonal=='fold':
                expected = expected_denom-truncation['dropped_weight']
                if not math.isclose(ham.denom,expected,rel_tol=1e-12,abs_tol=1e-12*expected_denom):
                    raise ValueError(f'Parsed denom {ham.denom} disagrees with the file '
                                     f"({expected_denom} minus dropped weight {truncation['dropped_weight']})")
        return ham

    @classmethod
    def initialize_cholesky(cls,eri,cmax=None):
        from ipie.utils.linalg import modified_cholesky
        nbasis = eri.shape[0]
        M = eri.reshape((nbasis**2, nbasis**2))
        if cmax is None:
            cmax = nbasis**2
        return modified_cholesky(M, cmax=cmax).reshape(-1, nbasis, nbasis)


    @staticmethod
    def fixed_gauge_commutator_loss(h1e, chol, nelecs, dt1, dt2, *, shift=True, thresh=None):
        """Compute commutator losses for the fixed-gauge Cholesky decomposition.

        Reproduces the channels of QCSOR.from_cholesky(h1e, chol, nelecs, dt1, dt2,
        uniform_two_body='coefficient', uniform_one_body='coefficient'), with
        cholesky_shift='median', one_body_shift='optimal' when shift=True (the f0eda69
        make_shift route), as an optimize_cholesky decomposition.

        Assumes the 'coefficient' channel convention for both parts (not from_cholesky's
        default two-body 'amplitude') and the sector policy selected from nelecs (in
        particular ab_only for (1,1)).

        Parameters
        ----------
        h1e : ndarray (n, n)
            Original bare one-body Hamiltonian.
        chol : ndarray (r, n, n)
            Original, unshifted Cholesky factors in the desired fixed gauge.
        nelecs : tuple
            (N_up, N_down).
        dt1 : float
            One-body decomposition parameter.
        dt2 : float or ndarray (r,)
            Two-body decomposition parameter, one value or one per Cholesky
            vector in the order of chol (from_cholesky's per-factor tau2). The
            unnormalized weighted loss does not depend on dt2; the raw loss and
            the normalized weighted loss do.
        shift : bool
            Use the median Cholesky shift and the optimal one-body shift when True.
        thresh : float, None, or a pair (thresh_one_body, thresh_two_body)
            Apply the same channel truncation as legacy QCSOR: one-body channels
            with |epsilon - mu| < thresh_one_body, two-body channels with
            |ell_alpha ell_beta| < thresh_two_body. A single value applies to both;
            None retains all channels of that part.

        Returns
        -------
        CommutatorLoss
            Raw, normalized weighted, and unnormalized weighted losses.
        """
        from dataclasses import replace

        from ipie.hamiltonians.optimize_cholesky.problem import (
            prepare_problem,
            build_gauge_state,
        )
        from ipie.hamiltonians.optimize_cholesky.channels import (
            build_fixed_decomposition,
            with_channels,
        )
        from ipie.hamiltonians.optimize_cholesky.shift import optimal_shift
        from ipie.hamiltonians.optimize_cholesky.loss import commutator_loss

        chol = np.asarray(chol, dtype=np.float64)
        h1e = np.asarray(h1e, dtype=np.float64)
        n = h1e.shape[0]

        # 1. The median Cholesky shift (cholesky_shift="median").
        if shift:
            _, c = compute_cholesky_shift(chol)
            chol_used = chol - c[:, None, None] * np.eye(n)

            # Bare one-body matrix for the shifted factors.
            h_bare = h1e + (sum(nelecs) - 1) * np.einsum("g,gpq->pq", c, chol_used)
        else:
            chol_used = chol
            h_bare = h1e

        # 2. Build the exact shifted-factor problem.
        eri_used = np.einsum("gpr,gqs->prqs", chol_used, chol_used)
        problem = prepare_problem(h_bare, eri_used, chol_used, nelec=nelecs)
        gauge = build_gauge_state(problem.data)

        # 3. Fixed partitions t=0 reproduce legacy coefficient amplitudes.
        dec = build_fixed_decomposition(problem, gauge, dt1, dt2, t=0.0,partition="balanced_log")

        # 4. The weighted-loss one-body shift (one_body_shift="optimal").
        if shift:
            mu = optimal_shift(dec, loss_kind="weighted")
            dec = build_fixed_decomposition(problem, gauge, dt1, dt2, t=0.0, partition="balanced_log", shift=mu)

        # 5. Optionally apply the legacy truncation thresholds.
        thresh1, thresh2 = _thresh_pair(thresh)
        if thresh1 is not None or thresh2 is not None:
            one = dec.one_body.table
            two = dec.two_body.table

            # One-body: discard |epsilon - mu| < thresh1.
            keep1 = np.ones(one.spin.shape[0], dtype=bool)
            if thresh1 is not None:
                eps = dec.one_body.mode_eigenvalues[one.spin, one.mode]
                mu1 = np.asarray(dec.shift)
                keep1 = np.abs(eps - mu1[one.spin]) >= thresh1

            # Two-body: discard |ell_alpha * ell_beta| < thresh2.
            keep2 = np.ones(two.bix.shape[0], dtype=bool)
            if thresh2 is not None:
                ell = dec.two_body.gauge.eigenvalues
                W = (ell[two.bix, two.modes[:, 0]] * ell[two.bix, two.modes[:, 1]])
                keep2 = np.abs(W) >= thresh2

            # The loss routines accept non-canonical channel tables.
            dec = with_channels(
                dec,
                one_body=replace(
                    one,
                    spin=one.spin[keep1],
                    mode=one.mode[keep1],
                    d=one.d[keep1],
                    a=one.a[keep1],
                ),
                two_body=replace(
                    two,
                    bix=two.bix[keep2],
                    spins=two.spins[keep2],
                    modes=two.modes[keep2],
                    d=two.d[keep2],
                    a=two.a[keep2],
                ),
            )

        return commutator_loss(dec)

    @classmethod
    def optimize_from_cholesky(cls,h1e,chol,nelecs,dt1,dt2=None,source=None,*,
                               theta=0.1,seed=None,partition='balanced_log',loss_kind='weighted',
                               maxiter=None,verbosity=None,gradient_atol=None,gradient_rtol=None,
                               maxsweep=None,inner_atol=None,inner_rtol=None,
                               amplitude_limit=None,one_body_limit=None,max_abs_t=None,
                               options=None,inner_options=None,
                               cholesky_shift=None,optimize_cholesky_shift='tied',
                               max_amplitude=None,
                               drop_identity=False,overwrite=False,metadata=None):
        """Optimize the Cholesky gauge and save the result to the HDF5 file `source`.

        The file is written by optimize_cholesky.io.save_decomposition and is read
        back with QCSOR.from_file(source). Returns the OuterOptimizationResult.
        All options are keyword-only; an unknown name raises TypeError.

        h1e is the bare one-body matrix h. The two-electron integrals are built as
        eri = einsum("gpr,gqs->prqs", chol, chol), so the decomposition is exact for
        the Hamiltonian that chol represents: a truncated Cholesky factorization
        gives the correspondingly truncated Hamiltonian.

        Two-body scale dt2 (tau2):
          None (default)       unit scale: tau2 is not needed by the weighted loss, so
                               none is set; t is capped at |t| <= max_abs_t (default
                               1) instead of an amplitude box, which bounds every
                               factor's largest kick by e*|lambda|max at unit scale. The
                               file is saved at unit scale, and QCSOR.from_file(path,
                               tau2=...) applies a physical tau2 when it is loaded,
                               or chooses one with max_amplitude=c (suggest_tau2).
                               Needs loss_kind='weighted'; amplitude_limit and
                               max_amplitude are not used.
          a positive number    one tau2 for every factor (the behaviour before step 16)
          an (r,) array        tau2 of each rotated factor slot; the values stay with
                               the slots while the gauge is optimized
          'band'               tau2_g = max_amplitude**2/B_g**2, with B_g the largest
                               |lambda| of rotated factor g at the starting gauge and
                               starting Cholesky shift (optimize_cholesky.optimizers.
                               band_tau2), so every factor's largest kick at t=0 is
                               max_amplitude; the rule of make_shift's facs
          max_amplitude=None   required with dt2='band' (0 < max_amplitude < 1), and
                               only allowed with it
        The weighted loss does not depend on dt2; it enters through the amplitude
        box. The saved file records tau2 per factor (format version 4).

        Start and objective:
          theta=0.1         scale of the random starting angles, uniform in [-theta, theta]
          seed=None         seed for those angles (numpy RandomState); None draws from the
                            global np.random state, so np.random.seed(s) still works
          partition, loss_kind   amplitude map and objective of GaugeEvaluator

        Outer L-BFGS. Based on `options` (an LBFGSOptions; default
        LBFGSOptions(verbosity=2, line_search='weak_wolfe')), with each of these
        overriding its field when not None:
          maxiter -> max_iterations (default 100), verbosity (default 2),
          gradient_atol (default 1e-8), gradient_rtol (default 1e-6).
          The outer loop stops at gradient_atol + gradient_rtol*|initial gradient|_inf.

        Inner partition and shift solve at every trial gauge. Based on `inner_options`
        (an InnerOptions; default InnerOptions(optimize_shift=True)), with each of these
        overriding its field when not None:
          maxsweep -> max_sweeps (default 500), inner_atol -> gradient_atol (default
          1e-11), inner_rtol -> gradient_rtol (default 1e-9), amplitude_limit (default
          (1-1e-8)*amplitude_bound; physical dt2 only), one_body_limit (default
          1-1e-8), max_abs_t (default 1 with dt2=None, else 30).

        Cholesky shift (needs nelecs). By default a tied shift mu_g of the rotated
        factors is optimized together with the gauge, from the median start:
          optimize_cholesky_shift='tied' (default), 'split' or False: optimize the shift
                            with the gauge ('tied': one mu_g for both spins; 'split':
                            per spin, which measured no better in roadmap step 13 and
                            costs more), or hold it fixed (False).
          cholesky_shift=None, 'median', 'zero' or an (r,) / (r,2) array: the start of
                            the optimized shift ('median' when None), or the fixed shift
                            with optimize_cholesky_shift=False (None: no shift, the
                            behaviour before roadmap step 13). 'median' is each rotated
                            factor's spectral median at the starting gauge
                            (optimize_cholesky.optimizers.median_cholesky_shift).
        With a shift the saved file carries it (format version 3) and is exact only on
        the nelecs sector; its energy integrals stay the physical ones. Without
        nelecs pass optimize_cholesky_shift=False. (The one-shot median shift without
        optimization is QCSOR.from_cholesky(..., cholesky_shift='median').)

        drop_identity, overwrite and metadata are passed to save_decomposition.
        """
        from dataclasses import replace
        from ipie.hamiltonians.optimize_cholesky.io import save_decomposition
        from ipie.hamiltonians.optimize_cholesky.models import LBFGSOptions,InnerOptions
        from ipie.hamiltonians.optimize_cholesky.problem import prepare_problem
        from ipie.hamiltonians.optimize_cholesky.gradients import GaugeEvaluator
        from ipie.hamiltonians.optimize_cholesky.optimizers import optimize_gauge,_shift_mode,band_tau2
        from ipie.hamiltonians.optimize_cholesky.channels import cholesky_shift_array,positive_scale,tau2_value
        from ipie.hamiltonians.optimize_cholesky.problem import exponential_gauge

        def overridden(base,fields):
            given = {name:value for name,value in fields.items() if value is not None}
            return replace(base,**given) if given else base

        # Options first: invalid settings fail before any numerical work.
        if options is None:
            options = LBFGSOptions(verbosity=2,line_search='weak_wolfe')
        elif not isinstance(options,LBFGSOptions):
            raise TypeError("options must be LBFGSOptions")
        options = overridden(options,{'max_iterations':maxiter,'verbosity':verbosity,
                                      'gradient_atol':gradient_atol,'gradient_rtol':gradient_rtol})
        if inner_options is None:
            inner_options = InnerOptions(optimize_shift=True)
        elif not isinstance(inner_options,InnerOptions):
            raise TypeError("inner_options must be InnerOptions")
        inner_options = overridden(inner_options,{'max_sweeps':maxsweep,'gradient_atol':inner_atol,
                                                  'gradient_rtol':inner_rtol,'amplitude_limit':amplitude_limit,
                                                  'one_body_limit':one_body_limit,'max_abs_t':max_abs_t})
        if source is None:
            hint = f' (dt2={dt2!r} looks like a path: dt2 is optional now; pass source=)' \
                if isinstance(dt2,(str,os.PathLike)) and dt2!='band' else ''
            raise TypeError(f'optimize_from_cholesky() missing required argument: source{hint}')

        mode = _shift_mode(optimize_cholesky_shift)
        if isinstance(cholesky_shift,str):
            if cholesky_shift not in ('median','zero'):
                raise ValueError("cholesky_shift must be None, 'median', 'zero' or an array")
        elif cholesky_shift is not None:
            cholesky_shift_array(cholesky_shift,np.shape(chol)[0])          # shape and finiteness
        if (mode is not None or cholesky_shift is not None) and nelecs is None:
            raise ValueError('A Cholesky shift requires particle numbers (nelecs); pass '
                             'optimize_cholesky_shift=False (and no cholesky_shift) to optimize without one')
        band = isinstance(dt2,str)
        if dt2 is None:
            if loss_kind!='weighted':
                raise ValueError("dt2=None (unit scale) supports only loss_kind='weighted': the raw loss "
                                 "depends on tau2")
            if inner_options.amplitude_limit is not None:
                raise ValueError('amplitude_limit needs a physical dt2: with dt2=None t is bounded by max_abs_t')
            if max_amplitude is not None:
                raise ValueError("max_amplitude is only used with dt2='band'")
        elif band:
            if dt2!='band':
                raise ValueError("dt2 must be a positive number, an (r,) array or 'band'")
            if max_amplitude is None:
                raise ValueError("dt2='band' needs max_amplitude, the largest |d| of each factor at t=0")
            if not positive_scale(max_amplitude,'max_amplitude')<1:
                raise ValueError('max_amplitude must lie in (0, 1)')
        else:
            if max_amplitude is not None:
                raise ValueError("max_amplitude is only used with dt2='band'")
            dt2 = tau2_value(dt2,np.shape(chol)[0],'dt2')

        eri = np.einsum("gpr,gqs->prqs", chol, chol)
        problem = prepare_problem(h1e,eri,chol,nelec=nelecs)
        r = problem.data.nchol
        draws = np.random.rand(r*(r-1)//2) if seed is None else np.random.RandomState(seed).rand(r*(r-1)//2)
        theta0 = theta*(draws*2.-1.)
        if band:
            # Bands of the rotated factors at the start: O(theta0) and the starting shift
            # (as optimize_gauge resolves it; no shift when none is optimized or given).
            start = None if (mode is None and cholesky_shift is None) else \
                ('median' if cholesky_shift is None else cholesky_shift)
            dt2 = band_tau2(problem,max_amplitude,exponential_gauge(theta0,r),start)

        evaluator = GaugeEvaluator(problem,tau1=dt1,tau2=dt2,loss_kind=loss_kind,partition=partition,
                                   backend='numpy')
        result = optimize_gauge(evaluator,solver='lbfgs',theta0=theta0,options=options,
                                inner_options=inner_options,optimize_cholesky_shift=optimize_cholesky_shift,
                                cholesky_shift0=cholesky_shift)
        save_decomposition(source,result,drop_identity=drop_identity,overwrite=overwrite,metadata=metadata)
        return result

    suggest_tau2 = staticmethod(suggest_tau2)


class HubbardSOR(SumOfRotationBase):
    """The Hubbard model H = sum_s h_pq c+_ps c_qs + U sum_i n_i,up n_i,down."""

    @classmethod
    def from_hubbard(cls,h1e,U,nelec=None,tau1=0.1,tau2=0.05,*,policy='auto',uniform='coefficient',
                     one_body_shift=None,thresh=1e-6,E0=0.,iprint=0):
        """One factor with the site basis (bix 0): a two-branch up-down source per site
        (weight 1/tau2, d = -+sqrt(|U| tau2)); then the one-body channels of h1e (bix 1).
        policy 'auto', 'all' or 'ab_only' (the same channels); aa_only is not available.
        one_body_shift: None (zero), 'midpoint' or (mu_up, mu_down); thresh as in
        QCSOR.from_cholesky (a number or None, or a pair (one_body, two_body))."""
        nelec = _nelec(nelec)
        h = _symmetric(h1e,'h1e')
        M = h.shape[0]
        decomp_type = _resolve_policy(policy,nelec)
        if decomp_type=='aa_only':
            raise NotImplementedError('the Hubbard interaction has no same-spin part: aa_only is not available')
        if nelec is not None:
            _check_sector(decomp_type,nelec)
        if uniform not in ('coefficient','amplitude'):
            raise ValueError("uniform must be 'coefficient' or 'amplitude'")
        U = float(U)
        tau1 = _positive(tau1,'tau1')
        tau2 = _positive(tau2,'tau2')
        thresh1,thresh2 = _thresh_pair(thresh)

        table = _TermTable()
        g = np.full(M,U)
        keep = _keep(g,thresh2,drop_zero=(uniform=='amplitude'))
        table.note_dropped(g[~keep])
        sites = np.flatnonzero(keep)
        _two_branch(table,0,(0,1),np.stack([sites,sites],axis=1),g[keep],1./np.sqrt(tau2),uniform)
        _check_amplitudes(table.arrays()['d'],'Hubbard channels')
        h_sigma = np.stack([h,h])
        mu1 = _one_body_shift(one_body_shift,h_sigma,nelec,(0.,0.))
        if np.any(mu1!=0.) and nelec is None:
            raise ValueError('a one-body shift needs nelec')
        bases,eps_minus_mu = [np.eye(M)],[]
        _one_body_channels(table,h_sigma,mu1,tau1,(0,1),uniform,thresh1,1,bases,eps_minus_mu)
        return cls(M,table=table,basis=np.array(bases),basis_kind=['hubbard']+['one_body']*len(eps_minus_mu),
                   eps_minus_mu=eps_minus_mu,h1=h_sigma,v0=np.zeros((2,M,M)),h_sigma=h_sigma,h_eff=h_sigma,
                   mu=mu1,nelec=nelec,decomp_type=decomp_type,tau1=tau1,tau2=tau2,thresh=(thresh1,thresh2),E0=E0,U=U,
                   iprint=iprint)
