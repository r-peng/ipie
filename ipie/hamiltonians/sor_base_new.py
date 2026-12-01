import numpy as np
import pickle
import os
import json
import math
from dataclasses import dataclass
from ipie.utils.backend import arraylib as xp
# ipie.utils.linalg, h5py and the optimize_cholesky package are imported inside the
# functions that need them. Optimized decompositions are written by
# ipie.hamiltonians.optimize_cholesky.io.save_decomposition and read by QCSOR.from_file.

def _get_coeffs(a,g,uniform):
    sqrt_g = np.sqrt(np.fabs(g))
    if g>0.:
        ep, eq = sqrt_g, sqrt_g 
    else:
        ep, eq = sqrt_g, -sqrt_g 

    if uniform=='coefficient':
        ap,aq = a,a
    else:
        ap = np.fabs(ep)*a
        aq = np.fabs(eq)*a
    coeff = ap*aq
    dp,dq = -ep/ap,eq/aq
    return coeff,dp,dq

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

def pack_cholesky(chol):
    assert chol.ndim==3
    grouped = []
    for L in chol:
        eps,X = np.linalg.eigh(L)
        grouped.append({"X":X,"W":np.outer(eps,eps),"isometry":True})
    return grouped

class SizeGroup:
    def __init__(self):
        self.basis = []
        self.integrals = []
        self.integral_tags = []
        self.overlaps = []
        self.term_info = dict()

        self._integral_tags = 'h1','hubbard','thc'

    def add_basis(self,X,W,tag,isometry=True):
        if len(self.basis)>0:
            assert X.shape==self.basis[-1].shape
        self.basis.append(X)
        self.integrals.append(W)
        assert tag in self._integral_tags
        self.integral_tags.append(tag)
        S = None if isometry else np.dot(X.T,X)
        self.overlaps.append(S)

    def get_basis_index(self):
        ix = len(self.basis)-1
        assert len(self.integrals)==ix+1
        assert len(self.overlaps)==ix+1
        return ix

    def add_term(self,bix,s,a,p,d):
        key = bix,tuple(s)
        if key in self.term_info:
            term_info = self.term_info[key]
        else:
            term_info = {'a':[],'p':[],'d':[]}
        term_info['a'].append(a)
        term_info['p'].append(p)
        term_info['d'].append(d)
        self.term_info[key] = term_info 

    def decompose_1body(self,bix,s,dt,uniform='coefficient',thresh=1e-6):
        nb1,nb2 = self.basis[bix].shape
        for p,ep in enumerate(self.integrals[bix]):
            if np.fabs(ep)<thresh:
                continue

            if uniform=='coefficient':
                ap = 1./dt
            else:
                ap = np.fabs(ep/dt)
            dp = -ep/ap
            assert np.fabs(dp)<1.
            self.add_term(bix,[s],ap,[p],[dp])

    def add_2body_term(self,bix,s,a,p,d):
        assert np.fabs(d[0])<1.
        assert np.fabs(d[1])<1.
        self.add_term(bix,s,a,p,d)

    def add_2body_hubbard(self,bix,s,a,g,pq,uniform='coefficient'):
        coeff,dp,dq = _get_coeffs(a,g,uniform)
        coeff /= 2.
        self.add_2body_term(bix,s,coeff,pq,[dp,dq])
        self.add_2body_term(bix,s,coeff,pq,[-dp,-dq])

    def basis2cupy(self):
        self.num_basis = len(self.basis)
        assert len(self.integrals)==self.num_basis
        assert len(self.overlaps)==self.num_basis

        self.basis = xp.asarray(self.basis)
        self.integrals = [xp.asarray(X) for X in self.integrals]
        self.overlaps = [None if X is None else xp.asarray(X) for X in self.overlaps] 

    def decompose_hubbard(self,bix,dt,uniform='coefficient',thresh=1e-6):
        W = self.integrals[bix]
        Wdiag = W if len(W.shape)==1 else np.diag(W)
        a = 1./np.sqrt(dt)
        for i,Wi in enumerate(Wdiag):
            if np.fabs(Wi)<thresh:
                continue
            self.add_2body_hubbard(bix,(0,1),a,Wi,[i,i],uniform=uniform)

    def decompose_ab_only(self,bix,dt,uniform='coefficient',thresh=1e-6):
        W = self.integrals[bix]
        a = 1./np.sqrt(dt)
        nbasis = W.shape[0]
        pairs = [(p,q) for p in range(nbasis) for q in range(p+1,nbasis)]
        for (p,q) in pairs:
            Wpq = W[p,q]
            if np.fabs(Wpq)<thresh:
                continue
            self.add_2body_hubbard(bix,(0,1),a,Wpq,[p,q],uniform=uniform)
            self.add_2body_hubbard(bix,(0,1),a,Wpq,[q,p],uniform=uniform)

    def decompose_aa_only(self,bix,dt,uniform='coefficient',thresh=1e-6):
        W = self.integrals[bix]
        S = self.overlaps[bix]
        a = 1./np.sqrt(dt)
        nbasis = W.shape[0]
        pairs = [(p,q) for p in range(nbasis) for q in range(p+1,nbasis)]
        for (p,q) in pairs:
            Wpq = W[p,q]
            if np.fabs(Wpq)<thresh:
                continue
            if S is None:
                self.add_2body_hubbard(bix,(0,0),a,Wpq,[p,q],uniform=uniform)
            else:
                self.add_2body_hubbard(bix,(0,0),a,.5*Wpq,[p,q],uniform=uniform)
                self.add_2body_hubbard(bix,(0,0),a,.5*Wpq,[q,p],uniform=uniform)

    def decompose_full_2body(self,bix,dt,uniform='coefficient',thresh=1e-6):
        W = self.integrals[bix]
        S = self.overlaps[bix]
        a = 1./np.sqrt(dt)
        nbasis = W.shape[0]
        pairs = [(p,q) for p in range(nbasis) for q in range(p+1,nbasis)]
        for (p,q) in pairs:
            Wpq = W[p,q]
            if np.fabs(Wpq)<thresh:
                continue
            coeff,dp,dq = _get_coeffs(a,Wpq,uniform)
            self.add_2body_term(bix,(0,1),coeff,[p,q],[-dp,-dq])
            self.add_2body_term(bix,(0,1),coeff,[q,p],[-dq,-dp])
            if S is None:
                self.add_2body_term(bix,(0,0),coeff,[p,q],[dp,dq])
                self.add_2body_term(bix,(1,1),coeff,[p,q],[dp,dq])
            else:
                self.add_2body_term(bix,(0,0),.5*coeff,[p,q],[dp,dq])
                self.add_2body_term(bix,(0,0),.5*coeff,[q,p],[dq,dp])
                self.add_2body_term(bix,(1,1),.5*coeff,[p,q],[dp,dq])
                self.add_2body_term(bix,(1,1),.5*coeff,[q,p],[dq,dp])

class SumOfRotationBase:

    def __init__(self,nbasis,thresh=1e-6,decomp_type='all'):
        self.nbasis = nbasis
        self.thresh = thresh
        assert decomp_type in ['all','aa_only','ab_only']
        self.decomp_type = decomp_type
        self.v0 = np.zeros((2,self.nbasis,self.nbasis))
        self.E0 = 0.

        self.size_groups = dict() 
        # for cholesky & double factorization:
        # should have only one size group with key=self.nbasis
        # for thc: should have two size groups
        # one with key=self.nbasis
        # one with key=number of auxiliary modes

    def decompose_h1(self,h1,dt,uniform='coefficient',iprint=0):
        # for cholesky vectors, pass the effective h'
        if iprint>0:
            print('1-body decomposition: ')
            print('a=',1./dt)
        assert uniform in ['coefficient','rotation']

        if self.nbasis not in self.size_groups:
            self.size_groups[self.nbasis] = SizeGroup()
        sg = self.size_groups[self.nbasis]

        same_spin = True
        if isinstance(h1,(list,tuple)):
            same_spin = False
        else:
            h1 = [h1,h1]
        h1 = np.stack(h1,axis=0)
        self.h1 = xp.asarray(h1)

        if np.linalg.norm(self.v0[0]-self.v0[1])>self.thresh:
            same_spin = False
        if same_spin:
            ek,vk = np.linalg.eigh(h1[0]+self.v0[0]) 
            if iprint>0:
                print(f'bands for both spin:',ek)

            sg.add_basis(vk,ek,'h1')
            bix = sg.get_basis_index()
            for s in (0,1):
                sg.decompose_1body(bix,s,dt,uniform=uniform,thresh=self.thresh)
            self.size_groups[self.nbasis] = sg
            return

        for s,v0 in enumerate(self.v0):
            if s==1 and self.decomp_type=='aa_only':
                continue

            ek,vk = np.linalg.eigh(h1[s]+v0) 
            if iprint>0:
                print(f'spin={s} bands:',ek)
            sg.add_basis(vk,ek,'h1')
            bix = sg.get_basis_index()
            sg.decompose_1body(bix,s,dt,uniform=uniform,thresh=self.thresh)
        self.size_groups[self.nbasis] = sg

    def parse_decomposition(self,nelec,iprint=0):
        """Concatenate all terms into one global index; normalize a by denom.

        sg.term_info[key] may hold Python lists (decompose_* paths, load_optimized)
        or numpy arrays (load_runtime). Both are handled without converting arrays
        to per-term Python objects: a, E1_ixs and E2_ixs are built from array
        chunks. The global term order is size_keys, then term_info insertion order.
        """
        self.size_keys = list(self.size_groups.keys())

        a_chunks = []
        E1_chunks = []
        E2_chunks = []
        self.ix2key = []
        nterms_total = 0

        self.term_dict = dict() 
        for size_key in self.size_keys:
            sg = self.size_groups[size_key]
            sg.basis2cupy()
            
            term_keys = list(sg.term_info.keys())
            for term_key in term_keys:
                bix,spin = term_key
                assert spin in [(0,),(1,),(0,0),(1,1),(0,1)]

                terms = sg.term_info[term_key]
                a = np.asarray(terms['a'],dtype=np.float64).reshape(-1)
                nterms = a.size
                start = nterms_total
                stop = start + nterms 
                nterms_total = stop

                a_chunks.append(a)
                self.ix2key += [(size_key,term_key,i) for i in range(nterms)]
                ixs = np.arange(start,stop,dtype=np.int64)
                if len(spin)==1:
                    E1_chunks.append(ixs)
                else:
                    E2_chunks.append(ixs)
                p = xp.asarray(terms['p'])
                d = xp.asarray(terms['d'])
                assert len(d[d<-1.])==0

                sg.term_info[term_key] = {'p':p,'d':d,'ix':xp.asarray(ixs)}
                # at this point not sure what saved ixs is for 
                # might not need if we never compute all overlap ratios

                if iprint>1:
                    print('\nkey=',term_key)
                    print('ixs=',ixs)
                    print('a=',a)
                    print('p=',p)
                    print('d=',d)
            self.size_groups[size_key] = sg

        def concatenate(chunks,dtype):
            return np.concatenate(chunks) if chunks else np.zeros(0,dtype=dtype)

        self.E1_ixs = xp.asarray(concatenate(E1_chunks,np.int64))
        self.E2_ixs = xp.asarray(concatenate(E2_chunks,np.int64))
        self.a = xp.asarray(concatenate(a_chunks,np.float64))
        del a_chunks
        self.asum1 = self.a[self.E1_ixs].sum()
        if self.E2_ixs.size==0:
            self.asum2 = 0.
        else:
            self.asum2 = self.a[self.E2_ixs].sum()
        self.asum = self.asum1+self.asum2
        self.denom = self.asum
        self.a /= self.denom
        self.nterms = self.a.size
        if iprint>0:
            print(f'asum1={self.asum1},asum2={self.asum2}')
            print('normalization=',xp.fabs(self.a).sum())
            print('number of terms=',self.nterms)
            print('E0=',self.E0)

    def parse_samples(self,ixs,active=None):
        w_dict = dict()
        i_dict = dict()
        if active is None:
            active = list(range(ixs.size))
        for w,ix in zip(active,ixs):
            size_key,term_key,i = self.ix2key[ix]
            key = size_key,term_key
            if key not in w_dict:
                w_dict[key] = []
            w_dict[key].append(w)
            if key not in i_dict:
                i_dict[key] = []
            i_dict[key].append(i)

        self.samples = dict()
        for key in w_dict:
            w = xp.asarray(w_dict[key])
            i = xp.asarray(i_dict[key])
            self.samples[key] = {'w':w,'i':i}

    def get_batch_info(self,key,i):
        size_key,term_key = key
        sg = self.size_groups[size_key]
        data = sg.term_info[term_key]
        p,d = data['p'][i],data['d'][i]

        bix,spin = term_key
        v = sg.basis[bix][:,p]
        S = sg.overlaps[bix]
        if spin in [(0,0),(1,1)]:
            d_ = xp.zeros((d.shape[0],2,2),dtype=d.dtype)
            d_[:,0,0] = d[:,0]
            d_[:,1,1] = d[:,1]
            if S is not None:
                d_[:,0,1] = d[:,0]*d[:,1]*S[p[:,0],p[:,1]]
        else:
            d_ = d
        return p,d_,v.transpose(1,0,2)

    def get_term(self,ix):
        size_key,term_key,i = self.ix2key[ix]
        sg = self.size_groups[size_key]
        dat = sg.term_info[term_key]
        p,d = dat['p'][i],dat['d'][i]
        return size_key,term_key,p,d

    def get_rotation_matrix(self,ix):
        size_key,term_key,ps,ds = self.get_term(ix)
        bix,spin = term_key
        sg = self.size_groups[size_key]
        v = sg.basis[bix]
        U = [None] * 2

        def rank1_matrix(p,d):
            vp = v[:,p]
            return xp.eye(v.shape[0]) + d*xp.outer(vp,vp)

        if spin==(0,1):
            for s,p in enumerate(ps):
                U[s] = rank1_matrix(p,ds[s])
        elif len(spin)==1:
            s = spin[0]
            U[s] = rank1_matrix(ps[0],ds[0])
        else:
            s = spin[0]
            U[s] = xp.dot(rank1_matrix(ps[0],ds[0]),rank1_matrix(ps[1],ds[1]))
        return U

class HubbardSOR(SumOfRotationBase):

    def decompose_h2(self,U,dt,iprint=0):
        if self.decomp_type=='aa_only':
            raise NotImplementedError

        if self.nbasis not in self.size_groups:
            self.size_groups[self.nbasis] = SizeGroup()
        sg = self.size_groups[self.nbasis]
        sg.add_basis(np.eye(self.nbasis),np.ones(self.nbasis)*U,'hubbard')
        bix = sg.get_basis_index()

        if iprint>0:
            a = 1./np.sqrt(dt)
            print('Hubbard 2-body decomposition: ')
            print('coefficient =',a)
            print('rotation =',np.sqrt(U*dt))
        sg.decompose_hubbard(bix,dt)
        self.size_groups[self.nbasis] = sg

def _check_sector(policy,nelec):
    """hybrid is exact on every (N_up,N_down) sector; ab_only only on (1,1);
    aa_only only on sectors with N_down=0."""
    if policy=='ab_only' and tuple(nelec)!=(1,1):
        raise ValueError(f'ab_only decompositions are exact only for nelec=(1,1), not {tuple(nelec)}')
    if policy=='aa_only' and nelec[1]!=0:
        raise ValueError(f'aa_only decompositions are exact only for N_down=0, not {tuple(nelec)}')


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


def _truncation_mask(data,thresh):
    """from_file's truncation rule: (keep (T,) or None, largest dropped |eps-mu|, largest dropped |W|).

    It does not depend on tau2: one-body terms are compared by |eps_k - mu_s|,
    two-body channels by |ell_a ell_b|, or with a Cholesky shift by their own
    |lambda_a,s lambda_b,s'|. thresh=None keeps everything (keep is None).
    """
    if thresh is None:
        return None,0.,0.
    keys,p1,p2 = data['keys'],data['p1'],data['p2']
    T1,T,r = p1.shape[0],data['a'].shape[0],data['nchol']
    one = keys[:,2]<0
    counts = keys[:,4]-keys[:,3]
    keep = np.ones(T,dtype=bool)
    max_eps = max_W = 0.
    if T1>0:
        bix1 = np.repeat(keys[one,0],counts[one])
        value1 = np.abs(data['h1_eps'][bix1-r,p1])
        keep[:T1] = value1>=thresh
        if not keep[:T1].all():
            max_eps = float(value1[~keep[:T1]].max())
    if T>T1:
        bix2 = np.repeat(keys[~one,0],counts[~one])
        if data['chol_lam'] is None:
            ell = data['chol_ell']
            value2 = np.abs(ell[bix2,p2[:,0]]*ell[bix2,p2[:,1]])
        else:
            # Shifted channels: lambda of each leg's own spin (leg 0 is up for (0,1) keys).
            lam = data['chol_lam']
            s0,s1 = np.repeat(keys[~one,1],counts[~one]),np.repeat(keys[~one,2],counts[~one])
            value2 = np.abs(lam[s0,bix2,p2[:,0]]*lam[s1,bix2,p2[:,1]])
        keep[T1:] = value2>=thresh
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
    if keep is None and thresh is not None:
        keep = _truncation_mask(data,thresh)[0]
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
    lie in (0, 1); it has no default. Works for unit-scale and physical files;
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

class QCSOR(SumOfRotationBase):

    def make_shift(self,h1e,chol,nelec,dt1,dt2,iprint=0,fname=None):
        """One-shot Cholesky shift (median of each factor's eigenvalues) plus one-body shift.

        h1e is the bare h. With L'_g = L_g - c_g I and N = N_up + N_down, on the
        (N_up, N_down) sector
            H = bare(h + (N-1) sum_g c_g L'_g, L' x L') + 1/2 N(N-1) sum_g c_g^2,
        and mu = compute_h1e_shift(...) is chosen for that bare Hamiltonian.
        Returns (h_t, L') with
            h_t = h + (N-1) sum_g c_g L'_g - 1/2 sum_g L'_g^2 - mu
        (a pair of matrices if mu_up != mu_down), and adds
        1/2 N(N-1) sum_g c_g^2 + mu.N to self.E0, so that
        H = sum_s h_t,s n_s + 1/2 sum_g rho'_g^2 + E0 on the sector.
        """
        ell,c = compute_cholesky_shift(chol)
        if iprint>0:
            print('cholesky bands =',ell)
            print('shift =',c)
        ell -= c[:,None]
        mins = ell[:,0]
        maxs = ell[:,-1]
        if iprint>0:
            print('shifted min =',mins)
            print('shifted max =',maxs)
        facs = np.amax(np.fabs(np.stack([mins,maxs],axis=0)),axis=0)

        n = h1e.shape[0]
        N = sum(nelec)
        Lp  = chol - c[:, None, None]*np.eye(n)
        h_t = h1e + (N-1)*np.einsum("g,gpq->pq", c, Lp)     # bare h for the factors Lp
        if iprint>0:
            w = np.linalg.eigvalsh(h_t)
            print('shifted h1e band =',w)
        self.E0 += 0.5*N*(N-1)*np.sum(c**2)                 # add to energies measured with (h_t, Lp)
        eri_new = np.einsum("gpr,gqs->prqs", Lp, Lp)

        mu = compute_h1e_shift(h_t,eri_new,Lp,nelec,dt1,dt2)
        self.E0 += mu[0]*nelec[0]+mu[1]*nelec[1]
        h_t -= 0.5 * np.einsum("gpr,grs->ps",Lp,Lp)         # h' = bare h - 1/2 sum_g L'_g^2
        if np.fabs(mu[0]-mu[1])<1e-16:
            h_t -= mu[0]*np.eye(n)
        else:
            h_t = h_t - mu[0]*np.eye(n), h_t - mu[1]*np.eye(n)
        if fname is not None:
            np.savez_compressed(fname,h1e_eff=h_t,chol=Lp,eri=eri_new,dt1=dt1,dt2=dt2,E0=self.E0,facs=facs)
        return h_t,Lp,facs

    def load_shift(self,fname):
        data = np.load(fname+'.npz')
        h1e_eff = data['h1e_eff']
        chol = data['chol']
        dt1 = data['dt1']
        dt2 = data['dt2']
        self.E0 = data['E0']
        facs = data['facs']
        return h1e_eff,chol,dt1,dt2,facs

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

        Reproduces the channels of the legacy QCSOR construction:

            ham.make_shift(...)  # optional
            ham.decompose_h2(...)
            ham.decompose_h1(...)
            ham.parse_decomposition(...)

        Assumes the default 'coefficient' channel convention and the
        sector policy selected from nelecs (in particular ab_only for
        (1,1)).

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
            vector in the order of chol, as the per-vector dt of
            decompose_h2. The unnormalized weighted loss does not depend on
            dt2; the raw loss and the normalized weighted loss do.
        shift : bool
            Reproduce QCSOR.make_shift() when True.
        thresh : float or None
            Apply the same channel truncation as legacy QCSOR.
            None retains all channels.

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

        # 1. Reproduce the Cholesky shift in QCSOR.make_shift().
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

        # 4. Reproduce compute_h1e_shift() used by make_shift().
        if shift:
            mu = optimal_shift(dec, loss_kind="weighted")
            dec = build_fixed_decomposition(problem, gauge, dt1, dt2, t=0.0, partition="balanced_log", shift=mu)

        # 5. Optionally apply the legacy truncation threshold.
        if thresh is not None:
            if not np.isfinite(thresh) or thresh < 0:
                raise ValueError("thresh must be nonnegative or None")

            one = dec.one_body.table
            two = dec.two_body.table

            # One-body: discard |epsilon - mu| < thresh.
            eps = dec.one_body.mode_eigenvalues[one.spin, one.mode]
            mu1 = np.asarray(dec.shift)
            keep1 = np.abs(eps - mu1[one.spin]) >= thresh

            # Two-body: discard |ell_alpha * ell_beta| < thresh.
            ell = dec.two_body.gauge.eigenvalues
            W = (ell[two.bix, two.modes[:, 0]] * ell[two.bix, two.modes[:, 1]])
            keep2 = np.abs(W) >= thresh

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
        nelecs pass optimize_cholesky_shift=False. make_shift is a separate
        preprocessing route and is unchanged.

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

    @classmethod
    def from_file(cls,path,*,nelec=None,parse=True,thresh=1e-6,iprint=0,tau2=None,max_amplitude=None,
                  per_factor=True):
        """Build a QCSOR from a file written by optimize_cholesky.io.save_decomposition.

        Array-only: term_info holds numpy slices of the file arrays and no
        per-channel Python objects are built. One size group of key nbasis:
          * bix=gamma (0..r-1): factor eigenvectors (isometry, S=None), integrals
            W=outer(ell,ell), tag 'thc' (used by local_energy);
          * bix=r (and r+1 if the spins need separate bases): the one-body
            channel basis, integrals eps-mu_s, tag 'h1'. It is the eigenbasis of
            h, or of h_s = h + sum_g (m_g - mu[g,s]) L_g with a Cholesky shift;
          * term_info keys in file order, so parse_decomposition gives the file's
            global term order (minus any truncated terms).

        Two-body scale tau2 of the loaded terms:
          * tau2=None and max_amplitude=None use the stored values. A unit-scale
            file (saved from a run with tau2=None) stores none that the walk can
            use, and raises.
          * tau2 = a number or an (r,) array rescales every two-body term of
            factor g: a -> a*stored[g]/tau2[g], d -> d*sqrt(tau2[g]/stored[g]).
            This is exact (the same partitions t), and every kept |d| must stay
            below the file's amplitude_bound (1); the error names the largest
            tau2 the offending factor allows. One-body terms do not depend on tau2.
          * max_amplitude = c in (0, 1) chooses tau2 instead (no default):
            tau2_g = c^2/M_g^2, with M_g the largest unit-scale kick |d|/sqrt(tau2)
            among factor g's kept two-body terms, so every factor's largest |d|
            is exactly c (suggest_tau2 reports the same values without loading).
            per_factor=False uses one tau2 = c^2/max(M)^2 for all factors. A
            factor with no nonzero kick gets the largest tau2 of the others.
            tau2 and max_amplitude are exclusive.
          * ham.tau2 is set to the (r,) values of the loaded terms. iprint>0 also
            prints M_g, the band B_g = max|lambda_g| and tau2_g per factor, and the
            two-body part of Lambda.

        Truncation (default thresh=1e-6; thresh=None keeps every term, exact):
          * thresh drops one-body channel (k,s) if |eps_k - mu_s| < thresh, i.e.
            the SHIFTED orbital energy, the term (eps_k-mu_s) n_ks it represents
            (equivalently |d| < thresh*tau1);
          * thresh drops two-body channels with |W_ab| = |ell_a ell_b| < thresh
            (equivalently |d_L d_R| < thresh*tau2). All branches of a source share
            W, so a source is always dropped as a whole. With a Cholesky shift the
            channel's own |lambda_a,s lambda_b,s'| (its leg spins) is compared, so
            the branches of a split quartet can be dropped separately.
        Truncation is not exact: the walk then uses H minus the dropped terms.
        ham.h1, v0 and the W integrals are NOT truncated, so local_energy still
        measures the full H. Bases are kept even if all of their terms are dropped,
        so bix stays valid. iprint>0 prints the thresholds, counts, dropped weight
        and largest dropped |eps-mu| and |W|.

        Energies. On the (N_up, N_down) sector, sum_i a_i U_i = Lambda I - H with
        Lambda = ham.denom + mu.N + ham.cholesky_energy (ham.denom: the parsed,
        kept weight sum; mu = ham.mu; cholesky_energy = E_c, 0 without a Cholesky
        shift). The file's lambda_electronic attribute is the untruncated Lambda.
        ham.E0 is the constant added to a local energy measured with ham.h1. The
        energy integrals (ham.h1, v0 and the 'thc' W = ell ell^T) are the
        physical, unshifted ones even when the channels carry a Cholesky shift,
        so E0 stays 0.

        Sets h1 = h' = h - 1/2 sum L^2 for both spins (shape (2,n,n), as
        decompose_h1 does), v0, mu (the file's one-body (mu_up, mu_down)),
        cholesky_shift ((r,2) or None), cholesky_energy and tau2 ((r,), the
        two-body scale of the loaded terms). Version 2, 3 and 4 files load. With parse=True (default) parse_decomposition(nelec) is
        called, with nelec defaulting to the particle numbers of the
        optimization; a sector on which the stored policy is not exact raises
        ValueError (hybrid: any; ab_only: (1,1); aa_only: N_down=0; with a
        Cholesky shift: only the stored sector), and the parsed denom is
        checked against the file minus the dropped weight.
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
        stored = data['tau2']
        keep,max_dropped_eps,max_dropped_W = _truncation_mask(data,thresh)
        suggestion = None
        if max_amplitude is not None:
            suggestion = _suggestion(data,_max_amplitude_value(max_amplitude,data['amplitude_bound']),
                                     per_factor,thresh,keep)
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
        ham = cls(n,thresh=thresh,decomp_type=data['decomp_type'])

        sg = SizeGroup()
        for g in range(r):
            ell = data['chol_ell'][g]
            sg.add_basis(data['chol_X'][g],np.outer(ell,ell),'thc',isometry=True)
        for k,eps in enumerate(data['h1_eps']):
            sg.add_basis(np.array(data['h1_X'][k]),eps,'h1')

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
            # The same reductions as save_decomposition and parse_decomposition.
            expected_denom = float(a[:T1].sum()) + (float(a[T1:].sum()) if T>T1 else 0.)
        truncation = {'thresh':thresh,'dropped_one_body':0,'dropped_two_body':0,
                      'dropped_weight':0.,'max_dropped_eps':max_dropped_eps,'max_dropped_W':max_dropped_W}
        if thresh is not None:
            truncation['dropped_one_body'] = int(T1-np.count_nonzero(keep[:T1]))
            truncation['dropped_two_body'] = int(T-T1-np.count_nonzero(keep[T1:]))
            if not keep.all():
                truncation['dropped_weight'] = math.fsum(a[~keep])
                # New key ranges from the number of kept terms before each old boundary.
                kept_before = np.concatenate([[0],np.cumsum(keep)])
                keys = np.column_stack([keys[:,:3],kept_before[keys[:,3]],kept_before[keys[:,4]]])
                keys = keys[keys[:,4]>keys[:,3]]
                a,p1,d1 = a[keep],p1[keep[:T1]],d1[keep[:T1]]
                p2,d2 = p2[keep[T1:]],d2[keep[T1:]]
                T1 = p1.shape[0]
                if a.size==0:
                    raise ValueError('thresh dropped every term')

        for bix,s0,s1,start,stop in keys.tolist():
            if s1<0:
                key = (int(bix),(int(s0),))
                p,d = p1[start:stop].reshape(-1,1),d1[start:stop].reshape(-1,1)
            else:
                key = (int(bix),(int(s0),int(s1)))
                p,d = p2[start-T1:stop-T1],d2[start-T1:stop-T1]
            sg.term_info[key] = {'a':a[start:stop],'p':p,'d':d}
        ham.size_groups[n] = sg

        ham.h1 = xp.asarray(np.stack([data['h1'],data['h1']]))
        ham.v0 = np.array(data['v0'])
        ham.mu = np.array(data['mu'],dtype=np.float64)
        ham.cholesky_shift = None if data['cholesky_shift'] is None else np.array(data['cholesky_shift'])
        ham.cholesky_energy = float(data['cholesky_energy'])
        ham.tau2 = loaded
        #ham.optimized_nelec = data['nelec']
        #ham.dropped_identity = data['dropped_identity']
        #ham.truncation = truncation
        #ham.optimized_metadata = data['metadata']
        #ham.optimized_metadata['truncation'] = truncation
        if iprint>0:
            print('optimized decomposition:',os.fspath(path))
            print('policy=',data['policy'],'decomp_type=',ham.decomp_type)
            print('number of bases=',len(sg.basis),'(thc:',r,', h1:',data['h1_eps'].shape[0],')')
            print('number of terms=',a.size,'dropped identity=',data['dropped_identity'])
            if thresh is not None:
                print('truncation: thresh=',thresh,
                      'dropped one-body=',truncation['dropped_one_body'],
                      'dropped two-body=',truncation['dropped_two_body'],
                      'dropped weight=',truncation['dropped_weight'])
                print('largest dropped |eps-mu|=',truncation['max_dropped_eps'],
                      'largest dropped |W|=',truncation['max_dropped_W'])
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
            if data['cholesky_shift'] is not None:
                print('Cholesky shift: E_c=',data['cholesky_energy'],'max|mu_up-mu_down|=',
                      float(np.max(np.abs(data['cholesky_shift'][:,0]-data['cholesky_shift'][:,1]))))
        policy = data['policy']
        shifted_sector = data['nelec'] if data['cholesky_shift'] is not None else None
        dropped_weight = truncation['dropped_weight']
        if nelec is None:
            nelec = data['nelec']
        del data,a,p1,d1,p2,d2

        if parse:
            if nelec is None:
                raise ValueError('parse=True needs nelec: the optimization stored no particle numbers')
            nelec = tuple(int(x) for x in nelec)
            _check_sector(policy,nelec)
            if shifted_sector is not None and nelec!=tuple(shifted_sector):
                raise ValueError(f'This decomposition has a Cholesky shift and is exact only on the sector it '
                                 f'was built for, nelec={tuple(shifted_sector)}, not {nelec}')
            ham.parse_decomposition(nelec,iprint=iprint)
            if not math.isclose(float(ham.denom),expected_denom-dropped_weight,
                                rel_tol=1e-12,abs_tol=1e-12*expected_denom):
                raise ValueError(f'Parsed denom {float(ham.denom)} disagrees with the file '
                                 f'({expected_denom} minus dropped weight {dropped_weight})')
        return ham

    def decompose_h2(self,fname,dt,iprint=0,uniform='coefficient'):
        assert uniform in ['coefficient','rotation']
        if iprint>0:
            print('2-body decomposition: ')
        if isinstance(fname,str):
            with open(fname+".pkl", "rb") as f:
                data = pickle.load(f)
            grouped = data["grouped"]
        elif isinstance(fname,dict):
            grouped = fname["grouped"] if "grouped" in fname else [fname]
        else:
            grouped = fname
            if isinstance(fname,np.ndarray):
                grouped = pack_cholesky(fname)

        #a = 1./np.sqrt(dt)
        if isinstance(dt,float):
            dt = dt*np.ones(len(grouped))
        for i,result in enumerate(grouped):
            X = result['X']
            W = result['W']
            isometry = result.get('isometry',False)
            nbasis = X.shape[1]
            if nbasis not in self.size_groups:
                self.size_groups[nbasis] = SizeGroup()
            sg = self.size_groups[nbasis]
            sg.add_basis(X,W,'thc',isometry=isometry)
            bix = sg.get_basis_index()
            if iprint>1:
                print('basis index=',bix)
                print(W)
            S = np.eye(nbasis) if isometry else sg.overlaps[-1]
            if self.decomp_type=='ab_only':
                self.v0 += .5*(np.dot(X,np.dot(W*S,X.T)))[None,:,:]
                v0 = np.zeros((2,nbasis))
            else:
                v0 = .5*np.diag(W)
                if not isometry:
                    v0 *= np.diag(sg.overlaps[-1])
                v0 = np.tile(v0[None,:],(2,1))

            if self.decomp_type!='aa_only':
                sg.decompose_hubbard(bix,dt[i],uniform=uniform,thresh=self.thresh)

            if self.decomp_type=='aa_only':
                sg.decompose_aa_only(bix,dt[i],uniform=uniform,thresh=self.thresh)
            elif self.decomp_type=='ab_only':
                sg.decompose_ab_only(bix,dt[i],uniform=uniform,thresh=self.thresh)
            else:
                sg.decompose_full_2body(bix,dt[i],uniform=uniform,thresh=self.thresh)
            self.v0 += np.einsum('sp,xp,yp->sxy',v0,X,X) 
