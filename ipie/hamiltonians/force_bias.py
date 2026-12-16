"""Force bias for LAFQMC: each walker's decomposition re-expanded around its own densities.

Note "LAFQMC" (eqs. 9-14, 30-41, 85-91) and the force-bias roadmap, step FB2. Status (FB6,
FB8): the walk built on this algebra is exact in free projection but diverged under the
constrained path (KAPPA factors ~ d^2 rho_bar^2 for walkers near the node); see the
ipie.qmc.lafqmc module docstring. Every identity here holds for any scalars rho_bar, so a
clipped rho_bar (roadmap FB7, parked) would keep it exact. Pure
algebra on the walkers' mixed one-body matrices
    Pbar_s = C_s (B_s^T C_s)^-1 B_s^T,   Pbar_s[q,p] = <T|c+_ps c_qs|Phi>/<T|Phi>,
batched over walkers (leading axis). Every identity below holds for any scalars rho_bar,
so the algebra is tested with arbitrary matrices; eq. 35 (the walker's own mixed
densities) is what makes the one-body ratios exactly 1.

Channels. With delta_rho = rho_hat - rho_bar (rho_bar_x = x^T Pbar_s x for a mode x of spin s),
a decomposition channel becomes
    a U'(d_L) U'(d_R) = a f_L f_R U(d_L/f_L) U(d_R/f_R),   f = 1 - d rho_bar      (eqs. 9, 46)
    a U'(d) U'(-d)    = a f U(kappa),  f = 1 - d^2 rho_bar^2,  kappa = d^2 (2 rho_bar - 1)/f
                                                                              (KAPPA, eqs. 12-14)
A KAPPA channel is a pair on one mode with amplitudes (d, -d). With W = -a d_L d_R per channel
(its coefficient in H) the walker's H on the sector is
    H = E_c + sum_s h'_s . rho_hat_s + sum_ch a I - sum_ch a U'_ch - sum_ch W rho_bar_a rho_bar_b - l_bar,
    h'_s = h1_s + h_mf,s,
    h_mf,s = sum_ch W (rho_bar_b x_a x_a^T [s_a = s] + rho_bar_a x_b x_b^T [s_b = s])   (eqs. 32, 34),
    l_bar  = sum_ch a (d_L rho_bar_a + d_R rho_bar_b),
where h1_s = mu_s I + sum_{one-body ch of spin s} coupling x x^T is the decomposition's own
one-body operator (h_eff,s when nothing was truncated) and l_bar vanishes whenever every
source is whole (the linear terms of its branches cancel); it is kept so that tables with
partly truncated sources stay exact. The one-body part is decomposed per walker in the
eigenbasis of h'_s (eqs. 37-41): channels (k, s) with weight 1/tau1 and
d_k = -(eps_ks - mu_s) tau1, so
    c(Phi) = E_c + sum_s [mu_s N_s + sum_k (eps_ks - mu_s) rho_bar_ks] - sum_ch W rho_bar_a rho_bar_b - l_bar
                                                                              (eqs. 33, 39, 85)
and Lambda I - H = sum_i a_i U'_i + a0 I with Lambda = sum_i a_i + c0, a0 = c0 - c(Phi) (eqs. 86-87).
For a mixed Pbar (Tr Pbar_s = N_s), c = E_c + sum_s Tr(h'_s Pbar_s) - sum W rho_bar rho_bar - l_bar.

mu_s(Phi) cancels from H and c; it sets only the size of the one-body kicks. Default: the
midpoint of the walker's spectrum (roadmap D3); tie_mu=True uses one value for both spins,
which walkers that are not S_z eigenstates (GHF) need. aa_only decompositions get one-body
force-bias channels for spin up only (N_down = 0).

Closed forms (complete tables, ham.complete): hybrid with KAPPA channels h_mf,s = sum_g
Lbar'_g L'_gs (the full square, eq. 32); without them (fold) minus the same-spin self term
sum_g X_g diag(lambda_gs^2 rho_bar_gs) X_g^T; ab_only the opposite-spin field sum_g
Lbar'_g,s' L'_gs (plus the self term with KAPPA); aa_only like hybrid on spin up; Hubbard
U diag(rho_bar_s'). Lbar'_gs = Tr(L'_gs Pbar_s), L'_gs = X_g diag(lambda_gs) X_g^T.
"""
from dataclasses import dataclass

import numpy as np

from ipie.hamiltonians.sor_base import ONE_BODY, KAPPA

def spin_blocks(P,nbasis):
    """(w, 2M, 2M) GHF mixed one-body matrices -> their spin-diagonal blocks (w, 2, M, M)."""
    P = np.asarray(P)
    M = nbasis
    return np.stack([P[...,:M,:M],P[...,M:,M:]],axis=-3)

@dataclass
class ForceBiasState:
    """Force-bias quantities of a batch of walkers (leading axis w)."""
    rho: np.ndarray            # (w, 2, nb, M) mixed densities of the pair bases' modes
    h_mf: np.ndarray           # (w, 2, M, M) mean field of the pair channels
    pair_energy: np.ndarray    # (w,) sum_ch W rho_bar_a rho_bar_b
    linear: np.ndarray         # (w,) l_bar = sum_ch a (d_L rho_bar_a + d_R rho_bar_b)
    h_prime: np.ndarray        # (w, 2, M, M) h1 + h_mf
    eps: np.ndarray            # (w, 2, M) eigenvalues of h' (nan for spins without channels)
    X: np.ndarray              # (w, 2, M, M) its eigenvectors (columns)
    mu: np.ndarray             # (w, 2)
    rho_k: np.ndarray          # (w, 2, M) mixed densities of the eigenmodes
    d: np.ndarray              # (w, 2, M) one-body amplitudes -(eps - mu) tau1
    c: np.ndarray              # (w,) c(Phi)
    a0: np.ndarray             # (w,) c0 - c(Phi), or None without c0

class ForceBias:
    """The force-bias form of a fixed decomposition (QCSOR or HubbardSOR from sor_base).

    ham     the decomposition; needs nelec. KAPPA channels (diagonal='kappa') are the
            roadmap's choice (D1), but every decomposition works.
    c0      the identity-channel constant (D2): Lambda = sum_i a_i + c0, the identity is
            proposed with probability c0/Lambda and a0(Phi) = c0 - c(Phi). Required for
            Lambda and a0; positive.
    tie_mu  one one-body shift for both spins (needed for walkers that are not S_z eigenstates).
    """

    def __init__(self,ham,c0=None,*,tie_mu=False):
        if ham.nelec is None:
            raise ValueError('the force bias needs fixed particle numbers: build the decomposition with nelec')
        if c0 is not None:
            c0 = float(c0)
            if not np.isfinite(c0) or c0<=0.:
                raise ValueError(f'c0 must be finite and positive, not {c0}')
        self.ham = ham
        self.c0 = c0
        self.tie_mu = bool(tie_mu)
        self.M = M = ham.nbasis
        self.nelec = tuple(ham.nelec)
        self.tau1 = float(ham.tau1)
        self.E_c = float(ham.cholesky_energy)
        self.spins = (0,) if ham.decomp_type=='aa_only' else (0,1)

        # Pair channels (two-body and KAPPA), as legs a and b.
        ix = np.flatnonzero(ham.kind!=ONE_BODY)
        kappa = ham.kind[ix]==KAPPA
        self.pair_ix = ix
        self.pair_kappa = kappa
        # Pair legs live in the factor bases: 0..r-1 (Cholesky) or the site basis 0 (Hubbard).
        self.nfactor = ham.nchol if ham.chol_lam is not None else 1
        if ix.size and ham.bix[ix].max()>=self.nfactor:
            raise ValueError('pair channels must use the factor bases')
        self.pair_bases = np.arange(self.nfactor)
        self.leg_basis = ham.bix[ix]
        self.leg_spin = np.stack([ham.spin[ix,0],np.where(kappa,ham.spin[ix,0],ham.spin[ix,1])],axis=1)
        self.leg_mode = np.stack([ham.mode[ix,0],np.where(kappa,ham.mode[ix,0],ham.mode[ix,1])],axis=1)
        self.leg_d = np.stack([ham.d[ix,0],np.where(kappa,-ham.d[ix,0],ham.d[ix,1])],axis=1)
        self.pair_a = ham.a_raw[ix]
        self.pair_W = -self.pair_a*self.leg_d[:,0]*self.leg_d[:,1]
        self.X = ham.basis_host[self.pair_bases]

        # The decomposition's own one-body operator h1_s = mu_s I + sum coupling x x^T.
        h1 = np.stack([ham.mu[s]*np.eye(M) for s in (0,1)])
        one = np.flatnonzero(ham.kind==ONE_BODY)
        for s in (0,1):
            rows = one[ham.spin[one,0]==s]
            if rows.size:
                V = ham.basis_host[ham.bix[rows]][np.arange(rows.size),:,ham.mode[rows,0]]   # (n, M)
                h1[s] += np.einsum('n,np,nq->pq',ham.coupling[rows],V,V)
        self.h1 = h1

        self.pair_weight = float(self.pair_a.sum())
        self.one_body_weight = len(self.spins)*M/self.tau1
        self._closed = self._closed_form_data()

    # ------------------------------------------------------------------ constants
    @property
    def Lambda(self):
        """sum of the channel weights (pairs, one-body force-bias channels) plus c0."""
        if self.c0 is None:
            raise ValueError('Lambda needs c0')
        return self.pair_weight+self.one_body_weight+self.c0

    def _closed_form_data(self):
        ham = self.ham
        if not ham.complete:
            return None
        if ham.basis_kind and ham.basis_kind[0]=='hubbard':
            return {'kind':'hubbard','U':float(ham.U)}
        if ham.chol_lam is None:
            return None
        r = ham.nchol
        X = ham.basis_host[:r]
        lam = np.asarray(ham.chol_lam)                                  # (2, r, M)
        Lp = np.einsum('gpa,sga,gqa->sgpq',X,lam,X)
        return {'kind':'cholesky','X':X,'lam':lam,'Lp':Lp,'policy':ham.decomp_type,'diagonal':ham.diagonal}

    @property
    def has_closed_form(self):
        return self._closed is not None

    # ------------------------------------------------------------------ densities
    def mode_densities(self,Pbar,X=None):
        """rho_bar of every mode of the factor bases (or of the bases X: (nb, M, M)): (w, 2, nb, M)."""
        X = self.X if X is None else X
        return np.einsum('bpa,wspq,bqa->wsba',X,np.asarray(Pbar),X)

    def leg_densities(self,rho):
        """rho_bar of each pair channel's legs, from mode_densities: (w, P) twice."""
        rho_a = rho[:,self.leg_spin[:,0],self.leg_basis,self.leg_mode[:,0]]
        rho_b = rho[:,self.leg_spin[:,1],self.leg_basis,self.leg_mode[:,1]]
        return rho_a,rho_b

    def Lbar(self,Pbar=None,rho=None):
        """Lbar'_gs = Tr(L'_gs Pbar_s) = sum_a lambda_gas rho_bar_gas: (w, 2, r) (Cholesky decompositions)."""
        lam = np.asarray(self.ham.chol_lam)
        if rho is None:
            rho = self.mode_densities(Pbar)
        return np.einsum('sga,wsga->wsg',lam,rho)

    # ------------------------------------------------------------------ mean field
    def mean_field(self,Pbar,method='auto'):
        """(h_mf (w,2,M,M), pair_energy (w,), linear (w,), rho (w,2,nb,M)) from the full Pbar.

        method: 'generic' (sum over the channels), 'closed' (complete tables only) or 'auto'."""
        Pbar = np.asarray(Pbar,dtype=np.float64)
        rho = self.mode_densities(Pbar)
        h_mf,energy,linear = self.mean_field_from(rho=rho,method=method)
        return h_mf,energy,linear,rho

    def _resolve(self,method):
        if method=='auto':
            return 'closed' if self._closed is not None else 'generic'
        if method=='closed' and self._closed is None:
            raise ValueError('closed-form mean fields need a complete table (ham.complete)')
        if method not in ('generic','closed'):
            raise ValueError("method must be 'auto', 'generic' or 'closed'")
        return method

    def needs_mode_densities(self,method='auto'):
        """False when Lbar' alone gives the pair energy (closed hybrid with KAPPA, ab_only fold, aa_only KAPPA)."""
        if self._resolve(method)=='generic' or self._closed['kind']=='hubbard':
            return True
        policy,kappa = self._closed['policy'],self._closed['diagonal']=='kappa'
        return not ((policy=='all' and kappa) or (policy=='ab_only' and not kappa) or (policy=='aa_only' and kappa))

    def mean_field_from(self,rho=None,Lb=None,method='auto',matrices=True):
        """(h_mf or None, pair_energy, linear) from the factor-mode densities rho (w,2,nb,M)
        and/or Lbar' (w,2,r) (see needs_mode_densities). matrices=False skips h_mf."""
        method = self._resolve(method)
        if method=='generic':
            if rho is None:
                raise ValueError('the generic mean field needs the mode densities')
            return self._mean_field_generic(rho,matrices)
        h_mf,energy = self._mean_field_closed(rho,Lb,matrices)
        w = energy.shape[0]
        return h_mf,energy,np.zeros(w)

    def _mean_field_generic(self,rho,matrices=True):
        w = rho.shape[0]
        rho_a,rho_b = self.leg_densities(rho)
        W = self.pair_W[None,:]
        h_mf = None
        if matrices:
            u = np.zeros((w,2,len(self.pair_bases),self.M))
            np.add.at(u,(slice(None),self.leg_spin[:,0],self.leg_basis,self.leg_mode[:,0]),W*rho_b)
            np.add.at(u,(slice(None),self.leg_spin[:,1],self.leg_basis,self.leg_mode[:,1]),W*rho_a)
            h_mf = np.einsum('bpa,wsba,bqa->wspq',self.X,u,self.X)
        energy = np.sum(W*rho_a*rho_b,axis=1)
        linear = np.sum(self.pair_a[None,:]*(self.leg_d[None,:,0]*rho_a+self.leg_d[None,:,1]*rho_b),axis=1)
        return h_mf,energy,linear

    def _mean_field_closed(self,rho,Lb,matrices=True):
        data = self._closed
        M = self.M
        if data['kind']=='hubbard':
            U = data['U']
            site = rho[:,:,0,:]                                          # basis 0 is the identity
            w = site.shape[0]
            h_mf = None
            if matrices:
                h_mf = np.zeros((w,2,M,M))
                for s in (0,1):
                    h_mf[:,s] = U*np.einsum('wi,ij->wij',site[:,1-s],np.eye(M))
            return h_mf,U*np.sum(site[:,0]*site[:,1],axis=1)
        X,lam,Lp = data['X'],data['lam'],data['Lp']
        if Lb is None:
            if rho is None:
                raise ValueError('the closed mean field needs Lbar or the mode densities')
            Lb = np.einsum('sga,wsga->wsg',lam,rho)
        w = Lb.shape[0]
        policy,kappa = data['policy'],data['diagonal']=='kappa'
        need_self = not ((policy=='all' and kappa) or (policy=='ab_only' and not kappa) or (policy=='aa_only' and kappa))
        if need_self:
            if rho is None:
                raise ValueError('this closed mean field needs the mode densities (self term)')
            self_energy = .5*np.einsum('sga,wsga->ws',lam**2,rho**2)
            self_mf = np.einsum('gpa,sga,wsga,gqa->wspq',X,lam**2,rho,X) if matrices else None
        h_mf = np.zeros((w,2,M,M)) if matrices else None
        if policy=='all':
            Lt = Lb.sum(axis=1)
            if matrices:
                for s in (0,1):
                    h_mf[:,s] = np.einsum('wg,gpq->wpq',Lt,Lp[s])
            energy = .5*np.sum(Lt**2,axis=1)
            if not kappa:
                energy = energy-self_energy.sum(axis=1)
                if matrices:
                    h_mf -= self_mf
        elif policy=='ab_only':
            if matrices:
                for s in (0,1):
                    h_mf[:,s] = np.einsum('wg,gpq->wpq',Lb[:,1-s],Lp[s])
            energy = np.sum(Lb[:,0]*Lb[:,1],axis=1)
            if kappa:
                energy = energy+self_energy.sum(axis=1)
                if matrices:
                    h_mf += self_mf
        else:                                                            # aa_only: spin up only
            if matrices:
                h_mf[:,0] = np.einsum('wg,gpq->wpq',Lb[:,0],Lp[0])
            energy = .5*np.sum(Lb[:,0]**2,axis=1)
            if not kappa:
                energy = energy-self_energy[:,0]
                if matrices:
                    h_mf[:,0] -= self_mf[:,0]
        return h_mf,energy

    # ------------------------------------------------------------------ the walker's one-body part and c
    def one_body_spectrum(self,h_prime,spins=None):
        """(eps, X, mu, d) of the one-body force-bias channels: the eigensystem of h'_s for the
        spins asked (default: all; tie_mu needs and takes all), mu_s and d_k = -(eps_ks - mu_s) tau1.
        Spins not computed: eps and d nan, X 0, mu 0."""
        if spins is None or self.tie_mu:
            spins = self.spins
        used = [s for s in self.spins if s in tuple(spins)]
        w,M = h_prime.shape[0],self.M
        eps = np.full((w,2,M),np.nan)
        X = np.zeros((w,2,M,M))
        for s in used:
            eps[:,s],X[:,s] = np.linalg.eigh(h_prime[:,s])
        lo,hi = eps[:,used,0],eps[:,used,-1]
        if self.tie_mu:
            mid = .5*(lo.min(axis=1)+hi.max(axis=1))
            mu = np.repeat(mid[:,None],2,axis=1)
        else:
            mu = np.zeros((w,2))
            mu[:,used] = .5*(lo+hi)
        d = -(eps-mu[:,:,None])*self.tau1
        return eps,X,mu,d

    def one_body(self,Pbar,h_prime):
        """Eigensystem of h'_s, mu_s, rho_bar of the eigenmodes and the amplitudes d_k."""
        Pbar = np.asarray(Pbar,dtype=np.float64)
        eps,X,mu,d = self.one_body_spectrum(h_prime)
        rho_k = np.full(eps.shape,np.nan)
        for s in self.spins:
            rho_k[:,s] = np.einsum('wpk,wpq,wqk->wk',X[:,s],Pbar[:,s],X[:,s])
        return eps,X,mu,rho_k,d

    def constant(self,eps,mu,rho_k,pair_energy,linear):
        """c(Phi) in the general form (any rho_bar)."""
        c = np.full(pair_energy.shape,self.E_c)
        for s in self.spins:
            c = c+mu[:,s]*self.nelec[s]+np.sum((eps[:,s]-mu[:,s,None])*rho_k[:,s],axis=1)
        return c-pair_energy-linear

    def constant_from_traces(self,trace_h1,rho=None,Lb=None,method='auto'):
        """c(Phi) for mixed Pbar (Tr Pbar_s = N_s) from trace_h1 = sum_{s in spins} Tr(h1_s Pbar_s),
        the mode densities and/or Lbar' (needs_mode_densities): c = E_c + trace_h1 + E - l_bar,
        since sum_s Tr(h_mf,s Pbar_s) = 2 sum_ch W rho_a rho_b. No eigensystem, no h_mf."""
        _,energy,linear = self.mean_field_from(rho=rho,Lb=Lb,method=method,matrices=False)
        return self.E_c+np.asarray(trace_h1)+energy-linear

    def constant_from_trace(self,Pbar,method='auto'):
        """c(Phi) for mixed Pbar (Tr Pbar_s = N_s), without the eigensystem of h'."""
        Pbar = np.asarray(Pbar,dtype=np.float64)
        trace_h1 = sum(np.einsum('pq,wqp->w',self.h1[s],Pbar[:,s]) for s in self.spins)
        return self.constant_from_traces(trace_h1,rho=self.mode_densities(Pbar),method=method)

    def evaluate(self,Pbar,method='auto'):
        """Everything a walker's force-bias step needs, for a batch of Pbar (w, 2, M, M)."""
        Pbar = np.asarray(Pbar,dtype=np.float64)
        if Pbar.ndim!=4 or Pbar.shape[1:]!=(2,self.M,self.M):
            raise ValueError(f'Pbar must have shape (w, 2, {self.M}, {self.M}); use spin_blocks for GHF')
        h_mf,energy,linear,rho = self.mean_field(Pbar,method)
        h_prime = self.h1[None]+h_mf
        eps,X,mu,rho_k,d = self.one_body(Pbar,h_prime)
        c = self.constant(eps,mu,rho_k,energy,linear)
        a0 = None if self.c0 is None else self.c0-c
        return ForceBiasState(rho=rho,h_mf=h_mf,pair_energy=energy,linear=linear,h_prime=h_prime,
                              eps=eps,X=X,mu=mu,rho_k=rho_k,d=d,c=c,a0=a0)

    # ------------------------------------------------------------------ channel maps
    def pair_maps(self,rho_a,rho_b,rows=None):
        """For pair channels rows (indices into the pair list; all by default):
        (scale, amp_L, amp_R) with a U'_ch = a * scale * U(amp_L) U(amp_R) on the legs; for a
        KAPPA channel scale = f = 1 - d^2 rho^2, amp_L = kappa on its mode and amp_R = 0."""
        rows = np.arange(self.pair_ix.size) if rows is None else np.asarray(rows)
        dL,dR = self.leg_d[rows,0],self.leg_d[rows,1]
        kappa = self.pair_kappa[rows]
        fL,fR = 1.-dL*rho_a,1.-dR*rho_b
        with np.errstate(divide='ignore',invalid='ignore'):
            ampL,ampR = dL/fL,dR/fR
            fk = 1.-dL**2*rho_a**2
            kap = dL**2*(2.*rho_a-1.)/fk
        scale = np.where(kappa,fk,fL*fR)
        ampL = np.where(kappa,kap,ampL)
        ampR = np.where(kappa,0.,ampR)
        return scale,ampL,ampR

    @staticmethod
    def one_body_maps(d,rho_k):
        """(scale, amp) with U'_k = scale * U(amp): f = 1 - d rho_bar, amp = d/f."""
        f = 1.-d*rho_k
        with np.errstate(divide='ignore',invalid='ignore'):
            return f,d/f
