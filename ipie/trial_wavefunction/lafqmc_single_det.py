"""Single-determinant trials for LAFQMC (UHF here, GHF in lafqmc_single_det_ghf).

Force-bias roadmap, step FB3. A trial B is seen through its spin blocks B_s (M x n): for a
UHF trial B_up (M, N_up) and B_down (M, N_down), each with its own frame; for a GHF trial
the rows of each spin of the (2M, N) orbitals, sharing one frame. A walker enters the
kernels through its half-rotated Green's functions in the trial's frame,
    G_s = C_s S,  S = (B^T C)^-1,          (w, M, n)
with C_s the walker's spin-s orbitals in that frame (for a UHF walker with a GHF trial:
C_up = [C_up, 0], C_down = [0, C_down]). The mixed one-body matrices are
Pbar_ss' = G_s B_s'^T (Pbar[q,p] = <T|c+_p c_q|Phi>/<T|Phi>); a UHF trial has no
cross-spin blocks.

build(ham, force_bias=None) precomputes, per spin block:
  rot_basis   B_s^T X_b for every basis of the decomposition (nb, n, M)
  rot_h       B_s^T h, with h the bare one-body matrix (h1 + v0)
  rot_chol    B_s^T L_g, the physical factors (Cholesky), for the local energy
and with a ForceBias:
  rot_chol_shifted  B_s^T L'_gs, L'_gs = X_g diag(lambda_gs) X_g^T (for Lbar')
  rot_h1_fb         B_s^T h1_s, the decomposition's one-body operator (for c via the trace)
and the trial's own mixed quantities (C = B): Pbar_trial, energy (E_T) and c_trial (c(Phi_T)).

Kernels (numpy; the walkers of FB4 call them):
  mixed_density(G[, cross])   Pbar blocks (w, 2, M, M), or the full (w, 2M, 2M)
  local_energy(G)             (E, E1, E2) with E1 = Tr(h Pbar), E2 = 1/2 sum_g [J_g^2 - K_g]
                              (Cholesky) or U sum_i (P_uu P_dd - P_ud P_du)_ii (Hubbard), E = E1+E2+E0
  Lbar(G)                     Tr(L'_gs Pbar_s) (w, 2, r)
  mode_densities(G)           rho_bar of every mode of the factor bases (w, 2, nb, M)
  trace(rot, G)               sum_s Tr(A_s Pbar_s) for rotated A_s = B_s^T A_s
  force_bias_constant(G)      c(Phi) via ForceBias.constant_from_traces

The walkers of FB4 also read B_spin (B_s^T x for the force-bias one-body modes) and rot_basis
(B_s^T x for the table's modes).
"""
import numpy

from ipie.trial_wavefunction.wavefunction_base import TrialWavefunctionBase
from ipie.utils.backend import arraylib as xp
from ipie.utils.backend import to_host
from ipie.utils.mpi import MPIHandler

np = numpy

def compute_density(B,xp_):
    S = xp_.dot(B.T,B)
    Sinv = xp_.linalg.inv(S)
    return xp_.dot(xp_.dot(B,Sinv),B.T)

class _LAFQMCTrial:
    """Precomputation and half-rotated kernels shared by the UHF and GHF trials."""

    frame = None            # 'uhf': two frames (one per spin); 'ghf': one shared frame

    def spin_blocks(self):
        raise NotImplementedError

    # ------------------------------------------------------------------ build
    def build(self,hamiltonian,force_bias=None):
        self._build_rotations(hamiltonian,force_bias)

    def _build_rotations(self,ham,fb):
        B = [np.array(to_host(b),dtype=np.float64) for b in self.spin_blocks()]
        self.B_spin = B
        self.ham = ham
        self.force_bias = fb
        self.E0 = float(ham.E0)
        self.rot_basis = [np.einsum('xi,bxp->bip',b,ham.basis_host) for b in B]
        h1 = np.array(to_host(ham.h1),dtype=np.float64)
        h_bare = h1+np.asarray(ham.v0)
        self.rot_h = [np.dot(b.T,h_bare[s]) for s,b in enumerate(B)]
        self.hubbard_U = None
        self.rot_chol = None
        if ham.basis_kind and ham.basis_kind[0]=='hubbard':
            self.hubbard_U = float(ham.U)
        else:
            r = ham.nchol
            X = ham.basis_host[:r]
            L = np.einsum('gpa,ga,gqa->gpq',X,ham.chol_ell,X)
            self.rot_chol = [np.einsum('xi,gxp->gip',b,L) for b in B]
        self.rot_chol_shifted = None
        self.rot_h1_fb = None
        if fb is not None:
            if fb.ham is not ham:
                raise ValueError('force_bias must be built on the same decomposition')
            if self.rot_chol is not None:
                X = ham.basis_host[:ham.nchol]
                Lp = np.einsum('gpa,sga,gqa->sgpq',X,np.asarray(ham.chol_lam),X)
                self.rot_chol_shifted = [np.einsum('xi,gxp->gip',b,Lp[s]) for s,b in enumerate(B)]
            self.rot_h1_fb = [np.dot(b.T,fb.h1[s]) for s,b in enumerate(B)]
        # The trial's own mixed quantities (walker = trial).
        G = self.trial_greens()
        self.Pbar_trial = self.mixed_density(G)[0]
        e,e1,e2 = self.local_energy(G)
        self.energy,self.e1b,self.e2b = float(e[0]),float(e1[0]),float(e2[0])
        self.c_trial = None if fb is None else float(self.force_bias_constant(G)[0])

    def trial_greens(self):
        """G_s for the walker C = B (one walker)."""
        raise NotImplementedError

    # ------------------------------------------------------------------ kernels
    def mixed_density(self,G,cross=False):
        """Spin-diagonal blocks Pbar_ss = G_s B_s^T (w, 2, M, M); cross=True: the full (w, 2M, 2M)
        spin-orbital matrix [up block; down block] (zero off-diagonal blocks for a UHF trial)."""
        B = self.B_spin
        blocks = np.stack([np.einsum('wpi,qi->wpq',G[s],B[s]) for s in (0,1)],axis=1)
        if not cross:
            return blocks
        w,M = blocks.shape[0],blocks.shape[-1]
        out = np.zeros((w,2*M,2*M))
        out[:,:M,:M],out[:,M:,M:] = blocks[:,0],blocks[:,1]
        if self.frame=='ghf':
            out[:,M:,:M] = np.einsum('wpi,qi->wpq',G[1],B[0])
            out[:,:M,M:] = np.einsum('wpi,qi->wpq',G[0],B[1])
        return out

    @staticmethod
    def trace(rot,G,spins=(0,1)):
        """sum_s Tr(A_s Pbar_s) = sum_s sum_ip (B_s^T A_s)_ip G_s[p,i] for rot[s] = B_s^T A_s (n, M)."""
        return sum(np.einsum('ip,wpi->w',rot[s],G[s]) for s in spins)

    def local_energy(self,G):
        """(E, E1, E2), physical: E1 = Tr(h Pbar), E2 the two-body part, E = E1 + E2 + E0."""
        e1 = self.trace(self.rot_h,G)
        if self.hubbard_U is not None:
            B = self.B_spin
            pairs = [(0,0),(1,1)]+([(0,1),(1,0)] if self.frame=='ghf' else [])
            d = {(s,t):np.einsum('wpi,pi->wp',G[s],B[t]) for s,t in pairs}       # Pbar_st[p, p]
            e2 = self.hubbard_U*np.sum(d[0,0]*d[1,1],axis=1)
            if self.frame=='ghf':
                e2 = e2-self.hubbard_U*np.sum(d[1,0]*d[0,1],axis=1)
        else:
            Q = [np.einsum('gip,wpj->wgij',self.rot_chol[s],G[s]) for s in (0,1)]
            if self.frame=='ghf':
                Qt = Q[0]+Q[1]
                J = np.einsum('wgii->wg',Qt)
                K = np.einsum('wgij,wgji->wg',Qt,Qt)
            else:
                J = np.einsum('wgii->wg',Q[0])+np.einsum('wgii->wg',Q[1])
                K = np.einsum('wgij,wgji->wg',Q[0],Q[0])+np.einsum('wgij,wgji->wg',Q[1],Q[1])
            e2 = .5*np.sum(J**2-K,axis=1)
        return e1+e2+self.E0,e1,e2

    def Lbar(self,G):
        """Lbar'_gs = Tr(L'_gs Pbar_s) (w, 2, r); needs build(..., force_bias) on a Cholesky decomposition."""
        if self.rot_chol_shifted is None:
            raise ValueError('Lbar needs a Cholesky decomposition and build(ham, force_bias)')
        return np.stack([np.einsum('gip,wpi->wg',self.rot_chol_shifted[s],G[s]) for s in (0,1)],axis=1)

    def mode_densities(self,G,bases=None):
        """rho_bar[w, s, b, a] = (X_b^T Pbar_s X_b)_aa for the bases b (default: the force bias's
        factor bases, else all): (w, 2, nb, M), from (X_b^T G_s)(B_s^T X_b)."""
        if bases is None:
            bases = np.arange(self.force_bias.nfactor) if self.force_bias is not None else np.arange(self.ham.basis_host.shape[0])
        X = self.ham.basis_host[bases]
        return np.stack([np.einsum('bpa,wpi,bia->wba',X,G[s],self.rot_basis[s][bases]) for s in (0,1)],axis=1)

    def force_bias_constant(self,G,method='auto'):
        """c(Phi) of each walker from its G (mixed: Tr Pbar_s = N_s), without the eigensystem of h'."""
        fb = self.force_bias
        if fb is None:
            raise ValueError('force_bias_constant needs build(ham, force_bias)')
        trace_h1 = self.trace(self.rot_h1_fb,G,fb.spins)
        if fb.needs_mode_densities(method):
            return fb.constant_from_traces(trace_h1,rho=self.mode_densities(G),method=method)
        return fb.constant_from_traces(trace_h1,Lb=self.Lbar(G),method=method)

    def force_bias_state(self,G,method='auto'):
        """The full ForceBias state (eigensystem of h' included) of each walker from its G."""
        return self.force_bias.evaluate(self.mixed_density(G),method)

# class for UHF trial
class SingleDet(_LAFQMCTrial,TrialWavefunctionBase):

    frame = 'uhf'

    def __init__(self, wavefunction, num_elec, num_basis, handler=MPIHandler(), verbose=False):
        assert isinstance(wavefunction, numpy.ndarray)
        assert len(wavefunction.shape) == 2
        super().__init__(wavefunction, num_elec, num_basis, verbose=verbose)
        if verbose:
            print("# Parsing input options for trial_wavefunction.MultiSlater.")

        self.psi = [wavefunction[:, : self.nalpha],wavefunction[:, self.nalpha :]]
        self.handler = handler
        self.density = [None,None]

    def get_psi(self):
        return self.psi

    def spin_blocks(self):
        return self.psi

    def trial_greens(self):
        return [b[None]@np.linalg.inv(b.T@b)[None] for b in self.B_spin]

    def half_greens(self,C,S):
        """G_s = C_s S_s from UHF walker orbitals C_s (w, M, N_s) and S_s = (B_s^T C_s)^-1."""
        return [np.einsum('wpi,wij->wpj',C[s],S[s]) for s in (0,1)]

    def compute_density(self,s,X=None,diag=True,backend='numpy'):
        if backend=='numpy':
            xp_ = numpy
        else:
            xp_ = xp

        D = self.density[s]
        if D is None:
            B = self.get_psi()[s]
            D = compute_density(B,xp_)
            self.density[s] = D
        if X is None:
            rho = D
        else:
            X = xp_.asarray(X)
            D = xp_.dot(X.T,D)
            rho = xp_.dot(D,X)
        if diag:
            rho = xp_.diag(rho)
        return rho

    def calc_force_bias(self, hamiltonian, walkers, mpi_handler):
        pass

    def calc_greens_function(self, walkers):
        pass

    def calc_overlap(self, walkers):
        pass

    def half_rotate(self, hamiltonian, comm):
        pass

def half_greens_of_walkers(trial,walkers):
    """G_s in the trial's frame from a walker object's phi and Sa/Sb or S (UHF or GHF orbitals,
    built against the trial), independently of the walkers' own half_greens."""
    phi = np.asarray(to_host(walkers.phi))
    M = trial.nbasis
    if trial.frame=='uhf':
        nu = walkers.nup
        C = [phi[:,:,:nu],phi[:,:,nu:]]
        S = [np.asarray(to_host(walkers.Sa)),np.asarray(to_host(walkers.Sb))]
        return [np.einsum('wpi,wij->wpj',C[s],S[s]) for s in (0,1)]
    S = np.asarray(to_host(walkers.S))
    w,N = S.shape[0],S.shape[1]
    if phi.shape[1]==2*M:                                   # GHF walkers
        C = [phi[:,:M],phi[:,M:]]
    else:                                                   # UHF walkers in the GHF trial's frame
        nu = walkers.nup
        C = [np.zeros((w,M,N)),np.zeros((w,M,N))]
        C[0][:,:,:nu] = phi[:,:,:nu]
        C[1][:,:,nu:] = phi[:,:,nu:]
    return [np.einsum('wpi,wij->wpj',C[s],S) for s in (0,1)]
