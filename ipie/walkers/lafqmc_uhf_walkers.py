"""LAFQMC walkers (UHF here, GHF in lafqmc_ghf_walkers): one step's channel kernels.

Force-bias roadmap, step FB4; note "LAFQMC" eqs. 9-14, 45-61, 86-91. numpy only.

Frames (FB3). A UHF trial has one frame per spin, S_s = (B_s^T C_s)^-1 (attributes Sa, Sb);
a GHF trial one frame shared by both spins, S = (B^T C)^-1 (attribute S). A UHF walker with
a GHF trial enters that frame as C_up = [C_up, 0], C_down = [0, C_down]. The half-rotated
Green's functions G_s = C_s S feed the trial's kernels (local energy, Lbar', c(Phi)).

Channels (class Channels). One step draws one channel per walker:
  force bias off: the decomposition's rows, with probability |a_i|/sum|a| (as f0eda69);
      b = <T|U_i|Phi>/<T|Phi>, and sum_i a_raw_i b_i = Lambda - (E_L - E0);
  force bias on: the pair channels of the table (two-body and KAPPA), the one-body channels
      (s, k) of the walker's own h'_s(Phi) (weight 1/tau1 each) and the identity (weight c0),
      with probability a_i/Lambda, Lambda = sum_i a_i + c0; b = <T|U'_i|Phi>/<T|Phi>, or
      a0/c0 = 1 - c(Phi)/c0 for the identity, and sum_i (a_i/Lambda) b_i = 1 - (E_L - E0)/Lambda.

Kernel. A channel has k = 1 or 2 legs (spin s_j, mode x_j of an orthonormal basis, amplitude
d_j); the legs of one frame are treated together (k x k), the frames independently:
    vC = x^T C_s (before C changes),  Bv = B_s^T x,  rho = vC S Bv   (cross-spin block for GHF)
  force bias off (d = d_eff; KAPPA: -d^2):
    b = det(I + D rho),            m = (I + D rho)^-1 D,        C <- C + x d vC
  force bias on, pairs and one-body channels (f = 1 - d diag(rho), eqs. 9, 46):
    b = det(I + D rho_off),        m = (I + D rho_off)^-1 D,    C <- C + x (d/f) vC
  force bias on, KAPPA (f = 1 - d^2 rho^2, kappa = d^2 (2 rho - 1)/f, eqs. 13-14, 90):
    b = 1 - d^2 rho (1 - rho),     m = d^2 (2 rho - 1)/b,       C <- C + x kappa vC
  and S <- S - S Bv m vC S (eqs. 54-57). Only the orbital update sees f (remark 2): the stored
  determinant is U(d')Phi, the walker it stands for prod_j f_j U(d')Phi, and b is that
  walker's ratio. So b is 1 for one-body channels (eq. 89) and for opposite-spin pairs with a
  UHF trial, 1 - d_L d_R rho_12 rho_21 for the other pairs (eq. 91). last_f records the f of
  the last step (sign bookkeeping, roadmap item 7).

The one-body channels under force bias need h'_s(Phi) = h1_s + h_mf,s(Phi) of the walkers that
drew them: Lbar' (or the factor-mode densities where needs_mode_densities), the mean field, a
batched eigh, column k and B_s^T x_k on the fly. The identity needs c(Phi) (trial kernels).

Failures do not stop the run: reortho flags a walker whose orbitals lost rank (some |R_ii| <
thresh: qr_failed, qr_failures) and compute_S one whose B^T C is singular (at the node:
singular, singular_failures), and propagate one whose b, orbitals or S stopped being finite
(nonfinite, nonfinite_failures: near the node the force-bias factors and S diverge); either way
its weight is set to 0, like the constrained-path clip.
GHF walkers are exact under the force bias with hybrid and a tied (or no) shift and tie_mu (D8):
c(Phi) from traces assumes Tr Pbar_s = N_s, which a general GHF walker meets only through tie_mu
and one-body channels on both spins.
"""
import numpy as np

from ipie.hamiltonians.sor_base import ONE_BODY, SAME_SPIN, OPPOSITE_SPIN, KAPPA
from ipie.walkers.base_walkers import BaseWalkers
from ipie.utils.backend import to_host

IDENTITY = 4               # kind label of the identity channel (force bias on)

def qr(phi,thresh=1e-3):
    """(Q, failed): Q of each walker's orbitals with R_ii > 0, and failed[w] = some |R_ii| < thresh."""
    Q,R = np.linalg.qr(phi,mode='reduced')
    Rdiag = np.einsum('wii->wi',R)
    failed = np.any(np.fabs(Rdiag)<thresh,axis=1)
    Q = Q*np.where(Rdiag<0.,-1.,1.)[:,None,:]
    return Q,failed

def _solve(A,R):
    """A^-1 R batched; nan for the A that are not finite or exactly singular (walkers at the node)."""
    good = np.all(np.isfinite(A),axis=(1,2))
    out = np.full(np.broadcast_shapes(A.shape[:1]+R.shape[1:],R.shape),np.nan)
    if np.any(good):
        try:
            out[good] = np.linalg.solve(A[good],np.broadcast_to(R,out.shape)[good])
        except np.linalg.LinAlgError:
            for n in np.flatnonzero(good):
                try:
                    out[n] = np.linalg.solve(A[n],np.broadcast_to(R,out.shape)[n])
                except np.linalg.LinAlgError:
                    pass
    return out

class Channels:
    """The channels a step draws from, in a fixed order.

    force bias off: the rows of the decomposition (kind ham.kind); weight a_raw, probability
        |a|/sum|a| computed as f0eda69 did (same draws); Lambda = ham.Lambda.
    force bias on: the pair rows fb.pair_ix (two-body and KAPPA), then the one-body channels
        (spin, k) for spin in fb.spins and k < M, then the identity (kind IDENTITY); weights
        pair_a, 1/tau1 and c0; probability weight/Lambda with Lambda = fb.Lambda.
    row[i] is the table row (-1 for force-bias one-body channels and the identity); spin[i], k[i]
    label the one-body channels (-1 elsewhere).
    """

    def __init__(self,ham,force_bias=None):
        fb = force_bias
        self.force_bias = fb is not None
        if fb is None:
            n = ham.nterms
            self.row = np.arange(n)
            self.kind = np.array(ham.kind)
            self.spin = np.full(n,-1)
            self.k = np.full(n,-1)
            self.weight = np.array(ham.a_raw,dtype=np.float64)
            p = np.fabs(np.asarray(to_host(ham.a),dtype=np.float64))
            p /= p.sum()
            self.prob = p
            self.Lambda = float(ham.Lambda)
        else:
            P,M,spins = fb.pair_ix.size,fb.M,fb.spins
            n1 = len(spins)*M
            n = P+n1+1
            self.row = np.full(n,-1)
            self.row[:P] = fb.pair_ix
            self.kind = np.empty(n,dtype=np.int64)
            self.kind[:P] = ham.kind[fb.pair_ix]
            self.kind[P:P+n1] = ONE_BODY
            self.kind[-1] = IDENTITY
            self.spin = np.full(n,-1)
            self.spin[P:P+n1] = np.repeat(spins,M)
            self.k = np.full(n,-1)
            self.k[P:P+n1] = np.tile(np.arange(M),len(spins))
            self.weight = np.concatenate([fb.pair_a,np.full(n1,1./fb.tau1),[fb.c0]])
            self.Lambda = float(fb.Lambda)
            self.prob = self.weight/self.weight.sum()
        self.n = int(self.weight.size)
        # sum of the weights: a step's expected weight factor is (Lambda - (E_L - E0))/norm
        self.norm = float(self.weight.sum())

    def weight_by_kind(self):
        names = {ONE_BODY:'one_body',SAME_SPIN:'same_spin',OPPOSITE_SPIN:'opposite_spin',KAPPA:'kappa',IDENTITY:'identity'}
        return {name:float(self.weight[self.kind==k].sum()) for k,name in names.items() if np.any(self.kind==k)}

class UHFWalkers(BaseWalkers):
    """UHF walkers: orbitals phi (w, M, N_up + N_down), up columns first."""

    def __init__(
        self,
        initial_walker: np.ndarray,
        nup: int,
        ndown: int,
        nbasis: int,
        nwalkers: int,
        mpi_handler,
        write_filepath=None,
        write_restart=False,
        write_freq=None,
        write_time=None,
        verbose: bool = False,
    ):
        assert len(initial_walker.shape) == 2
        self.nup = nup
        self.ndown = ndown
        self.nelec = nup+ndown
        self.nbasis = nbasis
        self.mpi_handler = mpi_handler

        super().__init__(
            nwalkers,
            write_filepath=write_filepath,
            write_restart=write_restart,
            write_freq=write_freq,
            write_time=write_time,
            verbose=verbose,
        )

        self.phi = np.array([initial_walker.copy() for iw in range(self.nwalkers)])
        self.measure_sign = False          # read by the energy estimator
        self.trial = None
        self.ham = None
        self.force_bias = None
        self.method = 'auto'
        self.channels = None
        self.qr_failed = np.zeros(self.nwalkers,dtype=bool)
        self.qr_failures = 0
        self.singular = np.zeros(self.nwalkers,dtype=bool)
        self.singular_failures = 0
        self.nonfinite = np.zeros(self.nwalkers,dtype=bool)
        self.nonfinite_failures = 0
        self.last_kind = np.full(self.nwalkers,-1)
        self.last_f = np.full((self.nwalkers,2),np.nan)
        self.last_amp = np.full((self.nwalkers,2),np.nan)

    def cast_to_cupy(self, verbose=False):
        raise NotImplementedError('the LAFQMC walkers and trial kernels are numpy only (FB4); GPU support comes later')

    # ------------------------------------------------------------------ layout and frames
    def spin_orbitals(self,s):
        """View of the walkers' spin-s orbitals (w, M, N_s)."""
        nu = self.nup
        return self.phi[:,:,:nu] if s==0 else self.phi[:,:,nu:]

    def _spin_columns(self,s):
        """The walker's spin-s columns among the N columns of a GHF trial's frame."""
        return slice(0,self.nup) if s==0 else slice(self.nup,self.nelec)

    def _orbital_blocks(self):
        """Views that QR orthonormalizes separately."""
        return [self.spin_orbitals(0),self.spin_orbitals(1)]

    def _check_trial(self,trial):
        if (trial.nalpha,trial.nbeta)!=(self.nup,self.ndown):
            raise ValueError(f'the trial has nelec {(trial.nalpha,trial.nbeta)}, the walkers {(self.nup,self.ndown)}')

    def _frame(self,s,trial=None):
        """(frame index, frame columns) of the walkers' spin-s orbitals."""
        trial = self.trial if trial is None else trial
        if trial.frame=='uhf':
            return s,slice(None)
        return 0,self._spin_columns(s)

    def overlap_inverses(self,trial=None):
        """S of each frame: [Sa, Sb] (UHF trial) or [S] (GHF trial)."""
        trial = self.trial if trial is None else trial
        return [self.Sa,self.Sb] if trial.frame=='uhf' else [self.S]

    def compute_S(self,trial=None,walkers=None):
        """S = (B^T C)^-1 of each frame from the orbitals (sets Sa, Sb or S; see _inverse), for
        all walkers or only the walkers given (indices)."""
        trial = self.trial if trial is None else trial
        w = np.arange(self.nwalkers) if walkers is None else np.asarray(walkers,dtype=np.int64).reshape(-1)
        self.singular[w] = False
        nframe = 2 if trial.frame=='uhf' else 1
        B = trial.B_spin
        size = [B[0].shape[1],B[1].shape[1]] if nframe==2 else [B[0].shape[1]]
        BC = [np.zeros((w.size,n,n)) for n in size]
        for s in (0,1):
            f,cols = self._frame(s,trial)
            BC[f][:,:,cols] += np.einsum('pi,wpj->wij',B[s],self.spin_orbitals(s)[w])
        S = [self._inverse(X,w) for X in BC]
        if walkers is None:
            if nframe==2:
                self.Sa,self.Sb = S
            else:
                self.S = S[0]
        else:
            for old,new in zip(self.overlap_inverses(trial),S):
                old[w] = new
        return S

    def _inverse(self,BC,w):
        """(B^T C)^-1 of walkers w; a walker whose B^T C is singular to LAPACK (exactly at the
        node) gets S = 0, is flagged in singular, counted in singular_failures and its weight set
        to 0, instead of stopping the run. A merely ill-conditioned B^T C is inverted as before."""
        try:
            return np.linalg.inv(BC)
        except np.linalg.LinAlgError:
            S = np.zeros_like(BC)
            for n,iw in enumerate(w):
                try:
                    S[n] = np.linalg.inv(BC[n])
                except np.linalg.LinAlgError:
                    self.singular[iw] = True
                    self.singular_failures += int(self.weight[iw]!=0.)                # live walkers only
                    self.weight[iw] = 0.
            return S

    # ------------------------------------------------------------------ setup
    def build(self,trial,force_bias=None,method='auto'):
        """Bind the walkers to a built trial (trial.build(ham[, force_bias])) and compute S.

        force_bias: None (the decomposition as is) or the ForceBias the trial was built with;
        it needs c0. method: the force-bias mean fields, 'auto', 'generic' or 'closed'."""
        if getattr(trial,'B_spin',None) is None:
            raise ValueError('build the trial first: trial.build(ham[, force_bias])')
        self._check_trial(trial)
        if force_bias is not None:
            if trial.force_bias is not force_bias:
                raise ValueError('the trial must be built with the same ForceBias: trial.build(ham, force_bias)')
            if force_bias.c0 is None:
                raise ValueError('a force-bias walk needs c0: ForceBias(ham, c0)')
            force_bias.needs_mode_densities(method)              # checks method
        self.trial = trial
        self.ham = trial.ham
        self.force_bias = force_bias
        self.method = method
        self.channels = Channels(trial.ham,force_bias)
        self.compute_S(trial)
        self.buff_names = (['Sa','Sb'] if trial.frame=='uhf' else ['S'])+['phi','weight','phase','unscaled_weight','hybrid_energy']
        self.buff_size = round(self.set_buff_size_single_walker() / float(self.nwalkers))
        self.walker_buffer = np.zeros(self.buff_size, dtype=np.complex128)

    # ------------------------------------------------------------------ estimators
    def half_greens(self,w=None):
        """G_s = C_s S in the trial's frame, [(n, M, n_frame)] for the walkers w (default all)."""
        w = slice(None) if w is None else w
        S = self.overlap_inverses()
        G = []
        for s in (0,1):
            f,cols = self._frame(s)
            G.append(np.einsum('wpi,wij->wpj',self.spin_orbitals(s)[w],S[f][w][:,cols,:]))
        return G

    def local_energy(self,ham=None,trial=None):
        """(E, E1, E2) of every walker (the trial's half-rotated kernels; E includes E0)."""
        if trial is not None and trial is not self.trial:
            raise ValueError('the walkers were built with another trial')
        with np.errstate(over='ignore',invalid='ignore'):
            E,E1,E2 = self.trial.local_energy(self.half_greens())
        # A removed walker (weight 0) whose state is no longer finite reports 0, so that the
        # estimators' weight * E stays 0 instead of nan.
        bad = (np.asarray(self.weight)==0.)&~(np.isfinite(E)&np.isfinite(E1)&np.isfinite(E2))
        if np.any(bad):
            E,E1,E2 = (np.where(bad,0.,x) for x in (E,E1,E2))
        return E,E1,E2

    def force_bias_constant(self,w=None):
        """c(Phi) of the walkers w (diagnostic; needs build(..., force_bias))."""
        if self.force_bias is None:
            raise ValueError('force_bias_constant needs build(trial, force_bias)')
        return self.trial.force_bias_constant(self.half_greens(w),self.method)

    # ------------------------------------------------------------------ one step
    def propagate(self,ixs,walkers=None):
        """Apply channel ixs[n] of self.channels to walker walkers[n] (default: walker n), at most
        one channel per walker; return the step factors b (n,). Weights are not changed."""
        ch = self.channels
        ixs = np.asarray(to_host(ixs),dtype=np.int64).reshape(-1)
        w = np.arange(ixs.size) if walkers is None else np.asarray(to_host(walkers),dtype=np.int64).reshape(-1)
        if w.size!=ixs.size:
            raise ValueError('one channel per walker: ixs and walkers differ in length')
        if np.unique(w).size!=w.size:
            raise ValueError('a walker appears twice in one call')
        b = np.ones(ixs.size)
        self.last_kind[w] = ch.kind[ixs]
        self.last_f[w] = np.nan
        self.last_amp[w] = np.nan
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
            if not ch.force_bias:
                if ixs.size:
                    b[:] = self._apply_rows(w,ch.row[ixs],'plain')
            else:
                kind = ch.kind[ixs]
                pair = np.flatnonzero((kind==SAME_SPIN)|(kind==OPPOSITE_SPIN)|(kind==KAPPA))
                one = np.flatnonzero(kind==ONE_BODY)
                ident = np.flatnonzero(kind==IDENTITY)
                if pair.size:
                    b[pair] = self._apply_rows(w[pair],ch.row[ixs[pair]],'fb')
                if one.size:
                    b[one] = self._apply_one_body_fb(w[one],ch.spin[ixs[one]],ch.k[ixs[one]])
                if ident.size:
                    b[ident] = 1.-self.force_bias_constant(w[ident])/self.force_bias.c0
        return self._check_finite(w,b)

    def _check_finite(self,w,b):
        """A walker whose b, orbitals or S are no longer finite (near the node the force-bias
        factors and S diverge) is flagged in nonfinite, counted in nonfinite_failures, gets
        b = 0 and weight 0, instead of spreading nan or stopping the run."""
        ok = np.isfinite(b)&np.all(np.isfinite(self.phi[w]),axis=(1,2))
        for S in self.overlap_inverses():
            ok &= np.all(np.isfinite(S[w]),axis=(1,2))
        if not np.all(ok):
            self.remove_nonfinite(w[~ok])
            b = np.where(ok,b,0.)
        return b

    def remove_nonfinite(self,walkers):
        """Flag walkers whose state or weight stopped being finite (nonfinite), count the live
        ones (nonfinite_failures) and set their weight to 0."""
        bad = np.asarray(walkers,dtype=np.int64)
        self.nonfinite_failures += int(np.count_nonzero(self.weight[bad]!=0.))       # live walkers only
        self.nonfinite[bad] = True
        self.weight[bad] = 0.

    def _apply_rows(self,w,rows,mode,update=True):
        """Table rows on walkers w: mode 'plain' (amplitudes d_eff) or 'fb' (force bias; KAPPA rows
        use the kappa kernel)."""
        ham = self.ham
        b = np.ones(rows.size)
        key = ham.kind[rows]*9+(ham.spin[rows,0]+1)*3+(ham.spin[rows,1]+1)
        for value in np.unique(key):
            sel = np.flatnonzero(key==value)
            r = rows[sel]
            kind = ham.kind[r[0]]
            spins = [int(ham.spin[r[0],0])]+([int(ham.spin[r[0],1])] if ham.spin[r[0],1]>=0 else [])
            legs = []
            for j,s in enumerate(spins):
                bix,mode_j = ham.bix[r],ham.mode[r,j]
                x = ham.basis_host[bix,:,mode_j]                       # (n, M)
                Bx = self.trial.rot_basis[s][bix,:,mode_j]             # (n, n_frame) = B_s^T x
                d = ham.d_eff[r,j] if mode=='plain' else ham.d[r,j]
                legs.append((s,x,Bx,d))
            leg_mode = 'kappa' if (mode=='fb' and kind==KAPPA) else mode
            b[sel] = self._kernel(w[sel],legs,leg_mode,update)
        return b

    def _h_prime(self,G):
        """h'_s(Phi) = h1_s + h_mf,s(Phi) (n, 2, M, M) from the walkers' G."""
        fb,trial = self.force_bias,self.trial
        if fb.needs_mode_densities(self.method):
            rho,Lb = trial.mode_densities(G),None
        else:
            rho,Lb = None,trial.Lbar(G)
        h_mf,_,_ = fb.mean_field_from(rho=rho,Lb=Lb,method=self.method,matrices=True)
        return fb.h1[None]+h_mf

    def _one_body_legs(self,h_prime,spin,k):
        """Leg (x_k, B_s^T x_k, d_k) of the one-body channel (spin, k[n]) of each walker."""
        _,X,_,d = self.force_bias.one_body_spectrum(h_prime,spins=(spin,))
        n = np.arange(h_prime.shape[0])
        x = X[n,spin,:,k]                                              # (n, M) column k
        return x,np.einsum('pi,wp->wi',self.trial.B_spin[spin],x),d[n,spin,k]

    def _apply_one_body_fb(self,w,spin,k,update=True):
        h_prime = self._h_prime(self.half_greens(w))
        b = np.full(w.size,np.nan)                         # nan: h' not finite (flagged by propagate)
        finite = np.all(np.isfinite(h_prime),axis=(1,2,3))
        for s in np.unique(spin):
            sel = np.flatnonzero((spin==s)&finite)
            if not sel.size:
                continue
            try:
                x,Bx,d = self._one_body_legs(h_prime[sel],int(s),k[sel])
            except np.linalg.LinAlgError:                  # eigh did not converge for some walker
                ok = []
                for n in sel:
                    try:
                        self.force_bias.one_body_spectrum(h_prime[n:n+1],spins=(int(s),))
                        ok.append(n)
                    except np.linalg.LinAlgError:
                        pass
                sel = np.array(ok,dtype=np.int64)
                if not sel.size:
                    continue
                x,Bx,d = self._one_body_legs(h_prime[sel],int(s),k[sel])
            b[sel] = self._kernel(w[sel],[(int(s),x,Bx,d)],'fb',update)
        return b

    def _kernel(self,w,legs,mode,update=True):
        """One channel per walker w[n]; legs [(spin, x (n, M), B_s^T x (n, n_frame), d (n,))].
        Returns b (n,); with update, changes C and S (module docstring)."""
        n = w.size
        b = np.ones(n)
        S_all = self.overlap_inverses()
        frames = {}
        for j,leg in enumerate(legs):
            frames.setdefault(self._frame(leg[0])[0],[]).append(j)
        C_updates = []
        for f,J in frames.items():
            S = S_all[f]
            Sw = S[w]
            nf,k = Sw.shape[1],len(J)
            vC = np.zeros((n,k,nf))
            Bv = np.empty((n,nf,k))
            d = np.empty((n,k))
            xC = []
            for a,j in enumerate(J):
                s,x,Bx,dj = legs[j]
                cols = self._frame(s)[1]
                xC.append(np.einsum('wp,wpi->wi',x,self.spin_orbitals(s)[w]))
                vC[:,a,cols] = xC[-1]
                Bv[:,:,a] = Bx
                d[:,a] = dj
            SBv = Sw@Bv
            rho = vC@SBv                                               # (n, k, k)
            eye = np.eye(k)
            with np.errstate(divide='ignore',invalid='ignore'):
                if mode=='plain':
                    A = eye+d[:,:,None]*rho
                    Dm,amp,fj = d,d,None
                elif mode=='fb':
                    diag = np.einsum('wjj->wj',rho)
                    fj = 1.-d*diag
                    A = eye+d[:,:,None]*(rho-diag[:,:,None]*eye)
                    Dm,amp = d,d/fj
                elif mode=='kappa':
                    r,dd = rho[:,0,0],d[:,0]**2
                    fj = (1.-dd*r*r)[:,None]
                    A = (1.-dd*r*(1.-r))[:,None,None]
                    Dm = (dd*(2.*r-1.))[:,None]
                    amp = Dm/fj
                else:
                    raise ValueError(f'unknown kernel mode {mode!r}')
            b *= np.linalg.det(A)
            if not update:
                continue
            m = _solve(A,Dm[:,:,None]*eye)                             # (I + D rho)^-1 D
            S[w] = Sw-SBv@m@(vC@Sw)
            for a,j in enumerate(J):
                C_updates.append((legs[j][0],legs[j][1],amp[:,a],xC[a],j,None if fj is None else fj[:,a]))
        for s,x,amp,xc,j,fj in C_updates:
            C = self.spin_orbitals(s)
            C[w] += x[:,:,None]*(amp[:,None]*xc)[:,None,:]
            self.last_amp[w,j] = amp
            if fj is not None:
                self.last_f[w,j] = fj
        return b

    # ------------------------------------------------------------------ diagnostics
    def all_ratios(self):
        """b_i(Phi) of every channel i of self.channels for every walker, (nw, n), without changing
        the walkers (a diagnostic for tests: sum_i prob_i b_i, see the module docstring)."""
        ch = self.channels
        nw,n = self.nwalkers,ch.n
        out = np.empty((nw,n))
        W = np.arange(nw)
        table = np.flatnonzero(ch.row>=0)
        if table.size:
            w_rep = np.repeat(W,table.size)
            rows = np.tile(ch.row[table],nw)
            out[:,table] = self._apply_rows(w_rep,rows,'fb' if ch.force_bias else 'plain',update=False).reshape(nw,table.size)
        if not ch.force_bias:
            return out
        h_prime = self._h_prime(self.half_greens())
        for s in self.force_bias.spins:
            for kk in range(self.force_bias.M):
                i = np.flatnonzero((ch.spin==s)&(ch.k==kk))[0]
                x,Bx,d = self._one_body_legs(h_prime,s,np.full(nw,kk))
                out[:,i] = self._kernel(W,[(s,x,Bx,d)],'fb',update=False)
        out[:,ch.kind==IDENTITY] = (1.-self.force_bias_constant()/self.force_bias.c0)[:,None]
        return out

    # ------------------------------------------------------------------ stabilization and i/o
    def reortho(self,trial=None,thresh=1e-3,walkers=None):
        """QR of each walker's orbitals (all, or only the walkers given), then S again (once
        built). A walker with some |R_ii| < thresh is flagged in qr_failed, counted in
        qr_failures and its weight set to 0. Returns the flags (nw,) of this call."""
        w = np.arange(self.nwalkers) if walkers is None else np.asarray(walkers,dtype=np.int64).reshape(-1)
        failed = np.zeros(self.nwalkers,dtype=bool)
        if w.size:
            for block in self._orbital_blocks():
                Q,bad = qr(block[w],thresh)
                block[w] = Q
                failed[w] |= bad
        self.qr_failed = failed
        if np.any(failed):
            self.qr_failures += int(np.count_nonzero(failed&(self.weight!=0.)))       # live walkers only
            self.weight[failed] = 0.
        trial = self.trial if trial is None else trial
        if trial is not None and self.trial is not None and w.size:
            self.compute_S(trial,None if walkers is None else w)
        return failed

    def save(self,comm,dirname):
        RANK,SIZE = comm.rank,comm.size
        if RANK>0:
            obj = to_host(self.phi),to_host(self.weight)
            comm.send(obj,0)
            return
        phi = [to_host(self.phi)] + ([None] * (SIZE-1))
        weights = [to_host(self.weight)] + ([None] * (SIZE-1))
        for r in range(1,SIZE):
            phi[r],weights[r] = comm.recv(source=r)
        np.savez_compressed(f'{dirname}/walkers.npz',
                phi=np.concatenate(phi,axis=0),
                weights=np.concatenate(weights,axis=0))

    def load(self,comm,dirname):
        data = np.load(f'{dirname}/walkers.npz')
        phi = data['phi']
        weights = data['weights']
        RANK,SIZE = comm.rank,comm.size

        nw = weights.size
        b,r = nw//SIZE,nw%SIZE
        counts = np.array([b]*SIZE)
        if r>0:
            counts[:r] += 1
        counts = np.cumsum(counts)
        start = 0 if RANK==0 else counts[RANK-1]
        stop = counts[RANK]
        print(f'RANK={RANK},start={start},stop={stop}')
        self.phi = np.asarray(phi[start:stop])
        self.weight = np.asarray(weights[start:stop])

    def reortho_batched(self):
        pass
