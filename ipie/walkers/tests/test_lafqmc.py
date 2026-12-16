"""FB4 (force-bias roadmap): the LAFQMC walkers' channel kernels.

The reference is dense and built from FB1/FB2 pieces only (each tested against Fock space):
a channel's single-particle map (ham.rotation_matrix, or with the force bias ForceBias.pair_maps,
one_body_maps and the eigensystem of ForceBias.evaluate on the dense mixed matrix
C (B^T C)^-1 B^T), applied to the orbitals, with determinants recomputed from scratch.
For UHF walkers with UHF and GHF trials and GHF walkers with a GHF trial:

  * fast against dense: every channel, applied to a batch of walkers, gives the dense orbitals,
    S = (B^T C)^-1 and b = scale * <T|U(d') Phi>/<T|Phi> (or 1 - c(Phi)/c0 for the identity),
    force bias off (fold, KAPPA at rho_bar = 0, Hubbard, sectors (1,0) to (2,2)) and on
    (hybrid, ab_only, aa_only, Cholesky shifts, Hubbard, truncated tables, generic and closed);
  * closed forms (eqs. 89-91): b = 1 for one-body channels and for opposite-spin pairs with a
    UHF trial, b = 1 + d_L d_R Cov(a, b) for the other pairs and KAPPA (Wick);
  * per walker, sum_i (a_i/Lambda) b_i = 1 - (E_L - E0)/Lambda with the force bias and
    sum_i a_raw_i b_i = Lambda - (E_L - E0) without, with E_L from Fock space (native, Hubbard,
    files); for truncated tables both give the same E_L of the walk's operator (D6);
  * along a force-bias trajectory with QR: every b equals prod_j f_j times the ratio of the
    stored determinants (the sign bookkeeping of roadmap item 7), and S stays (B^T C)^-1;
  * channels, the QR failure flag, input checks, and a few steps of LAFQMC.propagate_walkers_bare.
The force-bias-off walk against the FB0 golden data is ipie/qmc/tests/test_lafqmc_golden.py.
"""
import numpy as np
import pytest

from ipie.hamiltonians.sor_base import QCSOR, HubbardSOR, ONE_BODY, SAME_SPIN, OPPOSITE_SPIN, KAPPA
from ipie.hamiltonians.force_bias import ForceBias, spin_blocks
from ipie.hamiltonians.tests.fock_oracle import Fock, problem, random_shift, optimized_files, file_options
from ipie.trial_wavefunction.lafqmc_single_det import SingleDet
from ipie.trial_wavefunction.lafqmc_single_det_ghf import SingleDetGHF
from ipie.walkers.lafqmc_uhf_walkers import UHFWalkers, Channels, IDENTITY, qr
from ipie.walkers.lafqmc_ghf_walkers import GHFWalkers
from ipie.qmc.tests.lafqmc_golden import golden

pytestmark = pytest.mark.unit

COMBOS = ('uhf_uhf','uhf_ghf','ghf_ghf')
C0 = 3.
NW = 3

# ============================================================================ setup

def random_states(M,nelec,seed,nw=NW):
    """UHF walkers (nw, M, N), GHF walkers (nw, 2M, N), UHF trial (M, N), GHF trial (2M, N)."""
    rng = np.random.RandomState(seed)
    na,nb = nelec
    def uhf():
        return np.concatenate([golden.random_orthonormal(M,na,rng),golden.random_orthonormal(M,nb,rng)],axis=1)
    return (np.array([uhf() for _ in range(nw)]),np.array([golden.random_orthonormal(2*M,na+nb,rng) for _ in range(nw)]),
            uhf(),golden.random_orthonormal(2*M,na+nb,rng))

def setup(ham,combo,nelec,seed,fb=None,method='auto'):
    M = ham.nbasis
    st = random_states(M,nelec,seed)
    walkers_type,trial_type = combo.split('_')
    trial = SingleDet(st[2],nelec,M) if trial_type=='uhf' else SingleDetGHF(st[3],nelec,M)
    trial.build(ham,fb)
    cls = UHFWalkers if walkers_type=='uhf' else GHFWalkers
    walkers = cls(np.zeros((M,M)),nelec[0],nelec[1],M,NW,None)
    walkers.phi = np.array(st[0] if walkers_type=='uhf' else st[1],copy=True)
    walkers.build(trial,fb,method)
    return walkers,trial

def cholesky(nelec,name,M=4,seed=5,thresh=None,E0=0.):
    h,chol = problem(M,3,seed)
    kw = {'fold':{},'kappa':dict(diagonal='kappa'),'median_kappa':dict(cholesky_shift='median',diagonal='kappa'),
          'split_fold':dict(cholesky_shift=random_shift(3,seed,True)),
          'split_kappa':dict(cholesky_shift=random_shift(3,seed,True),diagonal='kappa')}[name]
    return QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,thresh=thresh,E0=E0,**kw),h,chol

def hubbard(nelec,M=4,seed=4,**kw):
    rng = np.random.RandomState(seed)
    h = rng.rand(M,M)*2-1
    h = .5*(h+h.T)
    return HubbardSOR.from_hubbard(h,4.,nelec,0.1,0.05,thresh=None,**kw),h

# ============================================================================ dense reference

def so_block(phi,nup,M,ghf):
    """Code-layout orbitals -> (2M, N) spin-orbital matrix [up block; down block]."""
    if ghf:
        return np.array(phi,copy=True)
    out = np.zeros((2*M,phi.shape[1]))
    out[:M,:nup] = phi[:,:nup]
    out[M:,nup:] = phi[:,nup:]
    return out

def embed(U,M):
    out = np.eye(2*M)
    for s,Us in enumerate(U):
        if Us is not None:
            out[s*M:(s+1)*M,s*M:(s+1)*M] = Us
    return out

def leg_map(M,legs):
    """[U_up, U_down] = prod_j (I + amp_j x_j x_j^T) on spin s_j, in leg order."""
    U = [np.eye(M),np.eye(M)]
    for s,x,amp in legs:
        U[s] = U[s]@(np.eye(M)+amp*np.outer(x,x))
    return U

class Dense:
    """Walker w's state as dense matrices, and one channel applied to it."""

    def __init__(self,walkers,w):
        self.walkers = walkers
        trial = walkers.trial
        self.M,self.nup = walkers.nbasis,walkers.nup
        self.ghf_walker = isinstance(walkers,GHFWalkers)
        self.ghf_trial = trial.frame=='ghf'
        self.B = so_block(np.concatenate(trial.get_psi(),axis=0) if self.ghf_trial else np.concatenate(trial.psi,axis=1),
                          self.nup,self.M,self.ghf_trial)
        self.C = so_block(walkers.phi[w],self.nup,self.M,self.ghf_walker)

    def pbar(self,C=None):
        C = self.C if C is None else C
        return C@np.linalg.solve(self.B.T@C,self.B.T)

    def overlap(self,C):
        return np.linalg.det(self.B.T@C)

    def state(self):
        fb = self.walkers.force_bias
        return fb.evaluate(spin_blocks(self.pbar(),self.M)[None],self.walkers.method)

    def step(self,i):
        """(C', b): channel i of walkers.channels."""
        walkers = self.walkers
        ch,ham,fb,M = walkers.channels,walkers.ham,walkers.force_bias,self.M
        if not ch.force_bias:
            C2 = embed(ham.rotation_matrix(ch.row[i]),M)@self.C
            return C2,self.overlap(C2)/self.overlap(self.C)
        P = self.pbar()
        if ch.kind[i]==IDENTITY:
            return self.C.copy(),1.-self.state().c[0]/fb.c0
        if ch.kind[i]==ONE_BODY:
            st = self.state()
            s,k = ch.spin[i],ch.k[i]
            x = st.X[0,s][:,k]
            f,amp = fb.one_body_maps(st.d[0,s,k],st.rho_k[0,s,k])
            C2 = embed(leg_map(M,[(s,x,amp)]),M)@self.C
            return C2,f*self.overlap(C2)/self.overlap(self.C)
        n = i                                                    # pair channels come first
        X = fb.X[fb.leg_basis[n]]
        (sa,sb),(ma,mb) = fb.leg_spin[n],fb.leg_mode[n]
        xa,xb = X[:,ma],X[:,mb]
        rho_a = xa@P[sa*M:(sa+1)*M,sa*M:(sa+1)*M]@xa
        rho_b = xb@P[sb*M:(sb+1)*M,sb*M:(sb+1)*M]@xb
        scale,ampL,ampR = fb.pair_maps(np.array([rho_a]),np.array([rho_b]),rows=[n])
        C2 = embed(leg_map(M,[(sa,xa,ampL[0]),(sb,xb,ampR[0])]),M)@self.C
        return C2,scale[0]*self.overlap(C2)/self.overlap(self.C)

    def S_of(self,C):
        """(B^T C)^-1 per frame: [Sa, Sb] (UHF trial) or [S]."""
        if self.ghf_trial:
            return [np.linalg.inv(self.B.T@C)]
        M,nu = self.M,self.nup
        return [np.linalg.inv(self.B[:M,:nu].T@C[:M,:nu]),np.linalg.inv(self.B[M:,nu:].T@C[M:,nu:])]

def get_state(walkers):
    return [walkers.phi.copy()]+[S.copy() for S in walkers.overlap_inverses()]

def set_state(walkers,state):
    walkers.phi = state[0].copy()
    if walkers.trial.frame=='uhf':
        walkers.Sa,walkers.Sb = state[1].copy(),state[2].copy()
    else:
        walkers.S = state[1].copy()

def check_every_channel(walkers,rtol=1e-10):
    """Each channel on a batch of walkers (a different channel per walker) against Dense."""
    n = walkers.channels.n
    for start in range(0,n,NW):
        ixs = np.arange(start,start+NW)%n
        before = get_state(walkers)
        dense = [Dense(walkers,w) for w in range(NW)]
        b = walkers.propagate(ixs)
        for w,i in enumerate(ixs):
            C2,b_ref = dense[w].step(i)
            what = f'channel {i} (kind {walkers.channels.kind[i]}), walker {w}'
            assert abs(b[w]-b_ref)<=rtol*max(1.,abs(b_ref)),f'{what}: b {b[w]} vs {b_ref}'
            C_fast = so_block(walkers.phi[w],walkers.nup,walkers.nbasis,dense[w].ghf_walker)
            np.testing.assert_allclose(C_fast,C2,rtol=rtol,atol=rtol*max(1.,np.abs(C2).max(initial=0.)),err_msg=what)
            for S_fast,S_ref in zip(walkers.overlap_inverses(),dense[w].S_of(C2)):
                np.testing.assert_allclose(S_fast[w],S_ref,rtol=1e-8,atol=1e-8*max(1.,np.abs(S_ref).max(initial=0.)),err_msg=what)
        set_state(walkers,before)

# ============================================================================ fast against dense

OFF_CASES = [('chol',(1,0),'fold'),('chol',(2,0),'fold'),('chol',(1,1),'fold'),('chol',(2,1),'fold'),('chol',(2,2),'fold'),
             ('chol',(2,1),'kappa'),('chol',(2,1),'split_kappa'),('hubbard',(1,1),None),('hubbard',(2,1),None)]

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('source,nelec,name',OFF_CASES)
def test_kernels_force_bias_off(combo,source,nelec,name):
    ham = cholesky(nelec,name)[0] if source=='chol' else hubbard(nelec)[0]
    walkers,_ = setup(ham,combo,nelec,11)
    assert walkers.channels.n==ham.nterms
    check_every_channel(walkers)

ON_CASES = [((2,1),'fold','auto'),((2,1),'kappa','auto'),((2,1),'kappa','generic'),((2,1),'median_kappa','closed'),
            ((2,1),'split_kappa','auto'),((2,1),'split_fold','generic'),((1,1),'kappa','auto'),((1,1),'fold','closed'),
            ((2,0),'kappa','auto'),((2,0),'fold','closed'),((2,2),'median_kappa','auto')]

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('nelec,name,method',ON_CASES)
def test_kernels_force_bias_on(combo,nelec,name,method):
    if combo=='ghf_ghf' and nelec==(2,0):
        pytest.skip("aa_only needs S_z eigenstates (D8): c(Phi) from traces assumes Tr Pbar_s = N_s")
    ham,_,_ = cholesky(nelec,name)
    fb = ForceBias(ham,C0,tie_mu=(combo=='ghf_ghf'))
    walkers,_ = setup(ham,combo,nelec,12,fb,method)
    check_every_channel(walkers)

@pytest.mark.parametrize('combo',COMBOS)
def test_kernels_force_bias_on_hubbard(combo):
    ham,_ = hubbard((2,1))
    walkers,_ = setup(ham,combo,(2,1),13,ForceBias(ham,C0,tie_mu=(combo=='ghf_ghf')))
    check_every_channel(walkers)

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('name',['fold','kappa'])
def test_kernels_force_bias_on_truncated(combo,name):
    ham,_,_ = cholesky((2,1),name,M=5,seed=13,thresh=1e-2)
    assert not ham.complete
    fb = ForceBias(ham,C0,tie_mu=(combo=='ghf_ghf'))
    assert not fb.has_closed_form
    walkers,_ = setup(ham,combo,(2,1),14,fb)
    check_every_channel(walkers)

# ============================================================================ closed forms (eqs. 89-91)

def covariance(P,M,sa,xa,sb,xb,kappa):
    """Cov(rho_a, rho_b) from the spin-orbital mixed matrix (Wick)."""
    va,vb = np.zeros(2*M),np.zeros(2*M)
    va[sa*M:(sa+1)*M],vb[sb*M:(sb+1)*M] = xa,xb
    if kappa:
        r = va@P@va
        return r*(1.-r)
    return -(vb@P@va)*(va@P@vb)

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('nelec,name',[((2,1),'split_kappa'),((1,1),'kappa'),((2,0),'kappa')])
def test_closed_forms(combo,nelec,name):
    ham,_,_ = cholesky(nelec,name)
    fb = ForceBias(ham,C0,tie_mu=(combo=='ghf_ghf'))
    walkers,_ = setup(ham,combo,nelec,15,fb)
    ch = walkers.channels
    R = walkers.all_ratios()
    M = ham.nbasis
    for w in range(NW):
        P = Dense(walkers,w).pbar()
        for n in range(fb.pair_ix.size):
            X = fb.X[fb.leg_basis[n]]
            (sa,sb),(ma,mb) = fb.leg_spin[n],fb.leg_mode[n]
            dL,dR = fb.leg_d[n]
            ref = 1.+dL*dR*covariance(P,M,sa,X[:,ma],sb,X[:,mb],fb.pair_kappa[n])
            assert abs(R[w,n]-ref)<1e-10*max(1.,abs(ref))
            if ham.kind[fb.pair_ix[n]]==OPPOSITE_SPIN and combo=='uhf_uhf':
                assert R[w,n]==1.
        np.testing.assert_array_equal(R[w,ch.kind==ONE_BODY],1.)                  # eq. 89

# ============================================================================ sum_i a_i b_i and the local energy

def identity_check(walkers,E_L,E0,tol=1e-10):
    """Force bias on: sum_i (a_i/Lambda) b_i = 1 - (E_L - E0)/Lambda; off: sum_i a_i b_i = Lambda - (E_L - E0)."""
    ch = walkers.channels
    R = walkers.all_ratios()
    if ch.force_bias:
        np.testing.assert_allclose(R@(ch.weight/ch.Lambda),1.-(E_L-E0)/ch.Lambda,atol=tol)
        np.testing.assert_allclose(ch.weight.sum(),ch.Lambda,rtol=1e-13)
    else:
        np.testing.assert_allclose(R@ch.weight,ch.Lambda-(E_L-E0),rtol=tol,atol=tol*ch.Lambda)

def fock_energy(walkers,trial,H,nelec):
    F_basis = golden.configs(walkers.nbasis,nelec,sector=False)
    nup = walkers.nup
    tso = golden.spin_orbital(trial.psi if trial.frame=='ghf' else np.concatenate(trial.psi,axis=1),None if trial.frame=='ghf' else nup)
    so = [golden.spin_orbital(C) if isinstance(walkers,GHFWalkers) else golden.spin_orbital(C,nup) for C in walkers.phi]
    return golden.fock_local_energy(H,F_basis,tso,so)

ENERGY_CASES = [('chol',(2,1),'fold'),('chol',(2,1),'kappa'),('chol',(2,1),'median_kappa'),('chol',(2,1),'split_kappa'),
                ('chol',(1,1),'fold'),('chol',(1,1),'kappa'),('chol',(2,0),'fold'),('chol',(2,0),'kappa'),
                ('chol',(2,2),'median_kappa'),('hubbard',(2,1),None),('hubbard',(1,1),None)]

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('source,nelec,name',ENERGY_CASES)
@pytest.mark.parametrize('force_bias',[False,True])
def test_energy_identity(combo,source,nelec,name,force_bias):
    walkers_type = combo.split('_')[0]
    if walkers_type=='ghf' and (name in ('split_kappa',) or (source=='chol' and nelec in ((1,1),(2,0)))):
        pytest.skip('GHF walkers are exact only with hybrid and a tied shift (D8)')
    E0 = 0.7
    if source=='chol':
        ham,h,chol = cholesky(nelec,name,E0=E0)
        H = Fock(ham.nbasis,nelec,sector=False).H_cholesky(h,chol)
    else:
        ham,h = hubbard(nelec,E0=E0)
        H = Fock(ham.nbasis,nelec,sector=False).H_hubbard(h,4.)
    fb = ForceBias(ham,C0,tie_mu=(walkers_type=='ghf')) if force_bias else None
    walkers,trial = setup(ham,combo,nelec,16,fb)
    E_L = fock_energy(walkers,trial,H+E0*np.eye(H.shape[0]),nelec)
    np.testing.assert_allclose(walkers.local_energy()[0],E_L,rtol=1e-10,atol=1e-10)
    identity_check(walkers,E_L,E0)

@pytest.fixture(scope='module')
def files(tmp_path_factory):
    return optimized_files(tmp_path_factory.mktemp('fb4_files'))

@pytest.mark.parametrize('name',['tied','split','ab_only','aa_only','per_factor','unit'])
@pytest.mark.parametrize('diagonal',['fold','kappa'])
@pytest.mark.parametrize('force_bias',[False,True])
def test_energy_identity_files(files,name,diagonal,force_bias):
    path,nelec,h,chol = files[name]
    ham = QCSOR.from_file(path,nelec=nelec,thresh=None,diagonal=diagonal,**file_options(name))
    fb = ForceBias(ham,C0) if force_bias else None
    for combo in ('uhf_uhf','uhf_ghf'):
        walkers,trial = setup(ham,combo,nelec,17,fb)
        E_L = fock_energy(walkers,trial,Fock(ham.nbasis,nelec,sector=False).H_cholesky(h,chol),nelec)
        identity_check(walkers,E_L,0.)

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('name',['fold','kappa'])
def test_truncated_on_and_off_project_the_same_operator(combo,name):
    """D6: with a truncated table the force-bias walk uses the kept channels, so the local energy
    of the walk's operator, Lambda - sum_i a_i b_i, is the same with the force bias on and off."""
    ham,_,_ = cholesky((2,1),name,M=5,seed=13,thresh=1e-2)
    off,_ = setup(ham,combo,(2,1),18)
    on,_ = setup(ham,combo,(2,1),18,ForceBias(ham,C0,tie_mu=(combo=='ghf_ghf')))
    E_off = off.channels.Lambda-off.all_ratios()@off.channels.weight
    E_on = on.channels.Lambda*(1.-on.all_ratios()@on.channels.prob)
    np.testing.assert_allclose(E_on,E_off,rtol=1e-11,atol=1e-11)
    assert np.max(np.abs(E_off-off.local_energy()[0]))>1e-4                     # the truncation matters

# ============================================================================ trajectories

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('nelec,name',[((2,1),'kappa'),((2,1),'fold'),((1,1),'kappa')])
def test_force_bias_trajectory(combo,nelec,name):
    """60 steps with QR every 5: b = prod_j f_j * <T|U(d')Phi>/<T|Phi> of the stored determinants
    (identity: 1 - c/c0), S = (B^T C)^-1 throughout, and the orbitals stay a dense replay's."""
    if combo=='ghf_ghf' and nelec==(1,1):
        pytest.skip('GHF walkers: hybrid only (D8)')
    ham,_,_ = cholesky(nelec,name)
    fb = ForceBias(ham,C0,tie_mu=(combo=='ghf_ghf'))
    walkers,_ = setup(ham,combo,nelec,19,fb)
    ch = walkers.channels
    rng = np.random.RandomState(3)
    # Every kind equally often (the identity's own probability c0/Lambda is ~1e-3 here).
    kinds,count = np.unique(ch.kind,return_counts=True)
    p = 1./count[np.searchsorted(kinds,ch.kind)]
    p /= p.sum()
    seen = set()
    for step in range(1,61):
        if step%5==0:
            walkers.reortho()
            assert not walkers.qr_failed.any()
        ixs = rng.choice(ch.n,size=NW,p=p)
        dense = [Dense(walkers,w) for w in range(NW)]
        c = walkers.force_bias_constant()
        b = walkers.propagate(ixs)
        for w,i in enumerate(ixs):
            kind = ch.kind[i]
            seen.add(int(kind))
            C2,b_ref = dense[w].step(i)
            assert abs(b[w]-b_ref)<1e-9*max(1.,abs(b_ref)),f'step {step} walker {w} kind {kind}'
            C_fast = so_block(walkers.phi[w],walkers.nup,walkers.nbasis,dense[w].ghf_walker)
            np.testing.assert_allclose(C_fast,C2,rtol=1e-9,atol=1e-9*max(1.,np.abs(C2).max(initial=0.)))
            if kind==IDENTITY:
                assert abs(b[w]-(1.-c[w]/C0))<1e-12*max(1.,abs(b[w]))
                assert np.all(np.isnan(walkers.last_f[w]))
                continue
            f = walkers.last_f[w]
            f = np.prod(f[np.isfinite(f)])
            ratio = dense[w].overlap(C_fast)/dense[w].overlap(dense[w].C)
            assert abs(b[w]-f*ratio)<1e-9*max(1.,abs(b[w]))
        for S_fast,S_ref in zip(walkers.overlap_inverses(),Dense(walkers,0).S_of(so_block(walkers.phi[0],walkers.nup,walkers.nbasis,isinstance(walkers,GHFWalkers)))):
            np.testing.assert_allclose(S_fast[0],S_ref,rtol=1e-8,atol=1e-8*max(1.,np.abs(S_ref).max(initial=0.)))
    assert seen>={IDENTITY,ONE_BODY,KAPPA if name=='kappa' else OPPOSITE_SPIN}

def test_driver_steps():
    """LAFQMC.propagate_walkers_bare draws from walkers.channels, with and without the force bias."""
    ham,_,_ = cholesky((2,1),'kappa')
    for fb in (None,ForceBias(ham,C0)):
        walkers,trial = setup(ham,'uhf_uhf',(2,1),20,fb)
        prop = golden._Propagator(ham,trial,walkers)
        np.random.seed(1)
        for _ in range(10):
            b,ixs = prop.propagate_walkers_bare()
            assert b.shape==(NW,) and np.all(np.isfinite(b))
            np.testing.assert_array_equal(walkers.last_kind,walkers.channels.kind[ixs])

# ============================================================================ bookkeeping

def test_channels():
    ham,_,_ = cholesky((2,1),'kappa')
    off = Channels(ham)
    np.testing.assert_array_equal(off.row,np.arange(ham.nterms))
    p = np.fabs(np.asarray(ham.a))
    p /= p.sum()
    np.testing.assert_array_equal(off.prob,p)                                     # f0eda69's draws
    assert off.Lambda==ham.Lambda
    fb = ForceBias(ham,C0)
    on = Channels(ham,fb)
    P,M = fb.pair_ix.size,ham.nbasis
    assert on.n==P+2*M+1
    np.testing.assert_array_equal(on.row[:P],fb.pair_ix)
    assert set(on.kind[:P])=={SAME_SPIN,OPPOSITE_SPIN,KAPPA} and on.kind[-1]==IDENTITY
    np.testing.assert_array_equal(on.spin[P:P+2*M],np.repeat([0,1],M))
    np.testing.assert_array_equal(on.k[P:P+2*M],np.tile(np.arange(M),2))
    np.testing.assert_allclose(on.weight.sum(),fb.Lambda,rtol=1e-14)
    np.testing.assert_allclose(on.prob.sum(),1.,rtol=1e-14)
    assert on.weight_by_kind()['identity']==C0
    aa,_,_ = cholesky((2,0),'kappa')
    assert Channels(aa,ForceBias(aa,C0)).n==ForceBias(aa,C0).pair_ix.size+aa.nbasis+1   # spin up only

def test_propagate_subset():
    ham,_,_ = cholesky((2,1),'kappa')
    walkers,_ = setup(ham,'uhf_ghf',(2,1),21,ForceBias(ham,C0))
    before = get_state(walkers)
    i = np.array([0,walkers.channels.n-1])
    dense = Dense(walkers,2)
    b = walkers.propagate(i,walkers=[2,0])
    np.testing.assert_allclose(b[0],dense.step(0)[1],rtol=1e-12)
    np.testing.assert_array_equal(walkers.phi[1],before[0][1])                    # untouched
    np.testing.assert_array_equal(walkers.phi[0],before[0][0])                    # the identity
    with pytest.raises(ValueError,match='twice'):
        walkers.propagate([0,1],walkers=[1,1])
    with pytest.raises(ValueError,match='length'):
        walkers.propagate([0,1],walkers=[1])

def test_qr_failure_flag():
    ham,_,_ = cholesky((2,1),'fold')
    walkers,_ = setup(ham,'uhf_uhf',(2,1),22)
    walkers.weight = np.ones(NW)
    walkers.phi[1,:,1] = walkers.phi[1,:,0]+1e-6*walkers.phi[1,:,1]             # nearly dependent up orbitals
    failed = walkers.reortho()
    np.testing.assert_array_equal(failed,[False,True,False])
    np.testing.assert_array_equal(walkers.weight,[1.,0.,1.])
    assert walkers.qr_failures==1
    A = np.random.RandomState(0).rand(2,5,3)
    Q,bad = qr(A)
    R = Q.transpose(0,2,1)@A                                                      # A = Q R, R_ii > 0
    assert not bad.any() and np.all(np.einsum('wii->wi',R)>0) and np.allclose(np.tril(R,-1),0.)
    np.testing.assert_allclose(Q.transpose(0,2,1)@Q,np.broadcast_to(np.eye(3),(2,3,3)),atol=1e-14)

def test_singular_overlap_flag():
    """A walker at the node (B^T C singular) is flagged and killed instead of stopping the run."""
    ham,_,_ = cholesky((2,1),'fold')
    st = random_states(4,(2,1),24)
    psi = st[2].copy()
    psi[:,:2] = np.eye(4)[:,:2]                                                   # trial up orbitals e0, e1
    trial = SingleDet(psi,(2,1),4)
    trial.build(ham)
    walkers = UHFWalkers(np.zeros((4,4)),2,1,4,NW,None)
    walkers.phi = st[0].copy()
    walkers.phi[2,:,:2] = np.eye(4)[:,2:]                                         # walker 2's up orbitals e2, e3
    walkers.weight = np.ones(NW)
    walkers.build(trial)
    np.testing.assert_array_equal(walkers.singular,[False,False,True])
    np.testing.assert_array_equal(walkers.weight,[1.,1.,0.])
    assert walkers.singular_failures==1 and np.all(walkers.Sa[2]==0.)
    np.testing.assert_allclose(walkers.Sa[0],np.linalg.inv(trial.psi[0].T@walkers.phi[0,:,:2]),rtol=1e-12)
    walkers.compute_S()
    assert walkers.singular[2] and walkers.singular_failures==1                    # counted once: it is removed
    with pytest.raises(NotImplementedError,match='numpy only'):
        walkers.cast_to_cupy()

def test_input_checks():
    ham,_,_ = cholesky((2,1),'kappa')
    st = random_states(4,(2,1),23)
    trial = SingleDet(st[2],(2,1),4)
    walkers = UHFWalkers(np.zeros((4,4)),2,1,4,NW,None)
    walkers.phi = st[0].copy()
    with pytest.raises(ValueError,match='build the trial'):
        walkers.build(trial)
    trial.build(ham)
    fb = ForceBias(ham,C0)
    with pytest.raises(ValueError,match='same ForceBias'):
        walkers.build(trial,fb)
    trial.build(ham,ForceBias(ham))
    with pytest.raises(ValueError,match='c0'):
        walkers.build(trial,trial.force_bias)
    trial.build(ham,fb)
    with pytest.raises(ValueError,match='method'):
        walkers.build(trial,fb,'other')
    cut,_,_ = cholesky((2,1),'kappa',thresh=1e-2)
    fc = ForceBias(cut,C0)
    trial.build(cut,fc)
    with pytest.raises(ValueError,match='complete'):
        walkers.build(trial,fc,'closed')
    ghf = GHFWalkers(np.zeros((8,3)),2,1,4,NW,None)
    with pytest.raises(NotImplementedError):
        ghf.build(trial)
    other = UHFWalkers(np.zeros((4,4)),1,2,4,NW,None)
    with pytest.raises(ValueError,match='nelec'):
        other.build(trial)
    walkers.build(trial)
    with pytest.raises(ValueError,match='force_bias'):
        walkers.force_bias_constant()
