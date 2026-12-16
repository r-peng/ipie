"""FB2 (force-bias roadmap): the force-bias algebra of ipie.hamiltonians.force_bias.

* Exactness in Fock space for arbitrary Pbar (the identities hold for any scalars rho_bar):
    sum_pairs a scale U(amp_L)U(amp_R) + sum_{k,s} (1/tau1) f_k U(d_k/f_k) + a0 I = Lambda I - H
  for every policy, Cholesky shift (none, median, split), fold and KAPPA, both mean-field
  methods, `rotation`, static one-body shifts, tied mu, files, Hubbard, GHF walkers on all
  S_z sectors (tied mu), and truncated tables (against H minus the dropped terms), including
  files whose truncation drops single branches of a split quartet (the l_bar term).
* Closed-form mean fields equal the generic channel sum.
* With mixed Pbar from a determinant pair: c from the trace equals the general c, and
  E_L - c(Phi) = sum_ch W Cov(a, b) (Wick), = 1/2 sum_gs [Tr(L'^2 P) - Tr(L'P L'P)] for hybrid KAPPA.
* Dense determinants: every channel's ratio <T|U'_i|Phi>/<T|Phi> is 1 + d_L d_R Cov(a, b)
  (eqs. 89-91; one-body channels: 1), and sum_i a_i ratio_i + a0 = Lambda - E_L (UHF and GHF).
"""
import numpy as np
import pytest

from ipie.hamiltonians.sor_base import QCSOR, HubbardSOR, KAPPA, SAME_SPIN, OPPOSITE_SPIN
from ipie.hamiltonians.force_bias import ForceBias, spin_blocks
from ipie.hamiltonians.tests.fock_oracle import Fock, problem, random_shift, dropped_rows, optimized_files, file_options
from ipie.qmc.tests.lafqmc_golden import golden

pytestmark = pytest.mark.unit

C0 = 3.

# ============================================================================ helpers

def random_pbar(M,seed,w=2,scale=.4):
    return np.random.RandomState(seed).uniform(-scale,scale,(w,2,M,M))

class Operators:
    """The force-bias channel operators of one walker in Fock space."""

    def __init__(self,F,fb):
        self.F,self.fb = F,fb
        self._rho = {}

    def density(self,x,s,key=None):
        if key is None:
            return self.F.density(x,s)
        if key not in self._rho:
            self._rho[key] = self.F.density(x,s)
        return self._rho[key]

    def pair(self,state,w,n,form='map'):
        fb,F = self.fb,self.F
        X = fb.X[fb.leg_basis[n]]
        (sa,sb),(ma,mb) = fb.leg_spin[n],fb.leg_mode[n]
        Ra = self.density(X[:,ma],sa,(fb.leg_basis[n],sa,ma))
        Rb = self.density(X[:,mb],sb,(fb.leg_basis[n],sb,mb))
        rho_a,rho_b = fb.leg_densities(state.rho[w:w+1])
        if form=='map':
            scale,ampL,ampR = fb.pair_maps(rho_a[0,n:n+1],rho_b[0,n:n+1],rows=[n])
            return scale[0]*(F.I+ampL[0]*Ra)@(F.I+ampR[0]*Rb)
        dL,dR = fb.leg_d[n]
        return (F.I+dL*(Ra-rho_a[0,n]*F.I))@(F.I+dR*(Rb-rho_b[0,n]*F.I))

    def total(self,state,w=0):
        fb,F = self.fb,self.F
        G = state.a0[w]*F.I
        for n in range(fb.pair_ix.size):
            G = G+fb.pair_a[n]*self.pair(state,w,n)
        for s in fb.spins:
            f,amp = fb.one_body_maps(state.d[w,s],state.rho_k[w,s])
            for k in range(fb.M):
                G = G+(1./fb.tau1)*f[k]*(F.I+amp[k]*F.density(state.X[w,s][:,k],s))
        return G

def assert_fb_exact(fb,F,H,Pbar,method='auto',tol=1e-10):
    st = fb.evaluate(Pbar,method)
    ops = Operators(F,fb)
    for w in range(Pbar.shape[0]):
        X = ops.total(st,w)+H
        lam = np.trace(X)/X.shape[0]
        res = np.linalg.norm(X-lam*F.I)/np.linalg.norm(X)
        assert res<tol,f'walker {w}: the force-bias channels are not Lambda - H (residual {res:.2e})'
        assert abs(lam-fb.Lambda)<tol*max(1.,abs(lam)),f'Lambda {fb.Lambda} vs measured {lam}'
    return st

def native(nelec,shift,diagonal,M=4,r=3,seed=5,**kw):
    h,chol = problem(M,r,seed)
    cs = random_shift(r,seed,True) if shift=='split' else shift
    kw.setdefault('thresh',None)
    return QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,cholesky_shift=cs,diagonal=diagonal,**kw),h,chol

# ============================================================================ exactness for arbitrary Pbar

SECTORS = [(1,1),(2,0),(2,1),(1,0),(2,2)]

@pytest.mark.parametrize('nelec',SECTORS)
@pytest.mark.parametrize('shift',[None,'median','split'])
@pytest.mark.parametrize('diagonal',['fold','kappa'])
@pytest.mark.parametrize('method',['generic','closed'])
def test_exact_native(nelec,shift,diagonal,method):
    ham,h,chol = native(nelec,shift,diagonal)
    fb = ForceBias(ham,C0)
    F = Fock(4,nelec)
    assert_fb_exact(fb,F,F.H_cholesky(h,chol),random_pbar(4,1),method)

@pytest.mark.parametrize('nelec',[(1,1),(2,1)])
@pytest.mark.parametrize('variant',['rotation','midpoint','pair_mu','tie_mu','per_factor'])
def test_exact_variants(nelec,variant):
    kw = {}
    if variant=='rotation':
        kw['uniform'] = 'rotation'
    if variant=='midpoint':
        kw['one_body_shift'] = 'midpoint'
    if variant=='pair_mu':
        kw['one_body_shift'] = (0.4,-0.3)
    h,chol = problem(4,3,7)
    tau2 = [0.03,0.05,0.08] if variant=='per_factor' else 0.05
    ham = QCSOR.from_cholesky(h,chol,nelec,0.1,tau2,cholesky_shift='median',diagonal='kappa',thresh=None,**kw)
    fb = ForceBias(ham,C0,tie_mu=(variant=='tie_mu'))
    F = Fock(4,nelec)
    st = assert_fb_exact(fb,F,F.H_cholesky(h,chol),random_pbar(4,2))
    if variant=='tie_mu':
        assert np.array_equal(st.mu[:,0],st.mu[:,1])

def test_delta_rho_form():
    """scale U(amp_L) U(amp_R) equals (I + d_L delta_rho_a)(I + d_R delta_rho_b), KAPPA included."""
    ham,h,chol = native((2,1),'split','kappa')
    fb = ForceBias(ham,C0)
    F = Fock(4,(2,1))
    st = fb.evaluate(random_pbar(4,3,w=1))
    ops = Operators(F,fb)
    rows = list(np.flatnonzero(fb.pair_kappa)[:6])+list(np.flatnonzero(~fb.pair_kappa)[:10])
    for n in rows:
        np.testing.assert_allclose(ops.pair(st,0,n,'map'),ops.pair(st,0,n,'delta'),atol=1e-12)

@pytest.mark.parametrize('nelec',[(1,1),(2,1),(2,2)])
def test_exact_hubbard(nelec):
    rng = np.random.RandomState(4)
    h = rng.rand(4,4)*2-1
    h = .5*(h+h.T)
    ham = HubbardSOR.from_hubbard(h,4.,nelec,0.1,0.05,thresh=None)
    fb = ForceBias(ham,C0)
    F = Fock(4,nelec)
    for method in ('generic','closed'):
        assert_fb_exact(fb,F,F.H_hubbard(h,4.),random_pbar(4,5),method)

@pytest.fixture(scope='module')
def files(tmp_path_factory):
    return optimized_files(tmp_path_factory.mktemp('fb2_files'))

@pytest.mark.parametrize('name',['tied','split','unshifted','ab_only','aa_only','per_factor','unit'])
@pytest.mark.parametrize('diagonal',['fold','kappa'])
def test_exact_files(files,name,diagonal):
    path,nelec,h,chol = files[name]
    ham = QCSOR.from_file(path,nelec=nelec,thresh=None,diagonal=diagonal,**file_options(name))
    fb = ForceBias(ham,C0)
    M = h.shape[0]
    F = Fock(M,nelec)
    for method in ('generic','closed'):
        assert_fb_exact(fb,F,F.H_cholesky(h,chol),random_pbar(M,6),method)

@pytest.mark.parametrize('shift',[None,'median'])
@pytest.mark.parametrize('diagonal',['fold','kappa'])
def test_ghf_all_sectors_with_tied_mu(shift,diagonal):
    """hybrid with a tied (or no) shift and tie_mu is exact on every S_z sector of N electrons."""
    ham,h,chol = native((2,1),shift,diagonal)
    fb = ForceBias(ham,C0,tie_mu=True)
    F = Fock(4,(2,1),sector=False)
    assert_fb_exact(fb,F,F.H_cholesky(h,chol),random_pbar(4,7))

def test_ghf_needs_tied_mu():
    """With mu_up != mu_down the walk is exact only on the (N_up, N_down) sector (roadmap D8).

    With KAPPA channels the hybrid mean field sum_g Lbar'_g L'_g is the same for both spins,
    so h' and its midpoint are too (unshifted or tied shift); the fold self term differs by
    spin, which is the case that needs tie_mu."""
    ham,h,chol = native((2,1),None,'kappa')
    st = ForceBias(ham,C0).evaluate(random_pbar(4,7,w=2))
    np.testing.assert_allclose(st.h_prime[:,0],st.h_prime[:,1],atol=1e-14)
    ham,h,chol = native((2,1),None,'fold')
    fb = ForceBias(ham,C0,tie_mu=False)
    F = Fock(4,(2,1),sector=False)
    st = fb.evaluate(random_pbar(4,7,w=1))
    assert abs(st.mu[0,0]-st.mu[0,1])>1e-3
    X = Operators(F,fb).total(st,0)+F.H_cholesky(h,chol)
    lam = np.trace(X)/X.shape[0]
    assert np.linalg.norm(X-lam*F.I)>1e-6*np.linalg.norm(X)

# ============================================================================ truncation

def static_walk_hamiltonian(F,ham):
    """The operator the force-bias-off walk projects: Lambda I - sum_i a_i U_i (rho_bar = 0).
    FB1 showed it is H minus the dropped terms; with the force bias on the walk must project the
    same operator (roadmap D6)."""
    return ham.Lambda*F.I-F.G(ham)

@pytest.mark.parametrize('shift,diagonal',[(None,'fold'),('median','fold'),('median','kappa'),('split','kappa')])
def test_exact_native_truncated(shift,diagonal):
    nelec = (2,1)
    h,chol = problem(5,3,13)
    cs = random_shift(3,2,True) if shift=='split' else shift
    cut = QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,cholesky_shift=cs,diagonal=diagonal,thresh=1e-2)
    assert not cut.complete
    fb = ForceBias(cut,C0)
    assert not fb.has_closed_form
    F = Fock(5,nelec)
    H_walk = static_walk_hamiltonian(F,cut)
    assert np.linalg.norm(H_walk-F.H_cholesky(h,chol))>1e-6*np.linalg.norm(H_walk)   # truncation matters
    assert_fb_exact(fb,F,H_walk,random_pbar(5,8))

def test_exact_file_with_partly_truncated_quartets(files):
    """from_file truncation can drop single branches of a split quartet; l_bar keeps the walk exact."""
    path,nelec,h,chol = files['split']
    full = QCSOR.from_file(path,nelec=nelec,thresh=None)
    lam = full.chol_lam
    two = np.flatnonzero((full.kind==SAME_SPIN)|(full.kind==OPPOSITE_SPIN))
    value = np.abs(lam[full.spin[two,0],full.bix[two],full.mode[two,0]]*lam[full.spin[two,1],full.bix[two],full.mode[two,1]])
    quartet = {}
    for i,v in zip(two,value):
        m = tuple(sorted(full.mode[i]))
        if m[0]!=m[1]:
            quartet.setdefault((full.bix[i],m),[]).append(v)
    spread = [(max(v)-min(v),min(v),max(v)) for v in quartet.values() if len(v)==4]
    _,lo,hi = max(spread)
    thresh = .5*(lo+hi)
    cut = QCSOR.from_file(path,nelec=nelec,thresh=thresh)
    kept = {}
    for i in np.flatnonzero((cut.kind==SAME_SPIN)|(cut.kind==OPPOSITE_SPIN)):
        m = tuple(sorted(cut.mode[i]))
        if m[0]!=m[1]:
            kept[(cut.bix[i],m)] = kept.get((cut.bix[i],m),0)+1
    assert any(0<n<4 for n in kept.values()),'expected a partly truncated quartet'
    fb = ForceBias(cut,C0)
    F = Fock(4,nelec)
    rows = dropped_rows(full,cut)
    H_walk = F.H_cholesky(h,chol)+sum(full.a_raw[i]*(F.channel(full,i)-F.I) for i in rows)
    np.testing.assert_allclose(static_walk_hamiltonian(F,cut),H_walk,atol=1e-10)      # FB1's statement
    Pbar = random_pbar(4,9)
    st = assert_fb_exact(fb,F,H_walk,Pbar)
    assert np.max(np.abs(st.linear))>1e-6
    # l_bar is a constant: without it the channels sum to (Lambda - l_bar) I - H, not Lambda I - H.
    st.a0 = st.a0-st.linear
    X = Operators(F,fb).total(st,0)+H_walk
    lam = np.trace(X)/X.shape[0]
    assert abs(lam-fb.Lambda)>1e-8 and abs(lam-(fb.Lambda-st.linear[0]))<1e-10*fb.Lambda

# ============================================================================ closed forms

@pytest.mark.parametrize('nelec',[(1,1),(2,0),(2,1)])
@pytest.mark.parametrize('shift',[None,'median','split'])
@pytest.mark.parametrize('diagonal',['fold','kappa'])
def test_closed_equals_generic(nelec,shift,diagonal):
    ham,_,_ = native(nelec,shift,diagonal,M=5,seed=17)
    fb = ForceBias(ham,C0)
    assert fb.has_closed_form
    P = random_pbar(5,10,w=3)
    hg,eg,lg,_ = fb.mean_field(P,'generic')
    hc,ec,lc,_ = fb.mean_field(P,'closed')
    np.testing.assert_allclose(hc,hg,atol=1e-13)
    np.testing.assert_allclose(ec,eg,atol=1e-13)
    np.testing.assert_allclose(lg,0.,atol=1e-12)
    if shift is None or shift=='median':
        Lb = fb.Lbar(P)
        assert Lb.shape==(3,2,ham.nchol)

# ============================================================================ mixed Pbar from determinants

def determinant_pair(M,nelec,seed,ghf=False):
    rng = np.random.RandomState(seed)
    if ghf:
        N = sum(nelec)
        return golden.random_orthonormal(2*M,N,rng),golden.random_orthonormal(2*M,N,rng)
    def uhf():
        return np.concatenate([golden.random_orthonormal(M,nelec[0],rng),golden.random_orthonormal(M,nelec[1],rng)],axis=1)
    return uhf(),uhf()

def mixed_pbar(B,C,nelec,M,ghf=False):
    if ghf:
        return C@np.linalg.solve(B.T@C,B.T)
    nu = nelec[0]
    P = np.zeros((2,M,M))
    for s,(b,c) in enumerate([(B[:,:nu],C[:,:nu]),(B[:,nu:],C[:,nu:])]):
        if b.shape[1]:
            P[s] = c@np.linalg.solve(b.T@c,b.T)
    return P

def embed(x,s,M):
    out = np.zeros(2*M)
    out[s*M:(s+1)*M] = x
    return out

def covariances(fb,P_so,M):
    """Cov(a, b) of every pair channel from the spin-orbital mixed matrix (Wick)."""
    cov = np.zeros(fb.pair_ix.size)
    for n in range(fb.pair_ix.size):
        X = fb.X[fb.leg_basis[n]]
        xa = embed(X[:,fb.leg_mode[n,0]],fb.leg_spin[n,0],M)
        xb = embed(X[:,fb.leg_mode[n,1]],fb.leg_spin[n,1],M)
        if fb.pair_kappa[n]:
            r = xa@P_so@xa
            cov[n] = r*(1.-r)
        else:
            cov[n] = -(xb@P_so@xa)*(xa@P_so@xb)
    return cov

def apply(U_so,C,B,ghf,nelec,M):
    """<T|U Phi>/<T|Phi> for spin-orbital (block) U and orbitals in the code layout."""
    if ghf:
        return np.linalg.det(B.T@U_so@C)/np.linalg.det(B.T@C)
    nu = nelec[0]
    out = 1.
    for s,sl in enumerate([slice(0,nu),slice(nu,None)]):
        if C[:,sl].shape[1]:
            U = U_so[s*M:(s+1)*M,s*M:(s+1)*M]
            out *= np.linalg.det(B[:,sl].T@U@C[:,sl])/np.linalg.det(B[:,sl].T@C[:,sl])
    return out

CASES = [((2,1),None,'kappa',False),((2,1),'split','kappa',False),((1,1),'median','kappa',False),
         ((2,0),'median','kappa',False),((2,1),'median','fold',False),((2,1),None,'kappa',True),
         ((2,1),'median','fold',True)]

@pytest.mark.parametrize('nelec,shift,diagonal,ghf',CASES)
def test_local_energy_identities(nelec,shift,diagonal,ghf):
    M = 4
    ham,h,chol = native(nelec,shift,diagonal)
    fb = ForceBias(ham,C0,tie_mu=ghf)
    B,C = determinant_pair(M,nelec,31,ghf)
    P = mixed_pbar(B,C,nelec,M,ghf)
    Pb = spin_blocks(P,M)[None] if ghf else P[None]
    st = fb.evaluate(Pb)
    np.testing.assert_allclose(fb.constant_from_trace(Pb),st.c,rtol=1e-12,atol=1e-12)
    F = Fock(M,nelec,sector=not ghf)
    H = F.H_cholesky(h,chol)
    to_so = (lambda Y: golden.spin_orbital(Y)) if ghf else (lambda Y: golden.spin_orbital(Y,nelec[0]))
    E_L = golden.fock_local_energy(H,F.basis,to_so(B),[to_so(C)])[0]
    P_so = P if ghf else np.block([[P[0],np.zeros((M,M))],[np.zeros((M,M)),P[1]]])
    cov = covariances(fb,P_so,M)
    np.testing.assert_allclose(E_L-st.c[0],np.dot(fb.pair_W,cov),atol=1e-10)
    if not ghf and ham.decomp_type=='all' and diagonal=='kappa':
        Lp = np.einsum('gpa,sga,gqa->sgpq',ham.basis_host[:ham.nchol],ham.chol_lam,ham.basis_host[:ham.nchol])
        exch = .5*sum(np.trace(Lp[s,g]@Lp[s,g]@P[s])-np.trace(Lp[s,g]@P[s]@Lp[s,g]@P[s])
                      for s in (0,1) for g in range(ham.nchol))
        np.testing.assert_allclose(E_L-st.c[0],exch,atol=1e-10)

    # Each channel's ratio (eqs. 89-91) and the per-walker identity sum a_i ratio_i + a0 = Lambda - E_L.
    total = st.a0[0]
    rho_a,rho_b = fb.leg_densities(st.rho)
    scale,ampL,ampR = fb.pair_maps(rho_a[0],rho_b[0])
    for n in range(fb.pair_ix.size):
        X = fb.X[fb.leg_basis[n]]
        U = np.eye(2*M)
        for leg,amp in ((0,ampL[n]),(1,ampR[n])):
            x = embed(X[:,fb.leg_mode[n,leg]],fb.leg_spin[n,leg],M)
            U = U@(np.eye(2*M)+amp*np.outer(x,x))
        ratio = scale[n]*apply(U,C,B,ghf,nelec,M)
        dL,dR = fb.leg_d[n]
        assert abs(ratio-(1.+dL*dR*cov[n]))<1e-10*max(1.,abs(ratio))
        if ham.kind[fb.pair_ix[n]]==OPPOSITE_SPIN and not ghf:
            assert abs(ratio-1.)<1e-12
        total += fb.pair_a[n]*ratio
    for s in fb.spins:
        f,amp = fb.one_body_maps(st.d[0,s],st.rho_k[0,s])
        for k in range(M):
            x = embed(st.X[0,s][:,k],s,M)
            ratio = f[k]*apply(np.eye(2*M)+amp[k]*np.outer(x,x),C,B,ghf,nelec,M)
            assert abs(ratio-1.)<1e-10
            total += ratio/fb.tau1
    np.testing.assert_allclose(total,fb.Lambda-E_L,rtol=1e-12)

# ============================================================================ bookkeeping and input checks

def test_weights_and_channels():
    ham,_,_ = native((2,1),'split','kappa')
    fb = ForceBias(ham,C0)
    assert fb.pair_ix.size==np.count_nonzero(ham.kind!=0)
    np.testing.assert_allclose(fb.pair_W,ham.coupling[fb.pair_ix])
    np.testing.assert_allclose(fb.Lambda,fb.pair_a.sum()+2*ham.nbasis/ham.tau1+C0)
    kap = fb.pair_kappa
    np.testing.assert_array_equal(fb.leg_mode[kap,0],fb.leg_mode[kap,1])
    np.testing.assert_allclose(fb.leg_d[kap,1],-fb.leg_d[kap,0])
    aa,_,_ = native((2,0),'median','kappa')
    fa = ForceBias(aa,C0)
    assert fa.spins==(0,) and fa.one_body_weight==aa.nbasis/aa.tau1
    st = fa.evaluate(random_pbar(4,11,w=1))
    assert np.all(np.isnan(st.eps[:,1]))
    # h1 = h_eff when nothing was truncated.
    np.testing.assert_allclose(fb.h1,ham.h_eff,atol=1e-13)

def test_input_checks():
    h,chol = problem(4,2,1)
    ham = QCSOR.from_cholesky(h,chol,None,0.1,0.05)
    with pytest.raises(ValueError,match='nelec'):
        ForceBias(ham,C0)
    ham = QCSOR.from_cholesky(h,chol,(2,1),0.1,0.05,thresh=1e-2)
    for bad in (0.,-1.,np.inf):
        with pytest.raises(ValueError,match='c0'):
            ForceBias(ham,bad)
    fb = ForceBias(ham)
    with pytest.raises(ValueError,match='c0'):
        fb.Lambda
    assert fb.evaluate(random_pbar(4,1)).a0 is None
    if not ham.complete:
        with pytest.raises(ValueError,match='complete'):
            fb.mean_field(random_pbar(4,1),'closed')
    with pytest.raises(ValueError,match='method'):
        fb.mean_field(random_pbar(4,1),'other')
    with pytest.raises(ValueError,match='shape'):
        fb.evaluate(np.zeros((2,8,8)))
