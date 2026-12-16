"""FB1 (force-bias roadmap): the flat-table decompositions of sor_base.

Exactness in Fock space, sum_i a_raw_i U_i = Lambda - H on the sector, for
  native Cholesky (QCSOR.from_cholesky): policy x Cholesky shift (none, median,
      tied, split) x diagonal (fold, kappa) x uniform x one-body shift;
  files (QCSOR.from_file): tied, split and unshifted shifts, ab_only and aa_only,
      fold and kappa, rebuilt one-body channels;
  Hubbard (HubbardSOR.from_hubbard);
  truncation (against H minus the dropped terms).
The oracle builds each channel from density operators (I + d rho_x) in Fock space,
a KAPPA channel literally as U(d)U(-d), independently of rotation_matrix, and is
cross-checked against the determinant oracle of the FB0 golden module.
Also: the constants (E_c, h_s, Lambda), the channel bookkeeping, the basis labels
and the input checks.
"""
import numpy as np
import pytest

from ipie.hamiltonians.sor_base import (
    QCSOR, HubbardSOR, ONE_BODY, SAME_SPIN, OPPOSITE_SPIN, KAPPA, KIND_NAMES,
)
from ipie.qmc.tests.lafqmc_golden import golden
from ipie.hamiltonians.tests.fock_oracle import (Fock, assert_exact, problem, random_shift, dropped_rows,
                                                 optimized_files, file_options, PER_FACTOR_TAU2, UNIT_MAX_AMPLITUDE)

pytestmark = pytest.mark.unit

# ============================================================================ the oracle itself

def test_oracle_matches_determinants():
    h,chol = problem(4,2,1)
    nelec = (2,1)
    ham = QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,diagonal='kappa',thresh=None)
    F = Fock(4,nelec)
    for ix in np.random.RandomState(0).choice(ham.nterms,12,replace=False):
        dense = golden.fock_rotation(ham.rotation_matrix(ix),F.basis,4)
        np.testing.assert_allclose(F.channel(ham,ix),dense,atol=1e-12)
    np.testing.assert_allclose(F.H_cholesky(h,chol),golden.fock_hamiltonian({'kind':'chol','h1e':h,'chol':chol},F.basis),atol=1e-12)

# ============================================================================ native Cholesky

SECTORS = [(1,1),(2,0),(2,1),(1,0),(2,2)]
SHIFTS = [None,'median','tied','split']

def _native(nelec,shift,diagonal,uniform,one_body_shift=None,M=4,r=3,seed=5,**kw):
    h,chol = problem(M,r,seed)
    cs = random_shift(r,seed,shift=='split') if shift in ('tied','split') else shift
    ham = QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,cholesky_shift=cs,diagonal=diagonal,uniform=uniform,
                              one_body_shift=one_body_shift,thresh=None,**kw)
    return ham,h,chol

@pytest.mark.parametrize('nelec',SECTORS)
@pytest.mark.parametrize('shift',SHIFTS)
@pytest.mark.parametrize('diagonal',['fold','kappa'])
def test_native_exact(nelec,shift,diagonal):
    ham,h,chol = _native(nelec,shift,diagonal,'coefficient')
    F = Fock(4,nelec)
    assert_exact(ham,F,F.H_cholesky(h,chol))
    assert (np.count_nonzero(ham.kind==KAPPA)>0)==(diagonal=='kappa')

@pytest.mark.parametrize('nelec',[(1,1),(2,0),(2,1),(1,0)])
@pytest.mark.parametrize('shift',[None,'tied'])
@pytest.mark.parametrize('diagonal',['fold','kappa'])
def test_native_exact_rotation(nelec,shift,diagonal):
    ham,h,chol = _native(nelec,shift,diagonal,'rotation')
    F = Fock(4,nelec)
    assert_exact(ham,F,F.H_cholesky(h,chol))

@pytest.mark.parametrize('one_body_shift',['midpoint',(0.3,-0.2),0.1])
@pytest.mark.parametrize('diagonal',['fold','kappa'])
def test_native_one_body_shift(one_body_shift,diagonal):
    nelec = (2,1)
    ham,h,chol = _native(nelec,'split',diagonal,'coefficient',one_body_shift=one_body_shift)
    F = Fock(4,nelec)
    assert_exact(ham,F,F.H_cholesky(h,chol))
    if one_body_shift=='midpoint':
        for s in (0,1):
            d = ham.d[(ham.kind==ONE_BODY)&(ham.spin[:,0]==s),0]
            assert abs(d.max()+d.min())<1e-12       # centred: largest |d| as small as it can be

def test_native_per_factor_tau2_and_tau_kappa():
    h,chol = problem(4,3,9)
    nelec = (2,1)
    ham = QCSOR.from_cholesky(h,chol,nelec,0.1,[0.03,0.05,0.08],diagonal='kappa',tau_kappa=[0.02,0.04,0.06],
                              cholesky_shift='median',thresh=None)
    assert_exact(ham,Fock(4,nelec),Fock(4,nelec).H_cholesky(h,chol))
    kappa = ham.kind==KAPPA
    np.testing.assert_allclose(ham.a_raw[kappa],1./np.array([0.02,0.04,0.06])[ham.bix[kappa]])
    lam = ham.chol_lam[ham.spin[kappa,0],ham.bix[kappa],ham.mode[kappa,0]]
    np.testing.assert_allclose(ham.coupling[kappa],.5*lam**2,atol=1e-15)       # a d^2 = lambda^2/2
    np.testing.assert_allclose(ham.d_eff[kappa,0],-ham.d[kappa,0]**2)

def test_no_nelec_is_exact_on_every_sector():
    h,chol = problem(4,2,3)
    ham = QCSOR.from_cholesky(h,chol,None,0.1,0.05,thresh=None)
    assert ham.decomp_type=='all' and ham.Lambda==ham.denom
    for nelec in [(1,0),(2,1),(1,2),(2,2)]:
        F = Fock(4,nelec)
        assert_exact(ham,F,F.H_cholesky(h,chol))

def test_shift_constants():
    h,chol = problem(4,3,11)
    nelec = (2,1)
    N = 3
    mu = random_shift(3,4,False)
    ham = QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,cholesky_shift=mu,thresh=None)
    np.testing.assert_allclose(ham.cholesky_energy,-.5*N*(N-1)*np.sum(mu**2),rtol=1e-12)
    np.testing.assert_allclose(ham.h_sigma[0],h+(N-1)*np.einsum('g,gpq->pq',mu,chol),atol=1e-13)
    np.testing.assert_allclose(ham.h_sigma[1],ham.h_sigma[0])
    np.testing.assert_allclose(ham.Lambda,ham.denom+ham.cholesky_energy)
    ell = np.linalg.eigvalsh(chol)
    np.testing.assert_allclose(ham.chol_lam,np.stack([ell-mu[:,None]]*2),atol=1e-13)
    # The energy integrals stay physical.
    L2 = np.einsum('gpr,grq->pq',chol,chol)
    np.testing.assert_allclose(np.asarray(ham.h1)[0],h-.5*L2,atol=1e-14)
    np.testing.assert_allclose(ham.v0[0],.5*L2,atol=1e-14)

def test_kinds_and_weights():
    ham,_,_ = _native((2,1),'split','kappa','coefficient')
    assert set(np.unique(ham.kind))=={ONE_BODY,SAME_SPIN,OPPOSITE_SPIN,KAPPA}
    np.testing.assert_allclose(sum(ham.weight_by_kind.values()),ham.denom,rtol=1e-14)
    np.testing.assert_allclose(np.asarray(ham.a).sum(),1.,rtol=1e-14)
    same = ham.kind==SAME_SPIN
    assert np.all(ham.spin[same,0]==ham.spin[same,1])
    opp = ham.kind==OPPOSITE_SPIN
    assert np.all((ham.spin[opp,0]==0)&(ham.spin[opp,1]==1))
    single = (ham.kind==ONE_BODY)|(ham.kind==KAPPA)
    assert np.all(ham.spin[single,1]==-1) and np.all(np.isnan(ham.d[single,1]))
    one = ham.kind==ONE_BODY
    assert np.all(ham.bix[one]>=ham.nchol) and np.all(ham.bix[~one]<ham.nchol)
    table = ham.term_table()
    assert set(table)>={'a','a_raw','kind','bix','spin','p','d','d_eff','coupling'}
    # The f0eda69 grouping: channels of one key (bix, spins) are contiguous.
    keys = list(zip(ham.bix,map(tuple,ham.spin)))
    starts = [k for i,k in enumerate(keys) if i==0 or keys[i-1]!=k]
    assert len(starts)==len(set(starts))

# ============================================================================ truncation

@pytest.mark.parametrize('shift,diagonal',[(None,'fold'),('median','fold'),('median','kappa'),('split','fold')])
def test_native_truncation(shift,diagonal):
    """Truncation drops whole sources (and one-body channels): the walk projects H minus them."""
    nelec = (2,1)
    h,chol = problem(5,3,13)
    cs = random_shift(3,2,True) if shift=='split' else shift
    kw = dict(cholesky_shift=cs,diagonal=diagonal)
    full = QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,thresh=None,**kw)
    cut = QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,thresh=2e-3,**kw)
    rows = dropped_rows(full,cut)
    assert 0<len(rows)<full.nterms
    two = [i for i in rows if full.kind[i] in (SAME_SPIN,OPPOSITE_SPIN)]
    assert two,'the threshold should drop some two-body sources'
    F = Fock(5,nelec)
    H_walk = F.H_cholesky(h,chol)+sum(full.a_raw[i]*(F.channel(full,i)-F.I) for i in rows)
    assert_exact(cut,F,H_walk)

# ============================================================================ files

@pytest.fixture(scope='module')
def files(tmp_path_factory):
    """Optimized files: hybrid (2,1) split and unshifted, ab_only (1,1) and aa_only (2,0) tied."""
    return optimized_files(tmp_path_factory.mktemp('fb1_files'))

@pytest.mark.parametrize('name',['tied','split','unshifted','ab_only','aa_only','per_factor','unit'])
@pytest.mark.parametrize('diagonal,one_body_shift',[('fold',None),('fold','midpoint'),('kappa',None),('kappa','midpoint')])
def test_file_exact(files,name,diagonal,one_body_shift):
    path,nelec,h,chol = files[name]
    ham = QCSOR.from_file(path,nelec=nelec,thresh=None,diagonal=diagonal,one_body_shift=one_body_shift,
                          **file_options(name))
    F = Fock(h.shape[0],nelec)
    assert_exact(ham,F,F.H_cholesky(h,chol))
    if diagonal=='fold' and one_body_shift is None and name!='unit':
        assert ham.denom==pytest.approx(ham.file_metadata['denom'],rel=1e-12)
    if name=='split':
        assert ham.cholesky_shift is not None and np.ptp(ham.cholesky_shift,axis=1).max()>0
    if diagonal=='kappa' and name=='aa_only':
        assert set(ham.spin[ham.kind==KAPPA,0])=={0}

def test_file_tau2_at_load(files):
    """FB9 (tau2 roadmap steps 15-17 on the flat tables): ham.tau2, max_amplitude= and tau2= at load,
    and the KAPPA channels' default tau_kappa = the loaded tau2 of their factor."""
    from ipie.hamiltonians.sor_base import suggest_tau2, Tau2Suggestion
    pairs = lambda ham: (ham.kind==SAME_SPIN)|(ham.kind==OPPOSITE_SPIN)
    def kicks(ham):
        out = np.zeros(ham.nchol)
        np.maximum.at(out,ham.bix[pairs(ham)],np.abs(ham.d[pairs(ham)]).max(axis=1))
        return out
    # Stored values: format 4 per factor, format 3 (the golden file) one value.
    path,nelec,h,chol = files['per_factor']
    np.testing.assert_array_equal(QCSOR.from_file(path,nelec=nelec).tau2,PER_FACTOR_TAU2)
    golden_path = files['tied'][0]
    ham = QCSOR.from_file(golden_path,nelec=(2,1))
    np.testing.assert_array_equal(ham.tau2,np.full(ham.nchol,ham.file_metadata['tau2']))
    # A unit-scale file needs a tau2.
    path,nelec,h,chol = files['unit']
    with pytest.raises(ValueError,match='unit scale'):
        QCSOR.from_file(path,nelec=nelec)
    # max_amplitude: every factor's largest pair |d| is c, tau2 as suggest_tau2 reports.
    c = UNIT_MAX_AMPLITUDE
    report = suggest_tau2(path,c)
    ham = QCSOR.from_file(path,nelec=nelec,max_amplitude=c,thresh=None)
    assert isinstance(ham.tau2_suggestion,Tau2Suggestion)
    np.testing.assert_allclose(ham.tau2,suggest_tau2(path,c,thresh=None).tau2,rtol=1e-15)
    np.testing.assert_allclose(kicks(ham),c,rtol=1e-12)
    same = QCSOR.from_file(path,nelec=nelec,tau2=ham.tau2,thresh=None)
    np.testing.assert_array_equal(same.a_raw,ham.a_raw)
    np.testing.assert_array_equal(np.isnan(same.d),np.isnan(ham.d))
    np.testing.assert_allclose(np.nan_to_num(same.d),np.nan_to_num(ham.d),rtol=1e-15,atol=0)
    one = QCSOR.from_file(path,nelec=nelec,max_amplitude=c,per_factor=False,thresh=None)
    assert np.ptp(one.tau2)==0. and np.max(kicks(one))==pytest.approx(c,rel=1e-12) and np.all(kicks(one)<=c*(1+1e-12))
    assert one.denom>=ham.denom
    assert report.tau2.shape==(ham.nchol,)
    # KAPPA channels: weight 1/tau_kappa with tau_kappa = the loaded tau2 of the factor by default.
    kappa = QCSOR.from_file(path,nelec=nelec,max_amplitude=c,thresh=None,diagonal='kappa')
    k = kappa.kind==KAPPA
    np.testing.assert_allclose(kappa.a_raw[k],1./kappa.tau2[kappa.bix[k]],rtol=1e-14)
    assert np.all(np.sqrt(kappa.d[k,0]**2)<c)
    explicit = QCSOR.from_file(path,nelec=nelec,max_amplitude=c,thresh=None,diagonal='kappa',tau_kappa=0.02)
    np.testing.assert_allclose(explicit.a_raw[explicit.kind==KAPPA],50.,rtol=1e-14)
    # tau2= rescales a per-factor file exactly.
    path,nelec,h,chol = files['per_factor']
    ham = QCSOR.from_file(path,nelec=nelec,thresh=None,tau2=0.04)
    np.testing.assert_array_equal(ham.tau2,np.full(ham.nchol,0.04))
    F = Fock(h.shape[0],nelec)
    assert_exact(ham,F,F.H_cholesky(h,chol))

def test_file_h_sigma_matches_stored_basis(files):
    """h_s rebuilt from the factors and the shift has the file's one-body eigenvalues."""
    for name in ('tied','split','ab_only'):
        path,nelec,_,_ = files[name]
        ham = QCSOR.from_file(path,nelec=nelec,thresh=None)
        for b,kind in enumerate(ham.basis_kind):
            if kind!='one_body':
                continue
            s = int(ham.spin[(ham.kind==ONE_BODY)&(ham.bix==b),0][0])
            X = ham.basis_host[b]
            eps = np.diag(X.T@ham.h_sigma[s]@X)-ham.mu[s]
            np.testing.assert_allclose(eps,ham.eps_minus_mu[b-ham.nchol],atol=1e-10)

def test_file_sector_checks(files):
    path,_,_,_ = files['split']
    with pytest.raises(ValueError,match='exact only on the sector'):
        QCSOR.from_file(path,nelec=(1,2))
    path,_,_,_ = files['ab_only']
    with pytest.raises(ValueError,match='ab_only'):
        QCSOR.from_file(path,nelec=(2,1))

# ============================================================================ Hubbard

@pytest.mark.parametrize('nelec',[(1,1),(2,1),(2,2)])
@pytest.mark.parametrize('one_body_shift',[None,'midpoint'])
@pytest.mark.parametrize('uniform',['coefficient','rotation'])
def test_hubbard_exact(nelec,one_body_shift,uniform):
    rng = np.random.RandomState(4)
    h = rng.rand(4,4)*2-1
    h = .5*(h+h.T)
    ham = HubbardSOR.from_hubbard(h,4.,nelec,0.1,0.05,one_body_shift=one_body_shift,uniform=uniform,thresh=None)
    F = Fock(4,nelec)
    assert_exact(ham,F,F.H_hubbard(h,4.))
    assert ham.basis_kind[0]=='hubbard' and np.array_equal(ham.basis_host[0],np.eye(4))

# ============================================================================ basis labels

def test_basis_kind():
    """basis_kind labels the bases the channels use (FB4 removed the f0eda69 walker interface)."""
    ham,_,_ = _native((2,1),'split','kappa','coefficient')
    assert ham.basis_kind==['factor']*ham.nchol+['one_body']*(ham.basis_host.shape[0]-ham.nchol)
    one = ham.kind==ONE_BODY
    assert all(ham.basis_kind[b]=='one_body' for b in ham.bix[one])
    assert all(ham.basis_kind[b]=='factor' for b in ham.bix[~one])
    assert not any(hasattr(ham,name) for name in ('size_groups','parse_samples','get_batch_info','get_term'))

# ============================================================================ input checks

def test_input_checks():
    h,chol = problem(4,2,1)
    with pytest.raises(ValueError,match='largest \\|d\\|'):
        QCSOR.from_cholesky(h,chol,(2,1),0.1,500.)
    with pytest.raises(ValueError,match='largest \\|d\\|'):
        QCSOR.from_cholesky(h,chol,(2,1),20.,0.05)
    with pytest.raises(ValueError,match='ab_only'):
        QCSOR.from_cholesky(h,chol,(2,1),0.1,0.05,policy='ab_only')
    with pytest.raises(ValueError,match='needs nelec'):
        QCSOR.from_cholesky(h,chol,None,0.1,0.05,cholesky_shift='median')
    with pytest.raises(ValueError,match='needs nelec'):
        QCSOR.from_cholesky(h,chol,None,0.1,0.05,one_body_shift=0.2)
    with pytest.raises(ValueError,match='needs nelec'):
        QCSOR.from_cholesky(h,chol,None,0.1,0.05,policy='aa_only')
    with pytest.raises(ValueError,match='rotation'):
        QCSOR.from_cholesky(h,chol,(2,1),0.1,0.05,uniform='rotation',cholesky_shift=random_shift(2,1,True))
    with pytest.raises(ValueError,match='tied'):
        QCSOR.from_cholesky(h,chol,(2,1),0.1,0.05,cholesky_shift=random_shift(2,1,True),one_body_shift='optimal')
    with pytest.raises(ValueError,match='fold'):
        QCSOR.from_cholesky(h,chol,(2,1),0.1,0.05,diagonal='kappa',one_body_shift='optimal')
    for kw in [dict(policy='thc'),dict(uniform='other'),dict(diagonal='other'),dict(one_body_shift='other'),
               dict(cholesky_shift='mean'),dict(cholesky_shift=np.zeros(3)),dict(tau2=[0.05,-0.1])]:
        args = dict(tau1=0.1,tau2=0.05)
        args.update(kw)
        with pytest.raises(ValueError):
            QCSOR.from_cholesky(h,chol,(2,1),**args)
    bad = chol.copy()
    bad[0,0,1] += 1e-3
    with pytest.raises(ValueError,match='symmetric'):
        QCSOR.from_cholesky(h,bad,(2,1),0.1,0.05)
    with pytest.raises(NotImplementedError):
        HubbardSOR.from_hubbard(h,4.,(2,0),0.1,0.05)
