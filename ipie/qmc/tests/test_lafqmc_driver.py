"""FB5 (force-bias roadmap): the LAFQMC driver.

* Free projection (no constraint, no population control), force bias off and on, against exact
  projection in Fock space with G = (Lambda - (H - E0))/norm (norm = sum of the channel weights):
  the mean weight is <T|G^n|Phi0>/<T|Phi0> and the mixed energy <T|H G^n|Phi0>/<T|G^n|Phi0>,
  within the error bars of independent walkers (|z| < 4), at n = 100 and 200 steps;
* growth and mixed estimators agree in free projection: per walker,
  sum_n [w_{n+1} - w_n (Lambda - (E_L,n - E0))/norm] has mean 0, and the driver's E_growth is
  E0 + Lambda - norm * sum W_after / sum W_before;
* StepCounters on synthetic steps; f_min re-orthonormalization changes no weight; removed
  walkers are not propagated and do not change the others' walk;
* build options and their errors; LAFQMC.run end to end with the force bias, UHF and GHF.
The force-bias-off steps against the FB0 golden walks are ipie/qmc/tests/test_lafqmc_golden.py.
"""
import tempfile
import warnings

import numpy as np
import pytest

from ipie.hamiltonians.sor_base import QCSOR, HubbardSOR, ONE_BODY, SAME_SPIN, KAPPA
from ipie.hamiltonians.force_bias import ForceBias
from ipie.hamiltonians.tests.fock_oracle import Fock, problem
from ipie.trial_wavefunction.lafqmc_single_det import SingleDet
from ipie.trial_wavefunction.lafqmc_single_det_ghf import SingleDetGHF
from ipie.walkers.lafqmc_uhf_walkers import UHFWalkers, IDENTITY
from ipie.walkers.lafqmc_ghf_walkers import GHFWalkers
from ipie.qmc.lafqmc import LAFQMC, StepCounters
from ipie.qmc.tests.lafqmc_golden import golden

pytestmark = pytest.mark.unit

M = 4
E0 = 0.3

# ============================================================================ setup

def hubbard(nelec,U=2.):
    rng = np.random.RandomState(4)
    h = rng.rand(M,M)*2-1
    h = .5*(h+h.T)
    ham = HubbardSOR.from_hubbard(h,U,nelec,0.1,0.05,thresh=None,E0=E0)
    return ham,h,lambda F: F.H_hubbard(h,U)

def cholesky(nelec,**kw):
    """Tied median Cholesky shift: Lambda = sum a + E_c differs from sum a, and the walk stays
    exact on every S_z sector of N electrons (GHF walkers, D8)."""
    h,chol = problem(M,3,5,scale=0.5)
    kw.setdefault('cholesky_shift','median')
    ham = QCSOR.from_cholesky(h,chol,nelec,0.1,0.5,diagonal='kappa',thresh=None,E0=E0,**kw)
    return ham,h,lambda F: F.H_cholesky(h,chol)

def trial_orbitals(h,nelec,combo,seed=0):
    """UHF trial from h's orbitals; GHF trial: those orbitals with up and down mixed by a rotation."""
    _,v = np.linalg.eigh(h)
    na,nb = nelec
    B = np.concatenate([v[:,:na],v[:,:nb]],axis=1)
    if combo.split('_')[1]=='uhf':
        return B
    Bg = np.zeros((2*M,na+nb))
    Bg[:M,:na],Bg[M:,na:] = v[:,:na],v[:,:nb]
    rot = golden.random_orthonormal(2*M,2*M,np.random.RandomState(seed))
    mix = np.eye(2*M)+0.3*(rot-rot.T)
    Q,_ = np.linalg.qr(mix@Bg)
    return Q

def make_afqmc(ham,h,nelec,combo,nw,seed,**kw):
    B = trial_orbitals(h,nelec,combo)
    walkers_type,trial_type = combo.split('_')
    trial = SingleDet(B,nelec,M) if trial_type=='uhf' else SingleDetGHF(B,nelec,M)
    if walkers_type=='uhf':
        if trial_type=='uhf':
            phi0 = B
        else:                                      # a UHF state near the GHF trial
            _,v = np.linalg.eigh(h)
            phi0 = np.concatenate([v[:,:nelec[0]],v[:,:nelec[1]]],axis=1)
        walkers = UHFWalkers(phi0,nelec[0],nelec[1],M,nw,None)
    else:
        walkers = GHFWalkers(B,nelec[0],nelec[1],M,nw,None)
    return LAFQMC.build(ham,trial,walkers,seed=seed,verbose=False,**kw)

def so(phi,nup,ghf):
    return golden.spin_orbital(phi) if ghf else golden.spin_orbital(phi,nup)

def free_walk(afqmc,nsteps,stabilize=5):
    """Free projection through LAFQMC.propagate_walkers: weights and E_L of every step, and the
    walkers' common initial orbitals."""
    afqmc.prepare(verbose=False)
    walkers = afqmc.walkers
    phi0 = walkers.phi[0].copy()
    weights,eloc = [walkers.weight.copy()],[walkers.local_energy()[0]]
    for step in range(1,nsteps+1):
        if step%stabilize==0:
            walkers.reortho()
        afqmc.propagate_walkers(constraint_path=False)
        weights.append(walkers.weight.copy())
        eloc.append(walkers.local_energy()[0])
    return np.array(weights),np.array(eloc),phi0

# ============================================================================ free projection

FREE_CASES = [('hubbard',(2,1),'uhf_uhf',False),('hubbard',(2,1),'uhf_uhf',True),
              ('cholesky',(2,1),'uhf_uhf',False),('cholesky',(2,1),'uhf_uhf',True),
              ('cholesky',(2,1),'ghf_ghf',False),('cholesky',(2,1),'ghf_ghf',True),
              ('cholesky',(1,1),'uhf_ghf',True)]

@pytest.mark.parametrize('source,nelec,combo,force_bias',FREE_CASES)
def test_free_projection(source,nelec,combo,force_bias):
    ham,h,H_of = hubbard(nelec) if source=='hubbard' else cholesky(nelec)
    nw,nsteps = 400,200
    afqmc = make_afqmc(ham,h,nelec,combo,nw,seed=21,force_bias=force_bias,c0=3. if force_bias else None)
    weights,eloc,phi0 = free_walk(afqmc,nsteps)
    walkers,trial = afqmc.walkers,afqmc.trial
    ch = walkers.channels
    assert walkers.nonfinite_failures==walkers.qr_failures==walkers.singular_failures==0
    ghf_walkers = combo.startswith('ghf')
    # Lambda and norm from the decomposition and the ForceBias, not from the walkers' channels.
    fb = afqmc.force_bias
    Lambda,norm = (fb.Lambda,fb.pair_weight+fb.one_body_weight+fb.c0) if force_bias else (ham.Lambda,ham.denom)
    np.testing.assert_allclose([ch.Lambda,ch.norm],[Lambda,norm],rtol=1e-13)
    if source=='cholesky' and not force_bias:
        assert abs(Lambda-norm)>1e-3                                                # the shift's E_c
    F = Fock(M,nelec,sector=not ghf_walkers)
    H = H_of(F)+E0*np.eye(len(F.basis))
    G = (Lambda*np.eye(len(F.basis))-(H-E0*np.eye(len(F.basis))))/norm
    T = golden.slater_vector(so(np.concatenate(trial.psi,axis=1) if trial.frame=='uhf' else trial.psi,nelec[0],trial.frame=='ghf'),F.basis)
    v = golden.slater_vector(so(phi0,nelec[0],ghf_walkers),F.basis)
    T0v = T@v
    for n in range(nsteps+1):
        if n in (nsteps//2,nsteps):
            w,e = weights[n],eloc[n]
            mean,err = w.mean(),w.std()/np.sqrt(nw)
            assert abs(mean-T@v/T0v)<4*err,f'n={n}: mean weight {mean} vs exact {T@v/T0v} +- {err}'
            assert abs(T@v/T0v-1.)>3*err                      # the projection is resolved
            R = np.sum(w*e)/np.sum(w)
            errR = np.sqrt(np.var(w*(e-R))/nw)/abs(mean)
            exact = T@H@v/(T@v)
            assert abs(R-exact)<4*errR,f'n={n}: mixed energy {R} vs exact {exact} +- {errR}'
        v = G@v
    # Growth and mixed estimators agree (a martingale per walker), and E_growth is its definition.
    D = np.sum(weights[1:]-weights[:-1]*(Lambda-(eloc[:-1]-E0))/norm,axis=0)
    assert abs(D.mean())<4*D.std()/np.sqrt(nw)
    report = afqmc.counters.report(afqmc.mpi_handler.comm)
    ratio = weights[1:].sum()/weights[:-1].sum()
    np.testing.assert_allclose(report['E_growth'],E0+Lambda-norm*ratio,rtol=1e-12)
    assert report['steps']==nsteps and sum(report['moves'].values())==nsteps*nw
    assert not any(report['killed_per_time'].values())                             # no clip, no kills
    info = afqmc.walk_info
    np.testing.assert_allclose([info['Lambda'],info['tau_per_step'],info['norm']],[Lambda,1./Lambda,norm],rtol=1e-13)

# ============================================================================ the step's bookkeeping

def test_step_counters():
    c = StepCounters(Lambda=100.,norm=80.,E0=0.5,f_min=0.1)
    kind = np.array([SAME_SPIN,KAPPA,ONE_BODY,IDENTITY,SAME_SPIN])
    b = np.array([-0.5,1.2,1.,1.7,0.9])
    f = np.array([[0.05,2.],[-0.3,np.nan],[0.8,np.nan],[np.nan,np.nan],[0.5,0.6]])
    amp = np.array([[3.,-0.4],[-1.5,np.nan],[0.2,np.nan],[np.nan,np.nan],[0.1,0.1]])
    w_before = np.array([1.,2.,0.,1.,1.])                                         # walker 2 is dead
    w_after = np.clip(b,0.,None)*w_before
    c.record(kind,b,f,amp,w_before,w_after,clipped=True)
    c.record(kind,np.ones(5),f,amp,w_before,w_before,clipped=True)
    c.record(kind,b,f,amp,w_before,b*w_before,clipped=False)                     # b < 0 without the clip: no kill
    w_after = np.concatenate([w_after,w_before,b*w_before])
    out = c.report(_Comm())
    assert out['steps']==3 and out['moves']=={'one_body':0,'same_spin':6,'opposite_spin':0,'kappa':3,'identity':3}
    assert out['f_moves']==9 and out['f_negative_fraction']==3/9 and out['f_small_fraction']==3/9
    assert out['max_amp']==3. and out['max_b_kappa']==1.2 and out['max_b_identity']==1.7 and out['min_b']==-0.5
    tau = 3/100.
    np.testing.assert_allclose(out['killed_per_time']['same_spin'],1./5./tau)     # weight 1 of 5 per step, over tau
    assert out['killed_per_time']['kappa']==out['killed_per_time']['identity']==0.
    np.testing.assert_allclose(out['E_growth'],0.5+100.-80.*w_after.sum()/(3*w_before.sum()))
    assert c.steps==0                                                              # reset by report

class _Comm:
    def allreduce(self,x,op=None):
        return x

def test_f_min_reortho_changes_no_weight():
    """Re-orthonormalizing the walkers with small f (here: every force-bias move) changes the
    stored determinants, not the walk: same draws, same weights."""
    ham,h,_ = cholesky((2,1))
    out = []
    for f_min in (1e-12,10.):
        afqmc = make_afqmc(ham,h,(2,1),'uhf_uhf',20,seed=5,force_bias=True,c0=3.,f_min=f_min)
        weights,_,_ = free_walk(afqmc,40)
        out.append(weights)
        report = afqmc.counters.report(afqmc.mpi_handler.comm)
        if f_min==10.:
            assert report['small_f_reortho']>0 and report['f_small_fraction']==1.
            phi = afqmc.walkers.phi
            for C in (phi[:,:,:2],phi[:,:,2:]):
                np.testing.assert_allclose(C.transpose(0,2,1)@C,np.broadcast_to(np.eye(C.shape[2]),(20,)+(C.shape[2],)*2),atol=1e-12)
        else:
            assert report['small_f_reortho']==0
    np.testing.assert_allclose(out[1],out[0],rtol=1e-10)

def test_f_min_reortho_takes_the_small_f_walkers():
    """After each step, exactly the walkers with some |f| < f_min are re-orthonormalized."""
    ham,h,_ = cholesky((2,1))
    afqmc = make_afqmc(ham,h,(2,1),'uhf_uhf',40,seed=6,force_bias=True,c0=3.,f_min=0.97)
    afqmc.prepare(verbose=False)
    walkers = afqmc.walkers
    calls = []
    original = walkers.reortho
    def spy(*args,**kw):
        calls.append(np.array(kw['walkers']))
        return original(*args,**kw)
    walkers.reortho = spy
    seen = 0
    for _ in range(30):
        calls.clear()
        afqmc.propagate_walkers()
        with np.errstate(invalid='ignore'):
            small = np.flatnonzero(np.any(np.abs(walkers.last_f)<0.97,axis=1))
        if small.size:
            assert len(calls)==1 and np.array_equal(calls[0],small)
            seen += 1
            assert small.size<walkers.nwalkers
        else:
            assert not calls
    assert seen>0

def test_removed_walkers_are_not_propagated():
    ham,h,_ = hubbard((2,1))
    runs = []
    for dead in (False,True):
        afqmc = make_afqmc(ham,h,(2,1),'uhf_uhf',6,seed=9,force_bias=True,c0=3.)
        afqmc.prepare(verbose=False)
        walkers = afqmc.walkers
        walkers.phi[2] = np.linalg.qr(walkers.phi[2]+0.1)[0]                       # make walker 2 distinct
        walkers.compute_S()
        if dead:
            walkers.weight[2] = 0.
        frozen = walkers.phi[2].copy()
        for _ in range(20):
            afqmc.propagate_walkers(constraint_path=True)
        runs.append((walkers.phi.copy(),walkers.weight.copy()))
        if dead:
            np.testing.assert_array_equal(walkers.phi[2],frozen)
            assert walkers.weight[2]==0.
    keep = [0,1,3,4,5]
    np.testing.assert_array_equal(runs[1][0][keep],runs[0][0][keep])               # the same draws
    np.testing.assert_array_equal(runs[1][1][keep],runs[0][1][keep])

def test_nonfinite_walker_is_removed():
    """A walker whose state stops being finite is flagged and removed; the others go on, and the
    local energies the estimator multiplies by the weights stay finite."""
    ham,h,_ = cholesky((2,1))
    afqmc = make_afqmc(ham,h,(2,1),'uhf_uhf',5,seed=2,force_bias=True,c0=3.)
    afqmc.prepare(verbose=False)
    walkers = afqmc.walkers
    walkers.Sa[3] = np.inf                                                          # walker 3 at the node
    afqmc.propagate_walkers()
    assert walkers.nonfinite[3] and walkers.weight[3]==0. and walkers.nonfinite_failures==1
    assert np.all(walkers.weight[[0,1,2,4]]!=0.)
    E,E1,E2 = walkers.local_energy()
    assert E[3]==E1[3]==E2[3]==0. and np.all(np.isfinite(E))
    for _ in range(5):
        afqmc.propagate_walkers()
    walkers.reortho()
    assert walkers.nonfinite_failures==1 and walkers.qr_failures==0 and walkers.singular_failures==0
    stats = afqmc.report_steps(afqmc.mpi_handler.comm,1)
    assert stats['nonfinite_failures']==1 and np.isfinite(stats['c_median'])

def test_weight_overflow_is_removed():
    """A finite but huge b that overflows a weight removes that walker (not inf in the estimators)."""
    ham,h,_ = cholesky((2,1))
    afqmc = make_afqmc(ham,h,(2,1),'uhf_uhf',4,seed=2,force_bias=True,c0=3.)
    afqmc.prepare(verbose=False)
    afqmc.walkers.weight[:] = [1.,1e300,1.,1.]
    original = afqmc.walkers.propagate
    afqmc.walkers.propagate = lambda ixs,walkers=None: np.where(np.arange(4)==1,1e10,original(ixs,walkers))
    afqmc.propagate_walkers()
    walkers = afqmc.walkers
    assert walkers.weight[1]==0. and walkers.nonfinite[1] and walkers.nonfinite_failures==1
    assert np.all(np.isfinite(walkers.weight)) and np.all(walkers.weight[[0,2,3]]!=0.)

# ============================================================================ build options

def test_build_options():
    ham,h,_ = cholesky((2,1))
    B = trial_orbitals(h,(2,1),'uhf_uhf')
    def build(walkers_cls=UHFWalkers,**kw):
        trial = SingleDet(B,(2,1),M) if walkers_cls is UHFWalkers else SingleDetGHF(trial_orbitals(h,(2,1),'ghf_ghf'),(2,1),M)
        phi0 = B if walkers_cls is UHFWalkers else trial.psi
        return LAFQMC.build(ham,trial,walkers_cls(phi0,2,1,M,4,None),verbose=False,**kw)
    assert build().force_bias is None
    with pytest.raises(ValueError,match='c0'):
        build(force_bias=True)
    for bad in (0.,-1.,np.inf):
        with pytest.raises(ValueError,match='c0'):
            build(force_bias=True,c0=bad)
    with pytest.raises(ValueError,match='only with force_bias'):
        build(c0=3.)
    with pytest.raises(ValueError,match='f_min'):
        build(force_bias=True,c0=3.,f_min=0.)
    with pytest.raises(ValueError,match='mean_field'):
        build(force_bias=True,c0=3.,mean_field='other')
    assert build(force_bias=True,c0=3.).force_bias.tie_mu is False
    assert build(GHFWalkers,force_bias=True,c0=3.).force_bias.tie_mu is True             # GHF walkers: tied mu
    assert build(GHFWalkers,force_bias=True,c0=3.,tie_mu=False).force_bias.tie_mu is False
    fb = ForceBias(ham,4.)
    afqmc = build(force_bias=fb)
    assert afqmc.force_bias is fb
    with pytest.raises(ValueError,match='twice'):
        build(force_bias=fb,c0=3.)
    with pytest.raises(ValueError,match='c0'):
        build(force_bias=ForceBias(ham))
    other,_,_ = cholesky((2,1))
    with pytest.raises(ValueError,match='same decomposition'):
        build(force_bias=ForceBias(other,3.))
    cut = QCSOR.from_cholesky(h,problem(M,3,5,scale=0.5)[1],(2,1),0.1,0.5,diagonal='kappa',thresh=5e-2)
    assert not cut.complete
    with pytest.raises(ValueError,match='complete'):
        LAFQMC.build(cut,SingleDet(B,(2,1),M),UHFWalkers(B,2,1,M,4,None),verbose=False,force_bias=True,c0=3.,mean_field='closed')
    assert not hasattr(LAFQMC,'propagate_walkers_importance')

# ============================================================================ end to end

def test_run_without_force_bias_does_not_warn():
    ham,h,_ = cholesky((2,1))
    afqmc = make_afqmc(ham,h,(2,1),'uhf_uhf',10,seed=5,num_steps_per_block=5,num_blocks=1)
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.filterwarnings('error',message='force_bias',category=RuntimeWarning)
        afqmc.run(estimator_filename=f'{d}/estimates.h5',dirname=None,verbose=False)
    assert not afqmc.walk_info['force_bias'] and len(afqmc.block_stats)==1

@pytest.mark.parametrize('combo',['uhf_uhf','ghf_ghf'])
def test_run(combo,capsys):
    """LAFQMC.run with the force bias, constrained path and population control: it runs, reports
    every block and starts from the walk's constants."""
    ham,h,_ = cholesky((2,1))
    nw,steps,blocks = 30,20,3
    afqmc = make_afqmc(ham,h,(2,1),combo,nw,seed=4,num_steps_per_block=steps,num_blocks=blocks,
                       force_bias=True,c0=3.)
    with tempfile.TemporaryDirectory() as d, pytest.warns(RuntimeWarning,match='diverged under the constrained path'):
        afqmc.run(estimator_filename=f'{d}/estimates.h5',dirname=None)                # FB6: the force bias warns
    info = afqmc.walk_info
    ch = afqmc.walkers.channels
    assert info['force_bias'] and info['Lambda']==ch.Lambda and info['tau_per_step']==1./ch.Lambda
    np.testing.assert_allclose(info['c_trial'],afqmc.trial.c_trial)
    np.testing.assert_allclose(info['identity_factor_at_trial'],1.-afqmc.trial.c_trial/3.)
    assert info['tie_mu']==(combo=='ghf_ghf')
    assert [s['block'] for s in afqmc.block_stats]==list(range(1,blocks+1))
    for s in afqmc.block_stats:
        assert s['steps']==steps and sum(s['moves'].values())<=steps*nw and np.isfinite(s['E_growth'])
        assert s['c_min']<=s['c_median']<=s['c_max'] and s['f_moves']>0
    out = capsys.readouterr().out
    assert '# LAFQMC walk:' in out and out.count('E_growth=')==blocks
    assert np.all(np.isfinite(afqmc.walkers.weight))
