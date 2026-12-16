"""FB3 (force-bias roadmap): the LAFQMC trials' precomputation and half-rotated kernels.

For UHF walkers with UHF and GHF trials and GHF walkers with a GHF trial, from G_s = C_s S:
  * the rotated integrals equal B_s^T (X_b, h, L_g, L'_gs, h1);
  * mixed_density equals C (B^T C)^-1 B^T (blocks and the full spin-orbital matrix);
  * local_energy equals the Fock-space <T|H|Phi>/<T|Phi> (Cholesky native, shifted, kappa,
    files; Hubbard), and the FB0 golden E, E1 and E2 (all 9 cases; E only for make_shift);
  * Lbar, mode_densities and force_bias_constant equal the ForceBias values from the full Pbar
    (generic and closed forms; the closed path without mode densities where it applies);
  * the trial's own Pbar (a projector of trace N_s), E_T and c(Phi_T).
"""
import numpy as np
import pytest

from ipie.hamiltonians.sor_base import QCSOR, HubbardSOR
from ipie.hamiltonians.force_bias import ForceBias, spin_blocks
from ipie.hamiltonians.tests.fock_oracle import Fock, problem, random_shift, optimized_files, file_options
from ipie.trial_wavefunction.lafqmc_single_det import SingleDet, half_greens_of_walkers
from ipie.trial_wavefunction.lafqmc_single_det_ghf import SingleDetGHF
from ipie.qmc.tests.lafqmc_golden import golden

pytestmark = pytest.mark.unit

COMBOS = ('uhf_uhf','uhf_ghf','ghf_ghf')
C0 = 3.

# ============================================================================ helpers

def states(M,nelec,seed,nw=3):
    rng = np.random.RandomState(seed)
    na,nb = nelec
    def uhf():
        return np.concatenate([golden.random_orthonormal(M,na,rng),golden.random_orthonormal(M,nb,rng)],axis=1)
    walkers_uhf = np.array([uhf() for _ in range(nw)])
    walkers_ghf = np.array([golden.random_orthonormal(2*M,na+nb,rng) for _ in range(nw)])
    return walkers_uhf,walkers_ghf,uhf(),golden.random_orthonormal(2*M,na+nb,rng)

def make_trial(combo,st,nelec,M):
    _,trial_type = combo.split('_')
    if trial_type=='uhf':
        return SingleDet(st[2],nelec,M)
    return SingleDetGHF(st[3],nelec,M)

def greens(combo,st,nelec,M):
    """G_s, the walkers' spin-orbital orbitals and the trial's, for a walker/trial pair."""
    walkers_type,trial_type = combo.split('_')
    nu = nelec[0]
    if walkers_type=='uhf':
        C = st[0]
        so = np.array([golden.spin_orbital(c,nu) for c in C])
    else:
        C = st[1]
        so = np.array([golden.spin_orbital(c) for c in C])
    if trial_type=='uhf':
        B = st[2]
        Bs = [B[:,:nu],B[:,nu:]]
        Cs = [C[:,:,:nu],C[:,:,nu:]]
        G = [np.einsum('wpi,wij->wpj',Cs[s],np.linalg.inv(np.einsum('pi,wpj->wij',Bs[s],Cs[s]))) for s in (0,1)]
        return G,so,golden.spin_orbital(B,nu)
    B = st[3]
    if walkers_type=='uhf':
        w,N = C.shape[0],sum(nelec)
        Cf = np.zeros((w,2*M,N))
        Cf[:,:M,:nu] = C[:,:,:nu]
        Cf[:,M:,nu:] = C[:,:,nu:]
    else:
        Cf = C
    S = np.linalg.inv(np.einsum('pi,wpj->wij',B,Cf))
    G = [np.einsum('wpi,wij->wpj',Cf[:,s*M:(s+1)*M],S) for s in (0,1)]
    return G,so,golden.spin_orbital(B)

def dense_pbar(so,trial_so,M):
    """C (B^T C)^-1 B^T in the [up block; down block] layout, from spin-orbital (2p+s) orbitals."""
    order = np.concatenate([np.arange(0,2*M,2),np.arange(1,2*M,2)])
    out = []
    for C in so:
        P = C@np.linalg.solve(trial_so.T@C,trial_so.T)
        out.append(P[np.ix_(order,order)])
    return np.array(out)

def decompositions(nelec,M=4,seed=5):
    h,chol = problem(M,3,seed)
    out = {}
    for name,kw in [('fold',{}),('kappa',dict(diagonal='kappa')),('median_kappa',dict(cholesky_shift='median',diagonal='kappa')),
                    ('split_fold',dict(cholesky_shift=random_shift(3,seed,True))),
                    ('split_kappa',dict(cholesky_shift=random_shift(3,seed,True),diagonal='kappa'))]:
        out[name] = QCSOR.from_cholesky(h,chol,nelec,0.1,0.05,thresh=None,**kw)
    return out,h,chol

# ============================================================================ rotations

@pytest.mark.parametrize('combo',COMBOS)
def test_rotations(combo):
    M,nelec = 4,(2,1)
    decs,h,chol = decompositions(nelec)
    ham = decs['split_kappa']
    fb = ForceBias(ham,C0)
    st = states(M,nelec,3)
    trial = make_trial(combo,st,nelec,M)
    trial.build(ham,fb)
    B = trial.B_spin
    for s in (0,1):
        np.testing.assert_allclose(trial.rot_basis[s],np.einsum('pi,bpq->biq',B[s],ham.basis_host),atol=1e-14)
        np.testing.assert_allclose(trial.rot_h[s],B[s].T@h,atol=1e-13)
        np.testing.assert_allclose(trial.rot_chol[s],np.einsum('pi,gpq->giq',B[s],chol),atol=1e-13)
        Lp = chol-ham.cholesky_shift[:,s,None,None]*np.eye(M)
        np.testing.assert_allclose(trial.rot_chol_shifted[s],np.einsum('pi,gpq->giq',B[s],Lp),atol=1e-13)
        np.testing.assert_allclose(trial.rot_h1_fb[s],B[s].T@fb.h1[s],atol=1e-13)
    # FB4 removed the f0eda69 walker interface.
    assert not any(hasattr(trial,name) for name in ('Bh1','BX','get_Bv'))

# ============================================================================ mixed densities and local energies

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('nelec',[(2,1),(1,1),(2,0)])
def test_mixed_density(combo,nelec):
    M = 4
    decs,_,_ = decompositions(nelec)
    st = states(M,nelec,4)
    trial = make_trial(combo,st,nelec,M)
    trial.build(decs['fold'])
    G,so,tso = greens(combo,st,nelec,M)
    P = dense_pbar(so,tso,M)
    np.testing.assert_allclose(trial.mixed_density(G),spin_blocks(P,M),atol=1e-11)
    full = trial.mixed_density(G,cross=True)
    if combo=='uhf_uhf':
        np.testing.assert_allclose(full[:,:M,M:],0.)
        np.testing.assert_allclose(full,spin_blocks_full(P,M),atol=1e-11)
    else:
        np.testing.assert_allclose(full,P,atol=1e-11)
    for s in (0,1):
        np.testing.assert_allclose(np.einsum('wpp->w',trial.mixed_density(G)[:,s]),
                                   nelec[s] if combo=='uhf_uhf' else np.einsum('wpp->w',P[:,s*M:(s+1)*M,s*M:(s+1)*M]),atol=1e-10)

def spin_blocks_full(P,M):
    out = np.zeros_like(P)
    out[:,:M,:M],out[:,M:,M:] = P[:,:M,:M],P[:,M:,M:]
    return out

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('nelec',[(2,1),(1,1),(2,0),(2,2)])
@pytest.mark.parametrize('kind',['fold','median_kappa','split_kappa','hubbard'])
def test_local_energy_vs_fock(combo,nelec,kind):
    M = 4
    if kind=='hubbard':
        rng = np.random.RandomState(4)
        h = rng.rand(M,M)*2-1
        h = .5*(h+h.T)
        ham = HubbardSOR.from_hubbard(h,4.,nelec,0.1,0.05,policy='all',thresh=None)   # (2,0) would mean aa_only
        H_of = lambda F: F.H_hubbard(h,4.)
    else:
        decs,h,chol = decompositions(nelec)
        ham = decs[kind]
        H_of = lambda F: F.H_cholesky(h,chol)
    st = states(M,nelec,6)
    trial = make_trial(combo,st,nelec,M)
    trial.build(ham)
    G,so,tso = greens(combo,st,nelec,M)
    F = Fock(M,nelec,sector=False)
    ref = golden.fock_local_energy(H_of(F),F.basis,tso,list(so))
    e,e1,e2 = trial.local_energy(G)
    np.testing.assert_allclose(e,ref,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(e1+e2+ham.E0,e,atol=1e-13)
    # E1 is Tr(h Pbar) with the bare one-body matrix.
    P = dense_pbar(so,tso,M)
    hb = np.asarray(ham.h1)[0]+ham.v0[0]
    np.testing.assert_allclose(e1,np.einsum('pq,wqp->w',hb,P[:,:M,:M])+np.einsum('pq,wqp->w',hb,P[:,M:,M:]),atol=1e-11)

@pytest.mark.parametrize('name',list(golden.CASES))
def test_local_energy_matches_golden(name):
    """The half-rotated local energy reproduces the f0eda69 E, E1 and E2 of the FB0 states."""
    data = golden.load(name)
    inputs = golden.inputs_from_golden(data)
    ham = golden.build_hamiltonian(inputs)
    st = golden.states_from_golden(data)
    for combo in golden.COMBOS:
        walkers,trial = golden.setup(ham,inputs,combo,st)
        G = half_greens_of_walkers(trial,walkers)
        e,e1,e2 = trial.local_energy(G)
        np.testing.assert_allclose(e,data[f'eloc/{combo}/eloc'],rtol=1e-10,atol=1e-10)
        if inputs['route']!='make_shift':
            np.testing.assert_allclose(e1,data[f'eloc/{combo}/e1'],rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(e2,data[f'eloc/{combo}/e2'],rtol=1e-10,atol=1e-10)
        # and the f0eda69 walker estimator agrees with it
        np.testing.assert_allclose(np.asarray(walkers.local_energy(ham,trial)[0]),e,rtol=1e-10,atol=1e-10)

# ============================================================================ force-bias quantities

FB_CASES = [((2,1),'fold'),((2,1),'kappa'),((2,1),'split_kappa'),((2,1),'split_fold'),((1,1),'kappa'),
            ((1,1),'fold'),((2,0),'kappa'),((2,0),'fold'),((2,2),'median_kappa')]

@pytest.mark.parametrize('combo',COMBOS)
@pytest.mark.parametrize('nelec,kind',FB_CASES)
@pytest.mark.parametrize('method',['generic','closed'])
def test_force_bias_quantities(combo,nelec,kind,method):
    M = 4
    decs,_,_ = decompositions(nelec)
    ham = decs[kind]
    fb = ForceBias(ham,C0,tie_mu=(combo!='uhf_uhf'))
    st = states(M,nelec,8)
    trial = make_trial(combo,st,nelec,M)
    trial.build(ham,fb)
    G,so,tso = greens(combo,st,nelec,M)
    P = spin_blocks(dense_pbar(so,tso,M),M)
    np.testing.assert_allclose(trial.Lbar(G),fb.Lbar(P),atol=1e-11)
    np.testing.assert_allclose(trial.mode_densities(G),fb.mode_densities(P),atol=1e-11)
    c = trial.force_bias_constant(G,method)
    np.testing.assert_allclose(c,fb.constant_from_trace(P,method),rtol=1e-11,atol=1e-11)
    if combo=='uhf_uhf' or ham.decomp_type=='all':
        # With a UHF trial Tr Pbar_s = N_s, and the general c agrees; with a GHF trial only N is
        # fixed, which tie_mu covers.
        np.testing.assert_allclose(c,fb.evaluate(P,method).c,rtol=1e-10,atol=1e-10)
    st_fb = trial.force_bias_state(G,method)
    np.testing.assert_allclose(st_fb.c,fb.evaluate(P,method).c,rtol=1e-12,atol=1e-12)

def test_closed_constant_needs_only_lbar():
    """Closed hybrid with KAPPA: c from Tr(h1 Pbar) and Lbar' alone (no mode densities)."""
    M,nelec = 4,(2,1)
    decs,_,_ = decompositions(nelec)
    ham = decs['split_kappa']
    fb = ForceBias(ham,C0)
    assert not fb.needs_mode_densities() and fb.needs_mode_densities('generic')
    assert ForceBias(decs['fold'],C0).needs_mode_densities()
    st = states(M,nelec,9)
    trial = make_trial('uhf_uhf',st,nelec,M)
    trial.build(ham,fb)
    G,so,tso = greens('uhf_uhf',st,nelec,M)
    trace_h1 = trial.trace(trial.rot_h1_fb,G)
    c = fb.constant_from_traces(trace_h1,Lb=trial.Lbar(G))
    np.testing.assert_allclose(c,trial.force_bias_constant(G,'generic'),rtol=1e-12)
    with pytest.raises(ValueError,match='mode densities'):
        fb.constant_from_traces(trace_h1,Lb=trial.Lbar(G),method='generic')

@pytest.fixture(scope='module')
def files(tmp_path_factory):
    return optimized_files(tmp_path_factory.mktemp('fb3_files'))

@pytest.mark.parametrize('name',['tied','split','ab_only','aa_only','per_factor','unit'])
@pytest.mark.parametrize('diagonal',['fold','kappa'])
def test_files(files,name,diagonal):
    path,nelec,h,chol = files[name]
    ham = QCSOR.from_file(path,nelec=nelec,thresh=None,diagonal=diagonal,**file_options(name))
    fb = ForceBias(ham,C0)
    M = h.shape[0]
    st = states(M,nelec,10)
    trial = make_trial('uhf_uhf',st,nelec,M)
    trial.build(ham,fb)
    G,so,tso = greens('uhf_uhf',st,nelec,M)
    F = Fock(M,nelec)
    np.testing.assert_allclose(trial.local_energy(G)[0],golden.fock_local_energy(F.H_cholesky(h,chol),F.basis,tso,list(so)),rtol=1e-10)
    P = spin_blocks(dense_pbar(so,tso,M),M)
    np.testing.assert_allclose(trial.force_bias_constant(G),fb.evaluate(P).c,rtol=1e-10,atol=1e-10)

# ============================================================================ the trial itself

@pytest.mark.parametrize('combo',['uhf_uhf','ghf_ghf'])
@pytest.mark.parametrize('nelec',[(2,1),(2,0)])
def test_trial_quantities(combo,nelec):
    M = 4
    decs,h,chol = decompositions(nelec)
    ham = decs['median_kappa']
    fb = ForceBias(ham,C0,tie_mu=(combo=='ghf_ghf'))
    st = states(M,nelec,11)
    trial = make_trial(combo,st,nelec,M)
    trial.build(ham,fb)
    P = trial.Pbar_trial
    if combo=='uhf_uhf':
        for s in (0,1):
            np.testing.assert_allclose(P[s]@P[s],P[s],atol=1e-12)
            np.testing.assert_allclose(np.trace(P[s]),nelec[s],atol=1e-12)
        tso = golden.spin_orbital(st[2],nelec[0])
    else:
        Pf = trial.mixed_density(trial.trial_greens(),cross=True)[0]
        np.testing.assert_allclose(Pf@Pf,Pf,atol=1e-12)
        np.testing.assert_allclose(np.trace(Pf),sum(nelec),atol=1e-12)
        tso = golden.spin_orbital(st[3])
    F = Fock(M,nelec,sector=False)
    H = F.H_cholesky(h,chol)
    T = golden.slater_vector(tso,F.basis)
    np.testing.assert_allclose(trial.energy,T@H@T/(T@T),rtol=1e-11)
    np.testing.assert_allclose(trial.e1b+trial.e2b+ham.E0,trial.energy,atol=1e-13)
    np.testing.assert_allclose(trial.c_trial,fb.constant_from_trace(P[None])[0],rtol=1e-12)

def test_errors():
    M,nelec = 4,(2,1)
    decs,_,_ = decompositions(nelec)
    st = states(M,nelec,12)
    trial = make_trial('uhf_uhf',st,nelec,M)
    trial.build(decs['fold'])
    assert trial.c_trial is None
    G,_,_ = greens('uhf_uhf',st,nelec,M)
    with pytest.raises(ValueError,match='force_bias'):
        trial.Lbar(G)
    with pytest.raises(ValueError,match='force_bias'):
        trial.force_bias_constant(G)
    with pytest.raises(ValueError,match='same decomposition'):
        trial.build(decs['fold'],ForceBias(decs['kappa'],C0))
