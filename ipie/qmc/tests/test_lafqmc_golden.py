"""FB0 golden data for the LAFQMC rewrite (force-bias roadmap).

Two groups of checks, per case:

* test_golden_*: the data checked against itself and the Fock-space oracle only.
  They use no LAFQMC code, so they keep working through the rewrite:
    - sum_i a_i U_i = (Lambda - H_walk)/denom on the sector (H_walk = H, or H minus
      the dropped terms for a truncated file), and Lambda equals its closed form;
    - stored local energies equal <T|H|Phi>/<T|Phi>, initially and at checkpoints;
    - every step factor b of every walk equals a dense replay of the recorded terms,
      and the weights are the running product of max(b, 0).
* test_current_code_*: the current code (f0eda69 API: QCSOR/HubbardSOR, UHF/GHF
  LAFQMC walkers, LAFQMC.propagate_walkers_bare) reproduces the data: the term
  table, denom, E0, bases, local energies, and the walks with the same seeds
  (drawn terms, b, weights, orbitals, S and local energies at checkpoints).
  The rewrite replaces this group with one that maps its terms onto the stored
  table (golden.dense_term describes a term without reference to the code).

Regenerate with ipie/qmc/tests/lafqmc_golden/make_lafqmc_golden.py.
"""
import numpy as np
import pytest

from ipie.qmc.tests.lafqmc_golden import golden

CASE_NAMES = list(golden.CASES)

def _close(a,b,rtol,atol=0.,name=''):
    a,b = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    assert a.shape==b.shape,f'{name}: shapes {a.shape} vs {b.shape}'
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,err_msg=name)

@pytest.fixture(scope='module',params=CASE_NAMES)
def case(request):
    data = golden.load(request.param)
    return request.param,data

# ============================================================================ the data itself

@pytest.mark.unit
def test_golden_lambda(case):
    name,data = case
    inputs = golden.inputs_from_golden(data)
    M,nelec = inputs['nsite'],inputs['nelec']
    basis = golden.configs(M,nelec,sector=True)
    H = golden.fock_hamiltonian(inputs,basis)
    _close(H,data['fock/H_sector'],1e-12,1e-12,'H_sector')
    if 'dropped/a' in data:
        H = golden.walk_hamiltonian(H,golden.table_from_golden(data,'dropped'),data['ham/bases'],basis,M)
    _close(H,data['fock/H_walk'],1e-12,1e-12,'H_walk')
    lam,residual = golden.measure_lambda(golden.table_from_golden(data),data['ham/bases'],
                                         float(data['ham/denom']),H,basis,M)
    assert residual<1e-10,f'{name}: sum a_i U_i is not (Lambda - H)/denom (residual {residual})'
    _close(lam,data['ham/lambda'],1e-12,name='Lambda')
    _close(lam,data['ham/lambda_closed_form'],1e-12,name='Lambda closed form')

@pytest.mark.unit
def test_golden_local_energies(case):
    name,data = case
    inputs = golden.inputs_from_golden(data)
    M,nelec = inputs['nsite'],inputs['nelec']
    nup = nelec[0]
    basis = golden.configs(M,nelec,sector=False)
    H = golden.fock_hamiltonian(inputs,basis)
    walkers_uhf,walkers_ghf,trial_uhf,trial_ghf = golden.states_from_golden(data)
    for combo in golden.COMBOS:
        walkers_type,trial_type = combo.split('_')
        trial_so = golden.trial_spin_orbital(trial_type,trial_uhf if trial_type=='uhf' else trial_ghf,nup)
        phi = walkers_uhf if walkers_type=='uhf' else walkers_ghf
        ref = golden.fock_local_energy(H,basis,trial_so,golden.walkers_spin_orbital(walkers_type,phi,nup))
        _close(ref,data[f'eloc/{combo}/fock'],1e-10,1e-10,f'{combo} Fock E_L')
        _close(data[f'eloc/{combo}/eloc'],ref,1e-9,1e-9,f'{combo} stored E_L')
        _close(data[f'eloc/{combo}/e1']+data[f'eloc/{combo}/e2']+data['ham/E0'],ref,1e-9,1e-9,f'{combo} E1+E2+E0')
        for k,phi_k in enumerate(data[f'walk/{combo}/ckpt_phi']):
            ref = golden.fock_local_energy(H,basis,trial_so,golden.walkers_spin_orbital(walkers_type,phi_k,nup))
            _close(data[f'walk/{combo}/ckpt_eloc'][k],ref,1e-8,1e-8,f'{combo} checkpoint {k} E_L')

@pytest.mark.unit
def test_golden_walks_replay(case):
    name,data = case
    inputs = golden.inputs_from_golden(data)
    M,nup = inputs['nsite'],inputs['nelec'][0]
    walkers_uhf,walkers_ghf,trial_uhf,trial_ghf = golden.states_from_golden(data)
    table = golden.table_from_golden(data)
    for combo in golden.COMBOS:
        walkers_type,trial_type = combo.split('_')
        trial_so = golden.trial_spin_orbital(trial_type,trial_uhf if trial_type=='uhf' else trial_ghf,nup)
        phi = walkers_uhf if walkers_type=='uhf' else walkers_ghf
        ixs = data[f'walk/{combo}/ixs']
        assert ixs.shape==(golden.NSTEPS,golden.NWALKERS)
        assert ixs.min()>=0 and ixs.max()<table['a'].size
        b,G = golden.dense_replay(table,data['ham/bases'],trial_so,golden.walkers_spin_orbital(walkers_type,phi,nup),ixs,M)
        _close(data[f'walk/{combo}/b'],b,1e-8,1e-12,f'{combo} b')
        weight = np.cumprod(np.clip(data[f'walk/{combo}/b'],0.,None),axis=0)
        _close(data[f'walk/{combo}/weight'],weight,1e-12,1e-300,f'{combo} weights')
        G_code = golden.mixed_density(walkers_type,data[f'walk/{combo}/ckpt_phi'][-1],trial_so,nup)
        _close(G_code,G,1e-8,1e-10,f'{combo} final mixed density')

# ============================================================================ the current code

@pytest.mark.unit
def test_current_code_decomposition(case):
    name,data = case
    inputs = golden.inputs_from_golden(data)
    ham = golden.build_hamiltonian(inputs)
    table = golden.term_table(ham)
    assert ham.nterms==int(data['ham/nterms'])
    for key in ('bix','spin','p'):
        np.testing.assert_array_equal(table[key],data[f'table/{key}'],err_msg=key)
    _close(table['a'],data['table/a'],1e-13,name='a')
    _close(np.nan_to_num(table['d'],nan=-99.),np.nan_to_num(data['table/d'],nan=-99.),1e-13,name='d')
    _close(ham.denom,data['ham/denom'],1e-13,name='denom')
    # FB1: Lambda = denom + mu.N + E_c on every route. make_shift (f0eda69) put its constants in E0
    # and shifted energy integrals; FB1 keeps physical integrals (h1, v0, E0 = 0) and moves the
    # constants into Lambda, so only Lambda is compared there.
    _close(ham.Lambda,data['ham/lambda'],1e-12,name='Lambda')
    if inputs['route']!='make_shift':
        _close(ham.E0,data['ham/E0'],1e-13,1e-13,'E0')
        _close(ham.h1,data['ham/h1'],1e-12,1e-13,'h1')
        _close(ham.v0,data['ham/v0'],1e-12,1e-13,'v0')
    bases,tags = golden.basis_vectors(ham)
    assert list(tags)==[str(t) for t in data['ham/basis_tags']]
    # Eigenvectors up to sign: |<x_new, x_old>| = 1 column by column.
    overlap = np.abs(np.einsum('kxp,kxp->kp',bases,data['ham/bases']))
    _close(overlap,np.ones_like(overlap),1e-10,name='basis vectors')
    if inputs['route']=='file':
        _close(ham.mu,data['ham/mu'],1e-13,name='mu')
        _close(ham.cholesky_energy,data['ham/cholesky_energy'],1e-13,1e-13,'E_c')

@pytest.mark.unit
def test_current_code_local_energies(case):
    name,data = case
    inputs = golden.inputs_from_golden(data)
    ham = golden.build_hamiltonian(inputs)
    states = golden.states_from_golden(data)
    for combo in golden.COMBOS:
        walkers,trial = golden.setup(ham,inputs,combo,states)
        eloc,e1,e2 = walkers.local_energy(ham,trial)
        _close(eloc,data[f'eloc/{combo}/eloc'],1e-11,1e-11,f'{combo} E_L')
        if inputs['route']!='make_shift':      # make_shift split E1/E2 with shifted integrals
            _close(e1,data[f'eloc/{combo}/e1'],1e-11,1e-11,f'{combo} E1')
            _close(e2,data[f'eloc/{combo}/e2'],1e-11,1e-11,f'{combo} E2')

@pytest.mark.unit
def test_current_code_walks(case):
    name,data = case
    inputs = golden.inputs_from_golden(data)
    ham = golden.build_hamiltonian(inputs)
    states = golden.states_from_golden(data)
    M,nup = inputs['nsite'],inputs['nelec'][0]
    for combo in golden.COMBOS:
        walkers,trial = golden.setup(ham,inputs,combo,states)
        walk = golden.run_walk(ham,trial,walkers,int(data[f'walk/{combo}/seed']))
        np.testing.assert_array_equal(walk['ixs'],data[f'walk/{combo}/ixs'],err_msg=f'{combo} drawn terms')
        # FB4: the stored b are f0eda69's, accurate to replay_b_error against exact arithmetic
        # (1.6e-9 for hubbard_21 uhf_ghf, whose walker 3 crosses a node; <= 6e-13 elsewhere).
        # The rewritten kernels round differently, so they are held to that accuracy, and to
        # the dense replay itself.
        rtol = max(1e-11,2.*float(data[f'walk/{combo}/replay_b_error']))
        _close(walk['b'],data[f'walk/{combo}/b'],rtol,1e-13,f'{combo} b')
        walkers_type,trial_type = combo.split('_')
        trial_so = golden.trial_spin_orbital(trial_type,states[2] if trial_type=='uhf' else states[3],nup)
        b_dense,_ = golden.dense_replay(golden.table_from_golden(data),data['ham/bases'],trial_so,
                                        golden.walkers_spin_orbital(walkers_type,states[0 if walkers_type=='uhf' else 1],nup),
                                        walk['ixs'],M)
        assert np.max(np.abs(walk['b']-b_dense)/np.maximum(1.,np.abs(b_dense)))<1e-8,f'{combo}: b vs dense replay'
        _close(walk['weight'],data[f'walk/{combo}/weight'],1e-11,1e-300,f'{combo} weights')
        np.testing.assert_array_equal(walk['ckpt_steps'],data[f'walk/{combo}/ckpt_steps'])
        # Well-conditioned walks agree with f0eda69 to 1e-9 at the checkpoints. After a node
        # crossing (replay_b_error > 1e-11) f0eda69's own E_L is off Fock space by ~7e-9 and S
        # by more: there E_L is checked against Fock space, as the data is, and S looser.
        strict = float(data[f'walk/{combo}/replay_b_error'])<=1e-11
        for key in [k for k in walk if k.startswith('ckpt_') and k!='ckpt_steps']:
            rtol = 1e-9 if (strict or key=='ckpt_phi') else 1e-7
            _close(walk[key],data[f'walk/{combo}/{key}'],rtol,1e-10,f'{combo} {key}')
        _close(walk['ckpt_eloc'],data[f'walk/{combo}/ckpt_eloc_fock'],1e-8,1e-8,f'{combo} checkpoint E_L vs Fock')
