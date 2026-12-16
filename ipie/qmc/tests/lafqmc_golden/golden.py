"""FB0 reference data for the LAFQMC rewrite (force-bias roadmap, step FB0).

The golden files pin what the current code (branch lafqmc_chol_force_bias,
f0eda69) does, so that the rewrite can be checked against it:

  * the decomposition: every term's (a, basis index, spins, modes, d) in the
    global order, denom, E0 and the bases; Lambda measured in Fock space
    (sum_i a_i U_i = (Lambda - H)/denom on the (N_up, N_down) sector);
  * local energies of random walkers (UHF walkers with UHF and GHF trials,
    GHF walkers with a GHF trial), next to an exact Fock-space value;
  * a 50-step constrained walk per walker/trial pair, as LAFQMC.run does it
    (QR every 5 steps, propagate_walkers_bare, clip b at 0, w *= b), with no
    population control: the drawn term indices, the raw step factors b and
    the weights, plus orbitals, S and local energies every 10 steps.

The file format does not depend on the code: a term is described by its
basis vectors and amplitudes, so a rewrite with another term order can map
its terms onto these (dense_term) and replay the walk.

Layout of this module:
  * Fock-space oracle (code-independent; uses only ipie.hamiltonians.bitstring_utils);
  * cases (problem inputs);
  * adapter for the code under test (FB1 builders, FB3 trials, FB4 walkers);
  * generate(): writes golden_<case>.npz.
"""
import os
import numpy as np
import scipy.linalg

from ipie.hamiltonians.bitstring_utils import (
    get_all_configs_u1,
    get_all_configs_u11,
    string_act,
    count_double_occupancy,
)

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_COMMIT = 'f0eda69'
OPT_FILE = 'opt_hybrid_21.h5'
NWALKERS = 4
NSTEPS = 50
STABILIZE = 5          # QR every 5 steps, as LAFQMC.build's default stabilize_freq
CHECKPOINT = 10        # orbitals, S and E_L are stored every 10 steps
COMBOS = ('uhf_uhf','uhf_ghf','ghf_ghf')   # walkers_trial

# ============================================================================ Fock-space oracle

def configs(nsite,nelec,sector=True):
    """Determinants as ints, spin orbital 2p+s. sector=True: fixed (N_up, N_down); else fixed N."""
    if sector:
        return get_all_configs_u11((nsite,nsite),nelec)
    return get_all_configs_u1(2*nsite,sum(nelec))

def _occupied(cf,norb):
    return [i for i in range(norb) if (cf>>i)&1]

def fock_one_body(A,basis,spins=(0,1)):
    """sum_{s in spins} sum_pq A_pq c+_ps c_qs on the determinant basis (A is M x M)."""
    index = {cf:i for i,cf in enumerate(basis)}
    M = A.shape[0]
    out = np.zeros((len(basis),)*2)
    for s in spins:
        for p in range(M):
            for q in range(M):
                if A[p,q]==0.:
                    continue
                for j,cf in enumerate(basis):
                    cf2,sign = string_act(cf,[(2*p+s,'cre'),(2*q+s,'des')])
                    if cf2 is None:
                        continue
                    out[index[cf2],j] += A[p,q]*sign
    return out

def fock_hamiltonian(case_inputs,basis):
    """Physical H: h + 1/2 sum_g L_g L_g (normal ordered via h - 1/2 sum L^2), or the Hubbard model."""
    h1e = case_inputs['h1e']
    if case_inputs['kind']=='hubbard':
        M = h1e.shape[0]
        H = fock_one_body(h1e,basis)
        H += np.diag([case_inputs['U']*count_double_occupancy(cf,M) for cf in basis])
        return H
    chol = case_inputs['chol']
    H = fock_one_body(h1e-.5*np.einsum('gpr,grs->ps',chol,chol),basis)
    for L in chol:
        QL = fock_one_body(L,basis)
        H += .5*np.dot(QL,QL)
    return H

def embed(U,M):
    """[U_up, U_down] (None = identity) as a 2M x 2M spin-orbital matrix, rows 2p+s."""
    out = np.eye(2*M)
    for s,Us in enumerate(U):
        if Us is not None:
            out[s::2,s::2] = Us
    return out

def fock_rotation(U,basis,M):
    """Many-body matrix of the single-particle map U: <I|U|J> = det(U_so[occ_I, occ_J])."""
    Uso = embed(U,M)
    occ = [_occupied(cf,2*M) for cf in basis]
    out = np.zeros((len(basis),)*2)
    for i,oi in enumerate(occ):
        for j,oj in enumerate(occ):
            out[i,j] = np.linalg.det(Uso[np.ix_(oi,oj)])
    return out

def slater_vector(B,basis):
    """Fock vector of the determinant with spin-orbital orbitals B (2M x N, rows 2p+s)."""
    norb,nocc = B.shape
    psi = np.zeros(len(basis))
    for i,cf in enumerate(basis):
        occ = _occupied(cf,norb)
        if len(occ)==nocc:
            psi[i] = np.linalg.det(B[occ,:])
    return psi

def spin_orbital(phi,nup=None):
    """UHF orbitals (M, Nu+Nd) [up columns, down columns] if nup is given, else GHF
    orbitals (2M, N) [up block; down block], as spin-orbital rows 2p+s."""
    if nup is None:
        M = phi.shape[0]//2
        out = np.zeros_like(phi)
        out[0::2] = phi[:M]
        out[1::2] = phi[M:]
        return out
    M,N = phi.shape
    out = np.zeros((2*M,N))
    out[0::2,:nup] = phi[:,:nup]
    out[1::2,nup:] = phi[:,nup:]
    return out

def dense_term(basis_vectors,bix,spin,p,d):
    """[U_up, U_down] of one term from its table row (code-independent).

    bix: basis index; spin, p, d: length-2 rows, unused entries -1/-1/nan.
    One-body: U_s = I + d0 x_p0 x_p0^T. Opposite spins (0,1): leg 0 up, leg 1 down.
    Same spin (s,s): U_s = (I + d0 x_p0 x_p0^T)(I + d1 x_p1 x_p1^T).
    """
    X = basis_vectors[bix]
    M = X.shape[0]
    def rank1(pp,dd):
        x = X[:,pp]
        return np.eye(M)+dd*np.outer(x,x)
    U = [None,None]
    if spin[1]<0:
        U[spin[0]] = rank1(p[0],d[0])
    elif spin[0]!=spin[1]:
        U[spin[0]] = rank1(p[0],d[0])
        U[spin[1]] = rank1(p[1],d[1])
    else:
        U[spin[0]] = np.dot(rank1(p[0],d[0]),rank1(p[1],d[1]))
    return U

def measure_lambda(table,basis_vectors,denom,H,basis,M):
    """Lambda and the relative residual of denom * sum_i a_i U_i + H = Lambda I."""
    G = np.zeros_like(H)
    for ix in range(table['a'].size):
        U = dense_term(basis_vectors,table['bix'][ix],table['spin'][ix],table['p'][ix],table['d'][ix])
        G += table['a'][ix]*fock_rotation(U,basis,M)
    X = denom*G+H
    lam = np.trace(X)/X.shape[0]
    residual = np.linalg.norm(X-lam*np.eye(X.shape[0]))/np.linalg.norm(X)
    return float(lam),float(residual)

def fock_local_energy(H,basis,trial_so,walkers_so):
    T = slater_vector(trial_so,basis)
    TH = np.dot(T,H)
    out = []
    for C in walkers_so:
        P = slater_vector(C,basis)
        out.append(np.dot(TH,P)/np.dot(T,P))
    return np.array(out)

def dense_replay(table,basis_vectors,trial_so,walkers_so,ixs,M,stabilize=STABILIZE):
    """Replay a walk with dense matrices: b = <T|U Phi>/<T|Phi> per step and walker.

    trial_so, walkers_so: spin-orbital orbitals (rows 2p+s). Returns b (nsteps, nw)
    and the walkers' mixed one-body matrices C (B^T C)^-1 B^T after the last step.
    QR every `stabilize` steps (does not change b).
    """
    C = [W.copy() for W in walkers_so]
    nsteps,nw = ixs.shape
    b = np.zeros((nsteps,nw))
    for step in range(1,nsteps+1):
        if step%stabilize==0:
            C = [np.linalg.qr(Cw)[0] for Cw in C]
        for w in range(nw):
            ix = ixs[step-1,w]
            U = embed(dense_term(basis_vectors,table['bix'][ix],table['spin'][ix],table['p'][ix],table['d'][ix]),M)
            Cn = np.dot(U,C[w])
            b[step-1,w] = np.linalg.det(np.dot(trial_so.T,Cn))/np.linalg.det(np.dot(trial_so.T,C[w]))
            C[w] = Cn
    G = [np.dot(Cw,np.linalg.solve(np.dot(trial_so.T,Cw),trial_so.T)) for Cw in C]
    return b,np.array(G)

# ============================================================================ cases

def random_cholesky_problem(nsite,nchol,seed,scale=0.2):
    """Random symmetric h (entries in [-1,1]) and the modified-Cholesky factors of a random
    positive ERI of rank nchol, as the old sor_test did."""
    from ipie.utils.linalg import modified_cholesky
    rng = np.random.RandomState(seed)
    L = rng.rand(nchol,nsite,nsite)*2-1
    L = (L+L.transpose(0,2,1))*.5*scale
    eri = np.einsum('npr,nqs->prqs',L,L)
    chol = modified_cholesky(eri.reshape((nsite**2,)*2),cmax=nsite**2,verbose=False)
    chol = chol.reshape(chol.shape[0],nsite,nsite)
    h1e = rng.rand(nsite,nsite)*2-1
    return .5*(h1e+h1e.T),chol

def random_hubbard_problem(nsite,seed):
    rng = np.random.RandomState(seed)
    h1e = rng.rand(nsite,nsite)*2-1
    return .5*(h1e+h1e.T)

CASES = {
    # name: kind, route, nsite, nelec, seed, dt1, dt2, uniform, (U), (thresh)
    'chol_ab_only_11':        dict(kind='chol',route='native',nsite=5,nelec=(1,1),seed=101,dt1=0.1,dt2=0.05,uniform='coefficient'),
    'chol_aa_only_20':        dict(kind='chol',route='native',nsite=5,nelec=(2,0),seed=102,dt1=0.1,dt2=0.05,uniform='coefficient'),
    'chol_hybrid_21':         dict(kind='chol',route='native',nsite=5,nelec=(2,1),seed=103,dt1=0.1,dt2=0.05,uniform='coefficient'),
    'chol_hybrid_21_rotation':dict(kind='chol',route='native',nsite=5,nelec=(2,1),seed=103,dt1=0.1,dt2=0.05,uniform='rotation'),
    'chol_hybrid_21_dt2_per_factor':
                              dict(kind='chol',route='native',nsite=5,nelec=(2,1),seed=103,dt1=0.1,dt2='per_factor',uniform='coefficient'),
    'chol_hybrid_21_make_shift':
                              dict(kind='chol',route='make_shift',nsite=5,nelec=(2,1),seed=103,dt1=0.1,dt2=0.05,uniform='coefficient'),
    'hubbard_21':             dict(kind='hubbard',route='native',nsite=4,nelec=(2,1),seed=104,dt1=0.1,dt2=0.05,uniform='coefficient',U=4.),
    'file_hybrid_21':         dict(kind='chol',route='file',nsite=5,nelec=(2,1),seed=105,dt1=0.1,dt2=0.05,uniform='coefficient',thresh=None),
    'file_hybrid_21_thresh':  dict(kind='chol',route='file',nsite=5,nelec=(2,1),seed=105,dt1=0.1,dt2=0.05,uniform='coefficient',thresh=2e-3),
}

def decomp_type_for(nelec):
    na,nb = nelec
    if na>1 and nb==0:
        return 'aa_only'
    if na==1 and nb==1:
        return 'ab_only'
    return 'all'

def case_inputs(name):
    """Problem arrays of a case (deterministic from its seed)."""
    spec = dict(CASES[name])
    out = dict(spec)
    out['name'] = name
    if spec['kind']=='hubbard':
        out['h1e'] = random_hubbard_problem(spec['nsite'],spec['seed'])
        out['chol'] = None
    else:
        out['h1e'],out['chol'] = random_cholesky_problem(spec['nsite'],3,spec['seed'])
    if spec['dt2']=='per_factor':
        out['dt2'] = np.linspace(0.03,0.08,out['chol'].shape[0])
    out['decomp_type'] = decomp_type_for(spec['nelec'])
    # GHF states are general (not S_z eigenstates) only where the decomposition and the
    # local energy are exact on every sector: no Cholesky or one-body shift, policy 'all'.
    out['ghf_states'] = 'general' if (spec['route']=='native' and out['decomp_type']=='all') else 'sector'
    return out

def random_orthonormal(n,k,rng):
    a = rng.rand(n,n)
    a -= a.T
    return scipy.linalg.expm(a)[:,:k]

def random_states(inputs,nwalkers=NWALKERS):
    """UHF walkers (nw, M, Nu+Nd), GHF walkers (nw, 2M, N), UHF trial (M, Nu+Nd) and GHF trial (2M, N)."""
    rng = np.random.RandomState(inputs['seed']+1000)
    M,(na,nb) = inputs['nsite'],inputs['nelec']
    def uhf():
        return np.concatenate([random_orthonormal(M,na,rng),random_orthonormal(M,nb,rng)],axis=1)
    def ghf():
        if inputs['ghf_states']=='general':
            return random_orthonormal(2*M,na+nb,rng)
        out = np.zeros((2*M,na+nb))
        out[:M,:na] = random_orthonormal(M,na,rng)
        out[M:,na:] = random_orthonormal(M,nb,rng)
        Q,_ = np.linalg.qr(rng.randn(na+nb,na+nb))
        return np.dot(out,Q)
    walkers_uhf = np.array([uhf() for _ in range(nwalkers)])
    walkers_ghf = np.array([ghf() for _ in range(nwalkers)])
    return walkers_uhf,walkers_ghf,uhf(),ghf()

# ============================================================================ adapter: the code under test
#
# FB0 wrote the data with the f0eda69 API (QCSOR(M, decomp_type) + decompose_h2/h1 +
# parse_decomposition, or make_shift first). FB1 replaced it with the builders below and
# FB4 the walkers (same channel order, same draws); the data was not regenerated. Do not
# regenerate it with this adapter: it pins f0eda69.

def build_hamiltonian(inputs,data_dir=HERE,iprint=0):
    """The decomposition of a case with the FB1 builders (same channels as f0eda69)."""
    from ipie.hamiltonians.sor_base import QCSOR,HubbardSOR
    nelec = tuple(inputs['nelec'])
    dt1,dt2,uniform = inputs['dt1'],inputs['dt2'],inputs['uniform']
    if inputs['kind']=='hubbard':
        return HubbardSOR.from_hubbard(inputs['h1e'],inputs['U'],nelec,dt1,dt2,iprint=iprint)
    if inputs['route']=='file':
        return QCSOR.from_file(os.path.join(data_dir,OPT_FILE),nelec=nelec,thresh=inputs['thresh'],iprint=iprint)
    if inputs['route']=='make_shift':
        return QCSOR.from_cholesky(inputs['h1e'],inputs['chol'],nelec,dt1,dt2,cholesky_shift='median',
                                   one_body_shift='optimal',iprint=iprint)
    return QCSOR.from_cholesky(inputs['h1e'],inputs['chol'],nelec,dt1,dt2,uniform=uniform,iprint=iprint)

def make_optimized_file(path,inputs):
    """The optimized-gauge file of the file_* cases (5 L-BFGS iterations, tied Cholesky shift)."""
    from ipie.hamiltonians.sor_base import QCSOR
    return QCSOR.optimize_from_cholesky(inputs['h1e'],inputs['chol'],tuple(inputs['nelec']),inputs['dt1'],
                                        inputs['dt2'],path,seed=0,maxiter=5,verbosity=0,overwrite=True,
                                        metadata={'purpose':'FB0 golden data'})

def term_table(ham):
    """Every term in its global order: a (normalized), bix, spin, p, d."""
    table = ham.term_table()
    return {key:table[key] for key in ('a','bix','spin','p','d')}

BASIS_TAGS = {'factor':'thc','hubbard':'hubbard','one_body':'h1'}    # f0eda69's integral tags

def basis_vectors(ham):
    return np.array(ham.basis_host),[BASIS_TAGS[kind] for kind in ham.basis_kind]

def make_trial(trial_type,psi,inputs):
    from ipie.trial_wavefunction.lafqmc_single_det import SingleDet
    from ipie.trial_wavefunction.lafqmc_single_det_ghf import SingleDetGHF
    cls = SingleDet if trial_type=='uhf' else SingleDetGHF
    return cls(psi,tuple(inputs['nelec']),inputs['nsite'])

def make_walkers(walkers_type,phi,inputs):
    from ipie.walkers.lafqmc_uhf_walkers import UHFWalkers
    from ipie.walkers.lafqmc_ghf_walkers import GHFWalkers
    M,(na,nb) = inputs['nsite'],inputs['nelec']
    cls = UHFWalkers if walkers_type=='uhf' else GHFWalkers
    walkers = cls(np.zeros((M,M)),na,nb,M,phi.shape[0],None)
    walkers.phi = np.array(phi,copy=True)
    walkers.weight = np.ones(phi.shape[0])
    return walkers

def setup(ham,inputs,combo,states):
    walkers_uhf,walkers_ghf,trial_uhf,trial_ghf = states
    walkers_type,trial_type = combo.split('_')
    trial = make_trial(trial_type,trial_uhf if trial_type=='uhf' else trial_ghf,inputs)
    walkers = make_walkers(walkers_type,walkers_uhf if walkers_type=='uhf' else walkers_ghf,inputs)
    trial.build(ham)
    walkers.build(trial)
    return walkers,trial

def overlap_inverses(walkers):
    """S (GHF trial) or [Sa, Sb] (UHF trial), as one array (nw, N, N) or a pair stacked on a new axis 0."""
    if 'S' in walkers.buff_names:
        return np.array(walkers.S)
    return [np.array(walkers.Sa),np.array(walkers.Sb)]

class _Propagator:
    """Just enough of LAFQMC for its own propagate_walkers_bare."""
    def __init__(self,ham,trial,walkers):
        self.hamiltonian,self.trial,self.walkers = ham,trial,walkers
    def propagate_walkers_bare(self):
        from ipie.qmc.lafqmc import LAFQMC
        return LAFQMC.propagate_walkers_bare(self)

def run_walk(ham,trial,walkers,seed,nsteps=NSTEPS,stabilize=STABILIZE,checkpoint=CHECKPOINT,constraint_path=True):
    """The step loop of LAFQMC.run without population control or estimators."""
    np.random.seed(seed)
    prop = _Propagator(ham,trial,walkers)
    nw = walkers.nwalkers
    out = {'ixs':np.zeros((nsteps,nw),dtype=np.int64),'b':np.zeros((nsteps,nw)),
           'weight':np.zeros((nsteps,nw)),'ckpt_steps':[],'ckpt_phi':[],'ckpt_eloc':[]}
    S_names = ['ckpt_S'] if 'S' in walkers.buff_names else ['ckpt_Sa','ckpt_Sb']
    for key in S_names:
        out[key] = []
    def snapshot(step):
        out['ckpt_steps'].append(step)
        out['ckpt_phi'].append(np.array(walkers.phi))
        S = overlap_inverses(walkers)
        for key,value in zip(S_names,S if isinstance(S,list) else [S]):
            out[key].append(np.array(value))
        out['ckpt_eloc'].append(np.array(walkers.local_energy(ham,trial)[0]))
    snapshot(0)
    for step in range(1,nsteps+1):
        if step%stabilize==0:
            walkers.reortho(trial)
        b,ixs = prop.propagate_walkers_bare()
        out['ixs'][step-1] = np.asarray(ixs)
        out['b'][step-1] = np.asarray(b)
        if constraint_path:
            b = np.clip(b,0.,None)
        walkers.weight = walkers.weight*b
        out['weight'][step-1] = np.asarray(walkers.weight)
        if step%checkpoint==0:
            snapshot(step)
    for key in ['ckpt_steps','ckpt_phi','ckpt_eloc']+S_names:
        out[key] = np.array(out[key])
    return out

def mixed_density(walkers_type,phi,trial_so,nup):
    """C (B^T C)^-1 B^T in spin-orbital rows, from code-layout orbitals."""
    G = []
    for C in phi:
        Cso = spin_orbital(C,nup) if walkers_type=='uhf' else spin_orbital(C)
        G.append(np.dot(Cso,np.linalg.solve(np.dot(trial_so.T,Cso),trial_so.T)))
    return np.array(G)

def trial_spin_orbital(trial_type,psi,nup):
    return spin_orbital(psi,nup) if trial_type=='uhf' else spin_orbital(psi)

def walkers_spin_orbital(walkers_type,phi,nup):
    return [spin_orbital(C,nup) if walkers_type=='uhf' else spin_orbital(C) for C in phi]

# ============================================================================ generate

def _row_keys(table):
    keys = []
    for ix in range(table['a'].size):
        d = np.where(np.isnan(table['d'][ix]),-99.,table['d'][ix])
        keys.append((int(table['bix'][ix]),*map(int,table['spin'][ix]),*map(int,table['p'][ix]),*map(float,d)))
    return keys

def dropped_terms(inputs,table,data_dir=HERE):
    """Terms that truncation removed: the rows of the untruncated table (same file, thresh=None)
    that are missing from `table`, with their unnormalized weights a."""
    from collections import Counter
    full = build_hamiltonian(dict(inputs,thresh=None),data_dir)
    full_table = term_table(full)
    kept = Counter(_row_keys(table))
    rows = []
    for ix,key in enumerate(_row_keys(full_table)):
        if kept[key]>0:
            kept[key] -= 1
        else:
            rows.append(ix)
    if sum(kept.values())!=0:
        raise RuntimeError(f"{inputs['name']}: the truncated table has terms the full table lacks")
    rows = np.array(rows,dtype=np.int64)
    out = {key:value[rows] for key,value in full_table.items()}
    out['a'] = out['a']*float(full.denom)
    return out

def walk_hamiltonian(H,dropped,bases,basis,M):
    """The operator the truncated walk projects: H + sum_dropped a_i (U_i - I) ("H minus the dropped terms")."""
    out = H.copy()
    for ix in range(dropped['a'].size):
        U = dense_term(bases,dropped['bix'][ix],dropped['spin'][ix],dropped['p'][ix],dropped['d'][ix])
        out += dropped['a'][ix]*(fock_rotation(U,basis,M)-np.eye(H.shape[0]))
    return out

def lambda_closed_form(ham,inputs):
    """Lambda as the code defines it (for comparison with the measured one).

    f0eda69 (which wrote the data): denom + mu.N + E_c for files, denom + E0 otherwise
    (make_shift put its constants in E0). FB1 onwards: ham.Lambda in every case."""
    if hasattr(ham,'Lambda'):
        return float(ham.Lambda)
    denom = float(ham.denom)
    if inputs['route']=='file':
        mu = np.asarray(ham.mu)
        return denom+float(np.dot(mu,inputs['nelec']))+float(ham.cholesky_energy)
    return denom+float(ham.E0)

def generate_case(name,data_dir=HERE,iprint=0):
    inputs = case_inputs(name)
    M,nelec = inputs['nsite'],tuple(inputs['nelec'])
    ham = build_hamiltonian(inputs,data_dir,iprint=iprint)
    table = term_table(ham)
    bases,tags = basis_vectors(ham)
    sector_basis = configs(M,nelec,sector=True)
    full_basis = configs(M,nelec,sector=False)
    H_sector = fock_hamiltonian(inputs,sector_basis)
    H_full = fock_hamiltonian(inputs,full_basis)
    truncated = inputs['route']=='file' and inputs.get('thresh') is not None
    dropped = dropped_terms(inputs,table,data_dir) if truncated else None
    H_walk = walk_hamiltonian(H_sector,dropped,bases,sector_basis,M) if truncated else H_sector
    lam,residual = measure_lambda(table,bases,float(ham.denom),H_walk,sector_basis,M)
    lam_closed = lambda_closed_form(ham,inputs)
    if residual>1e-10 or abs(lam-lam_closed)>1e-9*max(1.,abs(lam)):
        raise RuntimeError(f'{name}: Lambda {lam} (residual {residual}) vs closed form {lam_closed}')

    out = {'meta/name':name,'meta/source_commit':SOURCE_COMMIT,'meta/kind':inputs['kind'],
           'meta/route':inputs['route'],'meta/decomp_type':inputs['decomp_type'],
           'meta/uniform':inputs['uniform'],'meta/ghf_states':inputs['ghf_states'],
           'meta/nsite':M,'meta/nelec':np.array(nelec),'meta/seed':inputs['seed'],
           'meta/dt1':inputs['dt1'],'meta/dt2':np.atleast_1d(inputs['dt2']),
           'meta/numpy_version':np.__version__}
    if inputs['kind']=='hubbard':
        out['meta/U'] = inputs['U']
    if inputs['route']=='file':
        out['meta/opt_file'] = OPT_FILE
        out['meta/thresh'] = np.nan if inputs['thresh'] is None else inputs['thresh']
        out['ham/mu'] = np.array(ham.mu)
        out['ham/cholesky_shift'] = (np.zeros((0,2)) if ham.cholesky_shift is None else np.array(ham.cholesky_shift))
        out['ham/cholesky_energy'] = float(ham.cholesky_energy)
    out['input/h1e'] = inputs['h1e']
    if inputs['chol'] is not None:
        out['input/chol'] = inputs['chol']
    for key,value in table.items():
        out[f'table/{key}'] = value
    out['ham/nterms'] = int(ham.nterms)
    out['ham/denom'] = float(ham.denom)
    out['ham/E0'] = float(ham.E0)
    out['ham/h1'] = np.array(ham.h1)
    out['ham/v0'] = np.array(ham.v0)
    out['ham/bases'] = bases
    out['ham/basis_tags'] = np.array(tags)
    out['ham/lambda'] = lam
    out['ham/lambda_residual'] = residual
    out['ham/lambda_closed_form'] = lam_closed
    out['fock/H_sector'] = H_sector
    out['fock/H_walk'] = H_walk
    if truncated:
        for key,value in dropped.items():
            out[f'dropped/{key}'] = value

    states = random_states(inputs)
    for key,value in zip(('walkers_uhf','walkers_ghf','trial_uhf','trial_ghf'),states):
        out[f'states/{key}'] = value
    nup = nelec[0]
    for c,combo in enumerate(COMBOS):
        walkers_type,trial_type = combo.split('_')
        walkers,trial = setup(ham,inputs,combo,states)
        psi = states[2] if trial_type=='uhf' else states[3]
        trial_so = trial_spin_orbital(trial_type,psi,nup)
        eloc,e1,e2 = walkers.local_energy(ham,trial)
        eloc_fock = fock_local_energy(H_full,full_basis,trial_so,walkers_spin_orbital(walkers_type,walkers.phi,nup))
        if np.max(np.abs(np.asarray(eloc)-eloc_fock))>1e-9*max(1.,np.max(np.abs(eloc_fock))):
            raise RuntimeError(f'{name} {combo}: local energy {eloc} vs Fock {eloc_fock}')
        out[f'eloc/{combo}/eloc'] = np.asarray(eloc)
        out[f'eloc/{combo}/e1'] = np.asarray(e1)
        out[f'eloc/{combo}/e2'] = np.asarray(e2)
        out[f'eloc/{combo}/fock'] = eloc_fock

        seed = 7000+100*c+inputs['seed']
        walk = run_walk(ham,trial,walkers,seed)
        out[f'walk/{combo}/seed'] = seed
        for key,value in walk.items():
            out[f'walk/{combo}/{key}'] = value
        # Code-independent checks of the recorded walk.
        b_dense,G_dense = dense_replay(table,bases,trial_so,walkers_spin_orbital(walkers_type,states[0 if walkers_type=='uhf' else 1],nup),walk['ixs'],M)
        b_err = np.max(np.abs(b_dense-walk['b'])/np.maximum(1.,np.abs(b_dense)))
        G_code = mixed_density(walkers_type,walk['ckpt_phi'][-1],trial_so,nup)
        G_err = np.max(np.abs(G_dense-G_code))/max(1.,np.max(np.abs(G_dense)))
        if b_err>1e-8 or G_err>1e-8:
            raise RuntimeError(f'{name} {combo}: dense replay disagrees (b {b_err:.2e}, G {G_err:.2e})')
        eloc_ckpt_fock = np.array([fock_local_energy(H_full,full_basis,trial_so,walkers_spin_orbital(walkers_type,phi,nup))
                                   for phi in walk['ckpt_phi']])
        out[f'walk/{combo}/ckpt_eloc_fock'] = eloc_ckpt_fock
        e_err = np.max(np.abs(eloc_ckpt_fock-walk['ckpt_eloc'])/np.maximum(1.,np.abs(eloc_ckpt_fock)))
        if e_err>1e-8:
            raise RuntimeError(f'{name} {combo}: checkpoint local energies disagree with Fock space ({e_err:.2e})')
        out[f'walk/{combo}/replay_b_error'] = b_err
        out[f'walk/{combo}/replay_G_error'] = G_err
        out[f'walk/{combo}/killed'] = int(np.count_nonzero(walk['b']<0))
    path = os.path.join(data_dir,f'golden_{name}.npz')
    np.savez_compressed(path,**out)
    return path,out

def generate(names=None,data_dir=HERE,remake_opt_file=False,iprint=0):
    names = list(CASES) if names is None else list(names)
    opt_path = os.path.join(data_dir,OPT_FILE)
    if any(CASES[n]['route']=='file' for n in names) and (remake_opt_file or not os.path.exists(opt_path)):
        make_optimized_file(opt_path,case_inputs('file_hybrid_21'))
    written = []
    for name in names:
        path,out = generate_case(name,data_dir,iprint=iprint)
        written.append((name,path,out))
    return written

def load(name,data_dir=HERE):
    with np.load(os.path.join(data_dir,f'golden_{name}.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def inputs_from_golden(data):
    """Case inputs from the stored arrays (not regenerated from the seed)."""
    meta = {k[5:]:data[k] for k in data if k.startswith('meta/')}
    out = {'name':str(meta['name']),'kind':str(meta['kind']),'route':str(meta['route']),
           'decomp_type':str(meta['decomp_type']),'uniform':str(meta['uniform']),
           'ghf_states':str(meta['ghf_states']),'nsite':int(meta['nsite']),
           'nelec':tuple(int(x) for x in meta['nelec']),'seed':int(meta['seed']),
           'dt1':float(meta['dt1']),'h1e':data['input/h1e'],'chol':data.get('input/chol')}
    dt2 = np.asarray(meta['dt2'],dtype=np.float64)
    out['dt2'] = float(dt2[0]) if CASES[out['name']]['dt2']!='per_factor' else dt2
    if out['kind']=='hubbard':
        out['U'] = float(meta['U'])
    if out['route']=='file':
        thresh = float(meta['thresh'])
        out['thresh'] = None if np.isnan(thresh) else thresh
    return out

def states_from_golden(data):
    return tuple(data[f'states/{k}'] for k in ('walkers_uhf','walkers_ghf','trial_uhf','trial_ghf'))

def table_from_golden(data,prefix='table'):
    return {k:data[f'{prefix}/{k}'] for k in ('a','bix','spin','p','d')}
