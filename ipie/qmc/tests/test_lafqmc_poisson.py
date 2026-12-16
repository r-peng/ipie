"""FB8 (force-bias roadmap): the Poisson-time LAFQMC driver (qmc/lafqmc_poisson.py) on the FB4/FB5 walkers.

* Free projection (no constraint, no population control) against exact imaginary-time projection in
  Fock space: after intervals of total time t, the mean weight is <T|P(t)|Phi0>/<T|Phi0> and the mixed
  energy <T|H P(t)|Phi0>/<T|P(t)|Phi0>, with P(t) = exp(-t (H - E0 - (Lambda - norm) - E_shift)), within
  the error bars of independent walkers (|z| < 4); for rate 1, and for rate 1.2 with an energy shift
  (event weights 1/rate make the weights log-normal, so that case runs half as long).
* The interval length is pop_control_freq / norm and the event counts are Poisson with mean
  rate * pop_control_freq. A one-body shift mu = 3 makes Lambda - norm = mu.N + E_c about 9 (3% of
  norm), so the counts and the rate-1.2 end factor tell norm from Lambda.
* A walker without events gets exactly the interval's end factor; removed walkers (weight 0) are
  not propagated; force bias is refused.
* PLAFQMC.run end to end with the constraint and population control.
"""
import tempfile

import numpy as np
import pytest
from scipy.linalg import expm

from ipie.hamiltonians.force_bias import ForceBias
from ipie.hamiltonians.sor_base import QCSOR
from ipie.hamiltonians.tests.fock_oracle import Fock, problem
from ipie.trial_wavefunction.lafqmc_single_det import SingleDet
from ipie.walkers.lafqmc_uhf_walkers import UHFWalkers
from ipie.qmc.lafqmc_poisson import PLAFQMC
from ipie.qmc.tests.lafqmc_golden import golden

pytestmark = pytest.mark.unit

M = 4
E0 = 0.3
NELEC = (2, 1)


def system():
    """The FB5 driver test's system (tied median Cholesky shift, KAPPA diagonal) with a one-body shift
    mu = 3, so that Lambda - norm = mu.N + E_c is large."""
    h, chol = problem(M, 3, 5, scale=0.5)
    ham = QCSOR.from_cholesky(h, chol, NELEC, 0.1, 0.5, cholesky_shift='median', diagonal='kappa',
                              one_body_shift=(3., 3.), thresh=None, E0=E0)
    return ham, h, chol


def make_plafqmc(nw, seed, **kw):
    ham, h, chol = system()
    _, v = np.linalg.eigh(h)
    B = np.concatenate([v[:, :NELEC[0]], v[:, :NELEC[1]]], axis=1)
    trial = SingleDet(B, NELEC, M)
    walkers = UHFWalkers(B, NELEC[0], NELEC[1], M, nw, None)
    afqmc = PLAFQMC.build(ham, trial, walkers, seed=seed, verbose=False, **kw)
    return afqmc, ham, h, chol


@pytest.mark.parametrize('rate,shift,checks', [(1.0, 0.0, (10, 20)), (1.2, 3.0, (5, 10))])
def test_poisson_free_projection(rate, shift, checks):
    nw, intervals, interval_steps = 600, max(checks), 5
    afqmc, ham, h, chol = make_plafqmc(nw, seed=17)
    afqmc.prepare(verbose=False)
    walkers, trial = afqmc.walkers, afqmc.trial
    ch = walkers.channels
    np.testing.assert_allclose([ch.Lambda, ch.norm], [ham.Lambda, ham.denom], rtol=1e-14)
    assert ch.Lambda - ch.norm > 8.                                              # mu.N + E_c
    tau = afqmc.poisson_tau_from_pop_control_freq(interval_steps)
    np.testing.assert_allclose(tau, interval_steps/ch.norm, rtol=1e-15)
    phi0 = walkers.phi[0].copy()
    weights, eloc, all_counts = [walkers.weight.copy()], [walkers.local_energy()[0]], []
    for _ in range(intervals):
        b, counts = afqmc.propagate_walkers_bare_poisson(tau, rate=rate, energy_shift=shift)
        walkers.weight = walkers.weight*b
        walkers.reortho()
        weights.append(walkers.weight.copy())
        eloc.append(walkers.local_energy()[0])
        all_counts.append(np.asarray(counts))
    assert walkers.nonfinite_failures == walkers.qr_failures == walkers.singular_failures == 0
    # Poisson event counts with mean rate * interval_steps (variance equal to the mean).
    counts = np.concatenate(all_counts)
    mean = rate*interval_steps
    assert abs(counts.mean() - mean) < 4*np.sqrt(mean/counts.size)
    F = Fock(M, NELEC)
    one = np.eye(len(F.basis))
    H = F.H_cholesky(h, chol) + E0*one
    generator = H - (E0 + ch.Lambda - ch.norm + shift)*one
    T = golden.slater_vector(golden.spin_orbital(np.concatenate(trial.psi, axis=1), NELEC[0]), F.basis)
    v0 = golden.slater_vector(golden.spin_orbital(phi0, NELEC[0]), F.basis)
    for n in checks:
        v = expm(-n*tau*generator) @ v0
        w, e = weights[n], eloc[n]
        mean_w, err = w.mean(), w.std()/np.sqrt(nw)
        exact = T@v/(T@v0)
        assert abs(mean_w - exact) < 4*err, f'n={n}: mean weight {mean_w} vs exact {exact} +- {err}'
        # Resolved: the projection (rate 1), or the energy shift (the other case), moves the weight by > 3 err.
        unshifted = T@expm(-n*tau*(generator + shift*one))@v0/(T@v0)
        assert abs(exact - (1. if shift == 0. else unshifted)) > 3*err
        R = np.sum(w*e)/np.sum(w)
        errR = np.sqrt(np.var(w*(e - R))/nw)/abs(mean_w)
        exact_E = T@H@v/(T@v)
        assert abs(R - exact_E) < 4*errR, f'n={n}: mixed energy {R} vs exact {exact_E} +- {errR}'


def test_removed_walkers_are_not_propagated():
    afqmc, *_ = make_plafqmc(6, seed=3)
    afqmc.prepare(verbose=False)
    walkers = afqmc.walkers
    walkers.weight[2] = 0.
    before = walkers.phi[2].copy()
    b, counts = afqmc.propagate_walkers_bare_poisson(afqmc.poisson_tau_from_pop_control_freq(20))
    assert counts[2] > 0
    np.testing.assert_array_equal(walkers.phi[2], before)
    assert b[2] == 1.                                                            # rate 1, no shift: end factor 1


def test_interval_end_factor():
    """A walker with no event in the interval gets exactly exp(tau ((rate - 1) norm + E_shift))."""
    afqmc, *_ = make_plafqmc(200, seed=8)
    afqmc.prepare(verbose=False)
    norm, rate, shift, tau = afqmc.walkers.channels.norm, 1.2, 0.7, 1e-3
    b, counts = afqmc.propagate_walkers_bare_poisson(tau, rate=rate, energy_shift=shift)
    idle = np.asarray(counts) == 0
    assert 0 < idle.sum() < idle.size
    np.testing.assert_allclose(b[idle], np.exp(tau*((rate - 1.)*norm + shift)), rtol=1e-15)


def test_force_bias_is_refused():
    afqmc, ham, *_ = make_plafqmc(4, seed=1, num_steps_per_block=2, num_blocks=1)
    afqmc.force_bias = ForceBias(ham, 3.)
    with tempfile.TemporaryDirectory() as d, pytest.raises(NotImplementedError, match='force-bias-off'):
        afqmc.run(estimator_filename=f'{d}/estimates.h5', dirname=None, verbose=False)


def test_run(capsys):
    """PLAFQMC.run with the constraint and population control: it runs and reports every block."""
    nw, steps, blocks = 30, 10, 3
    afqmc, ham, *_ = make_plafqmc(nw, seed=4, num_steps_per_block=steps, num_blocks=blocks)
    with tempfile.TemporaryDirectory() as d:
        afqmc.run(estimator_filename=f'{d}/estimates.h5', dirname=None, prop_interval=5)
    out = capsys.readouterr().out
    assert '# LAFQMC walk:' in out and 'poisson_rate= 1.0' in out
    assert afqmc.walk_info['norm'] == ham.denom and not afqmc.walk_info['force_bias']
    assert np.all(np.isfinite(afqmc.walkers.weight)) and np.any(afqmc.walkers.weight > 0)
    assert np.all(np.isfinite(afqmc.walkers.local_energy()[0]))
