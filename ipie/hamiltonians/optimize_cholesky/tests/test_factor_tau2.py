"""Step 15 (tau2 roadmap step A): a two-body scale tau2 per rotated factor.

tau2 may be a scalar or an (r,) array; entry g scales factor g's channels:
weights (branch factor)/tau2[g] and |d_L d_R| = |W| tau2[g]. Checked here:
  * a uniform array is stored as a float and runs the scalar arithmetic, bit for bit;
  * per-factor tau2 is exact in Fock space for every policy, map and shift form;
  * the mode-space losses equal the dense pairwise sums, the weighted loss is
    independent of tau2 at fixed t (so is the weighted one-body shift), and the
    raw loss is affine in each tau2[g] (pairs within a factor commute);
  * partition intervals use each source's own factor, and every gradient
    (fixed, fixed_z, relaxed with a binding box; weighted and raw) matches
    central differences in O and in the Cholesky shift;
  * format 4 files store tau2 per factor and reproduce H on the sector;
    version 3 files still load, and an unknown amplitude_scale is refused;
  * QCSOR.optimize_from_cholesky passes dt2 arrays through and builds
    dt2='band' from the bands at its starting gauge and shift;
  * fixed_gauge_commutator_loss with a per-vector dt2 equals the legacy
    make_shift + decompose_h2(dt array) route, which is QCSOR.from_cholesky with the
    median Cholesky shift, the make_shift mu and a per-factor tau2 since the sor_base
    rewrite (force-bias roadmap FB1, FB9).
"""

from contextlib import ExitStack
from dataclasses import fields, replace
import itertools
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

from ipie.hamiltonians.optimize_cholesky.channels import (
    build_fixed_decomposition,
    leg_log_bases,
    source_log_tau2,
    tau2_value,
)
from ipie.hamiltonians.optimize_cholesky.gradients import (
    GaugeEvaluator,
    fixed_partition_gradient,
    normalized_partition_gradient,
    relaxed_gauge_gradient,
)
from ipie.hamiltonians.optimize_cholesky.loss import commutator_loss, objective_loss, raw_loss
from ipie.hamiltonians.optimize_cholesky.models import InnerOptions
from ipie.hamiltonians.optimize_cholesky.optimizers import band_tau2, factor_bands, resolve_cholesky_shift
from ipie.hamiltonians.optimize_cholesky.partitions import optimize_partitions, partition_bounds, with_partitions
from ipie.hamiltonians.optimize_cholesky.problem import build_gauge_state, exponential_gauge, prepare_problem
from ipie.hamiltonians.optimize_cholesky.shift import optimal_shift
from ipie.hamiltonians.optimize_cholesky.tests.test_channels import check_norm, example_tensors, physical2MB
from ipie.hamiltonians.optimize_cholesky.tests.test_cholesky_gradients import (
    TIGHT,
    central_error,
    check_gradients,
    evaluate,
    skew,
)
from ipie.hamiltonians.optimize_cholesky.tests.test_cholesky_shift import (
    MAPS,
    SECTORS,
    TAU1,
    dense_loss,
    fixture,
    green_function,
    one_body_shift,
    sector,
    shift_of,
)
from ipie.hamiltonians.optimize_cholesky.tests.test_io_sor import (
    assert_same_qcsor,
    sector_lambda,
    sor_green_function,
)
from ipie.hamiltonians.optimize_cholesky.tests.test_make_shift import tensors
from ipie.hamiltonians.optimize_cholesky.tests.tolerance import assert_close, assert_same_evaluation

try:
    import h5py
    from ipie.hamiltonians.optimize_cholesky.io import FORMAT_VERSION, save_decomposition
    HAVE_H5PY = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_H5PY = False

try:
    from ipie.hamiltonians.sor_base import QCSOR, _read_decomposition_file
    HAVE_SOR = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_SOR = False

TAU2 = np.array([.04, .013])        # the fixture has two factors
KINDS = (None, "tied", "split")
MODES = ("fixed", "fixed_z", "relaxed")
# (sector, shift) cases whose relaxed solution has active amplitude bounds under a box of
# 1.05 x the smallest feasible one (checked in the tests that use them).
BINDING = (((2, 1), "split"), ((2, 2), "split"), ((2, 0), "tied"))


def cholesky_shift(kind, problem):
    return None if kind is None else shift_of(kind, problem)


def build(problem, gauge, tau2, mu=None, partition="balanced_log", t=.1, **kwargs):
    return build_fixed_decomposition(problem, gauge, TAU1, tau2, t, partition=partition,
                                     shift=one_body_shift(problem), cholesky_shift=mu, **kwargs)


def minimum_limit(evaluator, O, mu=None):
    """Smallest amplitude limit that leaves every source a feasible t (per-factor tau2)."""
    two = evaluator.decomposition(O, cholesky_shift=mu).two_body
    logs, _ = leg_log_bases(two.spin_eigenvalues, two.sources, source_log_tau2(two.tau2, two.sources.bix),
                            two.partition)
    top = logs.max(axis=2)
    return float(np.exp(np.max(top.sum(axis=1)/2)))


def active_bounds(result):
    """Number of sources of an inner result whose t sits exactly on an interval end."""
    return int(np.sum((result.t == result.bounds[:, 0]) | (result.t == result.bounds[:, 1])))


def array_fields(record):
    """Every array-valued field of a dataclass record, by name."""
    return {f.name: getattr(record, f.name) for f in fields(record)
            if isinstance(getattr(record, f.name), np.ndarray)}


def assert_identical_decompositions(test, a, b):
    """Bitwise equality of the tables, amplitudes, t and weights of two decompositions."""
    test.assertEqual(a.two_body.table, b.two_body.table)
    test.assertEqual(a.one_body.table, b.one_body.table)
    np.testing.assert_array_equal(a.two_body.amplitudes, b.two_body.amplitudes)
    np.testing.assert_array_equal(a.two_body.t, b.two_body.t)
    test.assertEqual(a.denom, b.denom)


class ValueTests(unittest.TestCase):
    def test_scalar_and_uniform_values_are_floats(self):
        for value in (.04, np.float64(.04), np.array(.04), np.full(3, .04), [.04, .04, .04]):
            with self.subTest(value=value):
                result = tau2_value(value, 3)
                self.assertIs(type(result), float)
                self.assertEqual(result, .04)

    def test_per_factor_values_are_read_only_arrays(self):
        result = tau2_value([.04, .02, .01], 3)
        self.assertIsInstance(result, np.ndarray)
        self.assertFalse(result.flags.writeable)
        np.testing.assert_array_equal(result, [.04, .02, .01])

    def test_invalid_values(self):
        for value, message in ((0., "positive"), (-.1, "positive"), (np.nan, "positive"), (True, "positive"),
                               ([.04, -.01, .02], "positive"), ([.04, 0., .02], "positive"),
                               ([.04, np.nan, .02], "NaN"), ([True, False, True], "positive"),
                               ([.04, .02], r"shape \(3,\)"), (np.ones((3, 1)), r"shape \(3,\)"), ([], r"shape")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                tau2_value(value, 3)

    def test_builders_and_evaluator_check_the_length(self):
        problem, gauge = fixture((2, 1))
        with self.assertRaisesRegex(ValueError, r"shape \(2,\)"):
            build(problem, gauge, [.04, .02, .01])
        with self.assertRaisesRegex(ValueError, r"shape \(2,\)"):
            GaugeEvaluator(problem, tau1=TAU1, tau2=[.04, .02, .01])
        evaluator = GaugeEvaluator(problem, tau1=TAU1, tau2=.04)
        with self.assertRaisesRegex(ValueError, "positive"):
            evaluator.with_tau2([.04, -1.])


class UniformTests(unittest.TestCase):
    def test_uniform_array_is_bitwise_the_scalar(self):
        """Builders, evaluator methods and inner solves: an all-equal array runs the scalar arithmetic."""
        for nelec, partition, kind in itertools.product(SECTORS, MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                a, b = build(problem, gauge, .04, mu, partition), build(problem, gauge, np.full(2, .04), mu, partition)
                self.assertIs(type(b.two_body.tau2), float)
                assert_identical_decompositions(self, a, b)
                scalar = GaugeEvaluator(problem, tau1=TAU1, tau2=.04, partition=partition, cholesky_shift=mu,
                                        shift=one_body_shift(problem))
                uniform = scalar.with_tau2([.04, .04])
                self.assertIs(type(uniform.tau2), float)
                for mode in MODES:
                    x, y = evaluate(scalar, mode, gauge.O), evaluate(uniform, mode, gauge.O)
                    self.assertEqual(x.loss, y.loss)
                    for name, value in array_fields(x).items():
                        np.testing.assert_array_equal(getattr(y, name), value, err_msg=f"{mode} {name}")
                    assert_identical_decompositions(self, x.decomposition, y.decomposition)

    def test_with_tau2_is_a_fresh_evaluator(self):
        problem, gauge = fixture((2, 1))
        mu = shift_of("tied", problem)
        original = GaugeEvaluator(problem, tau1=TAU1, tau2=.04, cholesky_shift=mu)
        copy = original.with_tau2(TAU2)
        fresh = GaugeEvaluator(problem, tau1=TAU1, tau2=TAU2, cholesky_shift=mu)
        self.assertEqual(original.tau2, .04)
        np.testing.assert_array_equal(copy.tau2, TAU2)
        for mode in MODES:
            with self.subTest(mode=mode):
                x, y = evaluate(copy, mode, gauge.O), evaluate(fresh, mode, gauge.O)
                self.assertEqual(x.loss, y.loss)
                np.testing.assert_array_equal(x.gradient_O, y.gradient_O)


class ForwardTests(unittest.TestCase):
    def test_sector_hamiltonian_is_exact(self):
        """sum_i a_i U_i = lambda_electronic I - H on the sector with per-factor tau2."""
        for nelec, partition, kind in itertools.product(SECTORS, MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                decomposition = build(problem, gauge, TAU2, cholesky_shift(kind, problem), partition)
                basis, basis_map = sector(problem)
                H = physical2MB(problem.data.h1, problem.data.eri, basis, basis_map)
                G = green_function(decomposition, basis, basis_map, problem.data.nbasis)
                check_norm(G, decomposition.lambda_electronic*np.eye(len(basis)) - H)

    def test_channels_carry_their_factors_tau2(self):
        """Weights are (branch factor)/tau2[g]; d_L d_R = -lambda_L lambda_R tau2[g] with the leg spins."""
        for nelec, partition, kind in itertools.product(SECTORS, MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                two = build(problem, gauge, TAU2, cholesky_shift(kind, problem), partition).two_body
                np.testing.assert_array_equal(two.factor_tau2, TAU2)
                self.assertFalse(two.uniform_tau2)
                table, sources = two.table, two.sources
                np.testing.assert_array_equal(table.a, sources.channel_weight/TAU2[table.bix])
                lam = two.spin_eigenvalues
                W = lam[table.spins[:, 0], table.bix, table.modes[:, 0]]*lam[table.spins[:, 1], table.bix,
                                                                             table.modes[:, 1]]
                assert_close(table.d[:, 0]*table.d[:, 1], -W*TAU2[table.bix], label="d_L d_R")

    def test_mode_space_losses_equal_the_dense_sums(self):
        for nelec, kind in itertools.product(SECTORS, KINDS):
            with self.subTest(nelec=nelec, shift=kind):
                problem, gauge = fixture(nelec)
                decomposition = build(problem, gauge, TAU2, cholesky_shift(kind, problem))
                assert_close(objective_loss(decomposition), dense_loss(decomposition), label="weighted")
                assert_close(raw_loss(decomposition), dense_loss(decomposition, weighted=False), label="raw")

    def test_weighted_loss_and_shift_do_not_depend_on_tau2(self):
        """At fixed t the weighted loss and the weighted one-body shift are the same for any tau2."""
        for nelec, partition, kind in itertools.product(SECTORS, MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                reference = build(problem, gauge, .04, mu, partition)
                for tau2 in (TAU2, np.array([.002, .07]), .3):
                    decomposition = build(problem, gauge, tau2, mu, partition)
                    assert_close(objective_loss(decomposition), objective_loss(reference), label="L_w")
                    assert_close(optimal_shift(decomposition), optimal_shift(reference), label="mu_1")

    def test_raw_loss_is_affine_in_each_factors_tau2(self):
        """Pairs within one factor commute, so L_raw has no tau2[g]^2 term."""
        for nelec, kind in itertools.product(SECTORS, KINDS):
            problem, gauge = fixture(nelec)
            mu = cholesky_shift(kind, problem)
            for g in range(2):
                with self.subTest(nelec=nelec, shift=kind, factor=g):
                    def loss(scale):
                        tau2 = TAU2.copy()
                        tau2[g] *= scale
                        return raw_loss(build(problem, gauge, tau2, mu))
                    values = [loss(s) for s in (1., 2., 3.)]
                    assert_close(values[2] - values[1], values[1] - values[0], scale=values[2], label="affine")
                    self.assertGreater(abs(values[1] - values[0]), 1e-6*values[0])


class InnerTests(unittest.TestCase):
    def test_intervals_use_each_sources_factor(self):
        for nelec, partition, kind in itertools.product(SECTORS, MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                bounds = partition_bounds(build(problem, gauge, TAU2, mu, partition), amplitude_limit=.5)
                bix = build(problem, gauge, .04, mu, partition).two_body.sources.bix
                for g, tau2 in enumerate(TAU2):
                    alone = partition_bounds(build(problem, gauge, float(tau2), mu, partition), amplitude_limit=.5)
                    assert_close(bounds[bix == g], alone[bix == g], label=f"factor {g}")

    def test_relaxed_weighted_solution_does_not_depend_on_tau2(self):
        """With no bound active, the relaxed weighted solution and its gradients are tau2-free."""
        for nelec, partition, kind in itertools.product(((2, 1), (2, 0), (2, 2)), MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                a = GaugeEvaluator(problem, tau1=TAU1, tau2=.04, partition=partition, cholesky_shift=mu,
                                   cholesky_gradient=kind).relaxed(gauge.O, t0=0., options=TIGHT)
                b = GaugeEvaluator(problem, tau1=TAU1, tau2=TAU2, partition=partition, cholesky_shift=mu,
                                   cholesky_gradient=kind).relaxed(gauge.O, t0=0., options=TIGHT)
                result = b.inner_result
                self.assertFalse(np.any(np.isclose(result.t, result.bounds[:, 0], rtol=0, atol=1e-12)
                                        | np.isclose(result.t, result.bounds[:, 1], rtol=0, atol=1e-12)))
                assert_close(b.decomposition.two_body.t, a.decomposition.two_body.t, rtol=1e-9, scale=1., label="t")
                assert_same_evaluation(b, a, rtol=1e-9)
                if kind is not None:
                    assert_close(b.cholesky_gradient, a.cholesky_gradient, rtol=1e-9, label="mu gradient")

    def test_inner_solve_with_a_binding_box_is_exact(self):
        """A box just above the smallest feasible one binds; the solution stays exact in Fock space."""
        for (nelec, kind), partition, loss_kind in itertools.product(BINDING, MAPS, ("weighted", "raw")):
            with self.subTest(nelec=nelec, shift=kind, partition=partition, loss_kind=loss_kind):
                problem, gauge = fixture(nelec)
                mu = shift_of(kind, problem)
                evaluator = GaugeEvaluator(problem, tau1=TAU1, tau2=TAU2, partition=partition, cholesky_shift=mu)
                limit = 1.05*minimum_limit(evaluator, gauge.O)
                start = build(problem, gauge, TAU2, mu, partition, t=0.)
                start = with_partitions(start, partition_bounds(start, amplitude_limit=limit).mean(axis=1))
                result = optimize_partitions(start, replace(TIGHT, amplitude_limit=limit), loss_kind=loss_kind)
                self.assertTrue(result.converged)
                self.assertGreater(active_bounds(result), 0)
                decomposition = result.decomposition
                self.assertLessEqual(np.max(np.abs(decomposition.two_body.table.d)), limit*(1 + 1e-12))
                basis, basis_map = sector(problem)
                H = physical2MB(problem.data.h1, problem.data.eri, basis, basis_map)
                G = green_function(decomposition, basis, basis_map, problem.data.nbasis)
                check_norm(G, decomposition.lambda_electronic*np.eye(len(basis)) - H)


class GradientTests(unittest.TestCase):
    def check_gauge_direction(self, evaluator, mode, O, inner, rng):
        center = evaluate(evaluator, mode, O, inner=inner)
        t0 = center.decomposition.two_body.t if mode == "relaxed" else None
        K = skew(rng, evaluator.problem.data.nchol)
        error = central_error(lambda s: evaluate(evaluator, mode, expm(s*K) @ O, t0=t0, inner=inner).loss,
                              float(np.sum(center.gradient_O*(K @ O))),
                              np.linalg.norm(center.gradient_O)*np.linalg.norm(K @ O))
        self.assertLess(error, 1e-6)
        return center

    def test_gradients_match_central_differences(self):
        """Every mode, both losses and maps, with a tight amplitude box."""
        rng = np.random.default_rng(21)
        for nelec, partition, kind, loss_kind in itertools.product(((2, 1), (2, 0), (2, 2)), MAPS, KINDS,
                                                                   ("weighted", "raw")):
            problem, gauge = fixture(nelec)
            mu = cholesky_shift(kind, problem)
            evaluator = GaugeEvaluator(problem, tau1=TAU1, tau2=TAU2, partition=partition, loss_kind=loss_kind,
                                       shift=one_body_shift(problem), cholesky_shift=mu, cholesky_gradient=kind)
            inner = replace(TIGHT, amplitude_limit=1.05*minimum_limit(evaluator, gauge.O))
            for mode in MODES:
                with self.subTest(nelec=nelec, partition=partition, shift=kind, loss_kind=loss_kind, mode=mode):
                    if kind is None:
                        self.check_gauge_direction(evaluator, mode, gauge.O, inner, rng)
                    else:
                        check_gradients(self, evaluator, mode, gauge.O, kind, rng, inner=inner)

    def test_relaxed_gradients_with_active_bounds(self):
        """The moving interval ends use each source's own factor tau2: central differences agree."""
        rng = np.random.default_rng(22)
        for (nelec, kind), partition, loss_kind in itertools.product(BINDING, MAPS, ("weighted", "raw")):
            with self.subTest(nelec=nelec, shift=kind, partition=partition, loss_kind=loss_kind):
                problem, gauge = fixture(nelec)
                evaluator = GaugeEvaluator(problem, tau1=TAU1, tau2=TAU2, partition=partition, loss_kind=loss_kind,
                                           shift=one_body_shift(problem), cholesky_shift=shift_of(kind, problem),
                                           cholesky_gradient=kind)
                inner = replace(TIGHT, amplitude_limit=1.05*minimum_limit(evaluator, gauge.O))
                center = check_gradients(self, evaluator, "relaxed", gauge.O, kind, rng, inner=inner)
                self.assertGreater(active_bounds(center.inner_result), 0)
                self.assertGreater(np.max(np.abs(center.bound_correction_O)), 1e-6)

    def test_public_functions_match_the_evaluator(self):
        inner = InnerOptions(optimize_shift=True, max_sweeps=20000)
        for nelec, partition, kind in itertools.product(((2, 1), (2, 0), (2, 2)), MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                evaluator = GaugeEvaluator(problem, tau1=TAU1, tau2=TAU2, partition=partition,
                                           cholesky_shift=cholesky_shift(kind, problem), cholesky_gradient=kind)
                a = evaluator.fixed(gauge.O, t=.1)
                b = fixed_partition_gradient(problem, a.decomposition, cholesky_gradient=kind)
                c = evaluator.fixed_z(gauge.O, z=.3)
                d = normalized_partition_gradient(problem, c.decomposition, cholesky_gradient=kind)
                e = evaluator.relaxed(gauge.O, options=inner)
                f = relaxed_gauge_gradient(problem, e.inner_result, cholesky_gradient=kind)
                for x, y in ((a, b), (c, d), (e, f)):
                    assert_same_evaluation(y, x)
                    if kind is not None:
                        assert_close(y.cholesky_gradient, x.cholesky_gradient)


class BandTests(unittest.TestCase):
    def test_band_tau2_gives_the_target_kick_at_t0(self):
        """At t=0 no |d| exceeds max_amplitude, with equality on each factor's largest band.

        Equality needs a source that puts that band on a leg at full size:
        every policy under anchored_log, and the diagonal sources of hybrid
        and ab_only under balanced_log. aa_only has no diagonal sources, so
        under balanced_log its largest kick is below max_amplitude.
        """
        for nelec, partition, kind in itertools.product(SECTORS, MAPS, (None, "tied")):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                tau2 = band_tau2(problem, .6, gauge.O, mu)
                bands = factor_bands(problem, gauge.O, mu)
                two = build(problem, gauge, tau2, mu, partition, t=0.).two_body
                largest = np.zeros(2)
                np.maximum.at(largest, two.table.bix, np.abs(two.table.d).max(axis=1))
                if problem.policy == "aa_only" and partition == "balanced_log":
                    self.assertTrue(np.all(largest < .6))
                else:
                    assert_close(largest, np.full(2, .6), label="largest kick")
                assert_close(tau2*bands**2, np.full(2, .36), label="tau2 B^2")

    def test_bands(self):
        problem, gauge = fixture((2, 1))
        ell = np.asarray(gauge.eigenvalues)
        np.testing.assert_array_equal(factor_bands(problem, gauge.O), np.abs(ell).max(axis=1))
        mu = shift_of("split", problem)
        expected = np.abs(np.stack([ell - mu[:, :1], ell - mu[:, 1:]])).max(axis=(0, 2))
        assert_close(factor_bands(problem, gauge.O, mu), expected)
        median = resolve_cholesky_shift(problem, "median", gauge.O)
        assert_close(factor_bands(problem, gauge.O, "median"), np.abs(ell - median[:, :1]).max(axis=1))
        aa_problem, _ = fixture((2, 0))
        aa_mu = shift_of("split", aa_problem)
        assert_close(factor_bands(aa_problem, gauge.O, aa_mu), np.abs(ell - aa_mu[:, :1]).max(axis=1))

    def test_zero_band_and_invalid_amplitude(self):
        h, eri, chol = example_tensors(n=3, r=2)
        chol = np.stack([chol[0], 0.*chol[1]])
        problem = prepare_problem(h, np.einsum("gpr,gqs->prqs", chol, chol), chol, nelec=(2, 1))
        tau2 = band_tau2(problem, .5)
        self.assertEqual(tau2[1], tau2[0])
        for value in (0., 1., 1.5, -.2):
            with self.subTest(max_amplitude=value), self.assertRaises(ValueError):
                band_tau2(problem, value)


@unittest.skipUnless(HAVE_H5PY and HAVE_SOR, "h5py and sor_base are required")
class FileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def save(self, decomposition, name="d.h5"):
        return save_decomposition(os.path.join(self.tmp.name, name), decomposition, overwrite=True)

    def test_per_factor_files(self):
        for nelec, kind in itertools.product(SECTORS, KINDS):
            with self.subTest(nelec=nelec, shift=kind):
                problem, gauge = fixture(nelec)
                decomposition = build(problem, gauge, TAU2, cholesky_shift(kind, problem))
                path = self.save(decomposition)
                with h5py.File(path, "r") as f:
                    self.assertEqual(int(f.attrs["format_version"]), FORMAT_VERSION)
                    self.assertEqual(FORMAT_VERSION, 4)
                    np.testing.assert_array_equal(f["tau2"][()], TAU2)
                    self.assertFalse(bool(f.attrs["uniform_tau2"]))
                    self.assertNotIn("tau2", f.attrs)
                    self.assertEqual(str(f.attrs["amplitude_scale"]), "physical")
                ham = QCSOR.from_file(path, thresh=None)
                basis, basis_map = sector(problem)
                H = physical2MB(problem.data.h1, problem.data.eri, basis, basis_map)
                G = sor_green_function(ham, basis, basis_map, problem.data.nbasis)
                check_norm(sector_lambda(ham, ham.mu, nelec)*np.eye(len(basis)) - G, H)
                assert_close(float(ham.denom), decomposition.denom)

    def test_uniform_files_keep_the_attribute(self):
        problem, gauge = fixture((2, 1))
        path = self.save(build(problem, gauge, np.full(2, .04)))
        with h5py.File(path, "r") as f:
            self.assertTrue(bool(f.attrs["uniform_tau2"]))
            self.assertEqual(float(f.attrs["tau2"]), .04)
            np.testing.assert_array_equal(f["tau2"][()], [.04, .04])

    def test_version_3_files_load(self):
        """A uniform file rewritten in the version 3 layout (no tau2 dataset) loads the same."""
        for kind in KINDS:
            with self.subTest(shift=kind):
                problem, gauge = fixture((2, 1))
                decomposition = build(problem, gauge, .04, cholesky_shift(kind, problem))
                v4, v3 = self.save(decomposition, "v4.h5"), self.save(decomposition, "v3.h5")
                with h5py.File(v3, "r+") as f:
                    del f["tau2"]
                    del f.attrs["uniform_tau2"]
                    del f.attrs["amplitude_scale"]
                    f.attrs["format_version"] = 3
                assert_same_qcsor(self, QCSOR.from_file(v4, thresh=None), QCSOR.from_file(v3, thresh=None))
                for path in (v3, v4):
                    data = _read_decomposition_file(path)
                    np.testing.assert_array_equal(data["tau2"], [.04, .04])
                    self.assertEqual(data["metadata"]["tau2"], .04)
        data = _read_decomposition_file(self.save(build(problem, gauge, TAU2)))
        np.testing.assert_array_equal(data["tau2"], TAU2)
        self.assertEqual(data["metadata"]["tau2"], TAU2.tolist())

    def test_reader_checks(self):
        problem, gauge = fixture((2, 1))
        path = self.save(build(problem, gauge, TAU2))
        with h5py.File(path, "r+") as f:
            f.attrs["amplitude_scale"] = "half"
        with self.assertRaisesRegex(ValueError, "amplitude_scale"):
            QCSOR.from_file(path)
        with h5py.File(path, "r+") as f:
            f.attrs["amplitude_scale"] = "physical"
            del f["tau2"]
            f.create_dataset("tau2", data=TAU2[:1])
        with self.assertRaisesRegex(ValueError, "tau2"):
            QCSOR.from_file(path)


OPTIMIZE = "ipie.hamiltonians.optimize_cholesky.optimizers.optimize_gauge"
SAVE = "ipie.hamiltonians.optimize_cholesky.io.save_decomposition"
PREPARE = "ipie.hamiltonians.optimize_cholesky.problem.prepare_problem"


@unittest.skipUnless(HAVE_H5PY and HAVE_SOR, "h5py and sor_base are required")
class WrapperTests(unittest.TestCase):
    @staticmethod
    def captured(dt2, nelec=(2, 1), **kwargs):
        """The evaluator QCSOR.optimize_from_cholesky hands to optimize_gauge."""
        h, _, chol = example_tensors(n=3, r=2)
        with ExitStack() as stack:
            optimize = stack.enter_context(patch(OPTIMIZE, return_value="result"))
            stack.enter_context(patch(SAVE))
            QCSOR.optimize_from_cholesky(h, chol, nelec, .03, dt2, "unused.h5", seed=4, **kwargs)
        return optimize.call_args.args[0]

    def test_dt2_reaches_the_evaluator(self):
        self.assertEqual(self.captured(.04).tau2, .04)
        np.testing.assert_array_equal(self.captured(TAU2).tau2, TAU2)
        self.assertEqual(self.captured(np.full(2, .04)).tau2, .04)

    def test_band_uses_the_starting_gauge_and_shift(self):
        h, eri, chol = example_tensors(n=3, r=2)
        problem = prepare_problem(h, eri, chol, nelec=(2, 1))
        O = exponential_gauge(.1*(np.random.RandomState(4).rand(1)*2 - 1), 2)
        mu = np.array([.1, -.2])
        for kwargs, start in ((dict(), "median"),
                              (dict(optimize_cholesky_shift=False), None),
                              (dict(optimize_cholesky_shift=False, cholesky_shift="median"), "median"),
                              (dict(cholesky_shift=mu), mu),
                              (dict(cholesky_shift="zero"), "zero")):
            with self.subTest(kwargs=kwargs):
                evaluator = self.captured("band", max_amplitude=.5, **kwargs)
                np.testing.assert_array_equal(evaluator.tau2, band_tau2(problem, .5, O, start))

    def test_invalid_dt2_fails_before_numerical_work(self):
        for dt2, kwargs, message in (("bands", {}, "'band'"), ("band", {}, "max_amplitude"),
                                     ("band", dict(max_amplitude=1.), r"\(0, 1\)"),
                                     ("band", dict(max_amplitude=0.), "positive"),
                                     (.04, dict(max_amplitude=.5), "only used"),
                                     ([.04, .02, .01], {}, r"shape \(2,\)"), (-.04, {}, "positive")):
            with self.subTest(dt2=dt2, **kwargs), patch(PREPARE, side_effect=AssertionError("prepare_problem ran")), \
                    self.assertRaisesRegex(ValueError, message):
                self.captured(dt2, **kwargs)

    def test_end_to_end(self):
        h, eri, chol = example_tensors(n=3, r=2)
        problem = prepare_problem(h, eri, chol, nelec=(2, 1))
        basis, basis_map = sector(problem)
        H = physical2MB(h, eri, basis, basis_map)
        with tempfile.TemporaryDirectory() as folder:
            for dt2, kwargs in ((TAU2, {}), ("band", dict(max_amplitude=.5))):
                with self.subTest(dt2=dt2):
                    path = os.path.join(folder, "run.h5")
                    result = QCSOR.optimize_from_cholesky(h, chol, (2, 1), .03, dt2, path, seed=4, maxiter=3,
                                                          verbosity=0, overwrite=True, **kwargs)
                    tau2 = result.decomposition.two_body.factor_tau2
                    with h5py.File(path, "r") as f:
                        np.testing.assert_array_equal(f["tau2"][()], tau2)
                    ham = QCSOR.from_file(path, thresh=None)
                    check_norm(sector_lambda(ham, ham.mu, (2, 1))*np.eye(len(basis))
                               - sor_green_function(ham, basis, basis_map, problem.data.nbasis), H)


@unittest.skipUnless(HAVE_SOR, "sor_base is required")
class LegacyRouteTests(unittest.TestCase):
    """fixed_gauge_commutator_loss with a per-vector dt2 against the legacy route: make_shift +
    decompose_h2(dt array), i.e. QCSOR.from_cholesky with the median Cholesky shift, the make_shift
    one-body shift (chosen at a scalar dt2 = .04, as make_shift did) and the per-factor dt2."""

    @staticmethod
    def legacy_losses(h, chol, nelec, dt1, dt2):
        """(L_raw, L_w) of the legacy QCSOR route, from its dense rotation matrices."""
        mu = QCSOR.from_cholesky(h, chol, nelec, dt1, .04, cholesky_shift="median", one_body_shift="optimal").mu
        ham = QCSOR.from_cholesky(h, chol, nelec, dt1, dt2, cholesky_shift="median", one_body_shift=tuple(mu))
        U = [ham.rotation_matrix(i) for i in range(ham.nterms)]
        a = np.asarray(ham.a)*float(ham.denom)
        raw = weighted = 0.
        for i, j in itertools.combinations(range(ham.nterms), 2):
            pair = sum(np.linalg.norm(x @ y - y @ x)**2 for x, y in zip(U[i], U[j]) if x is not None and y is not None)
            raw += pair
            weighted += a[i]*a[j]*pair
        return raw, weighted

    def test_per_vector_dt2_matches_the_legacy_route(self):
        h, chol = tensors()
        dt2 = np.array([.05, .02, .01])
        for nelec in ((2, 1), (1, 1), (2, 2)):
            with self.subTest(nelec=nelec):
                raw, weighted = self.legacy_losses(h, chol, nelec, .03, dt2)
                loss = QCSOR.fixed_gauge_commutator_loss(h, chol, nelec, .03, dt2, thresh=1e-6)
                assert_close(loss.comm2, raw, rtol=1e-10, label="raw")
                assert_close(loss.weighted_comm2_unnormalized, weighted, rtol=1e-10, label="weighted")
                uniform = QCSOR.fixed_gauge_commutator_loss(h, chol, nelec, .03, .04, thresh=1e-6)
                assert_close(uniform.weighted_comm2_unnormalized, weighted, rtol=1e-10, label="tau2-free")


if __name__ == "__main__":
    unittest.main()
