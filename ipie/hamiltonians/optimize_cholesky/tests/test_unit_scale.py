"""Step 16 (tau2 roadmap step B): the weighted objective at unit scale (tau2=None).

The weighted loss does not depend on tau2, so tau2=None builds and optimizes
at unit scale: tau2 = 1 internally, no amplitude box, and t capped at
|t| <= max_abs_t (default 1). A physical tau2 is applied when the file is
loaded (QCSOR.from_file(tau2=)). Checked here:
  * unit decompositions: tau2 = 1, weights = branch factors, d_L d_R = -lambda lambda,
    amplitudes = physical amplitudes / sqrt(tau2[g]) at the same t, exact in
    Fock space, |d| > 1 allowed; the raw loss and amplitude settings are refused;
  * intervals are [-cap, cap]; the relaxed unit solution equals the physical one
    whenever no amplitude bound is active; recorded limits; gradients against
    central differences (default cap and a binding cap); public functions;
  * the evaluator's default and with_tau2 round trips; optimize_gauge runs;
  * unit files (amplitude_scale="unit") load only with a tau2, and then equal a
    file saved at that tau2; physical files rescale at load; |d| >= 1 is refused
    with the largest allowed tau2;
  * QCSOR.optimize_from_cholesky defaults to dt2=None, takes max_abs_t, keeps the
    positional (dt1, dt2, source) call, and validates before numerical work.
"""

from contextlib import ExitStack
from dataclasses import replace
import itertools
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

from ipie.hamiltonians.optimize_cholesky.channels import build_fixed_decomposition
from ipie.hamiltonians.optimize_cholesky.gradients import (
    GaugeEvaluator,
    fixed_partition_gradient,
    normalized_partition_gradient,
    relaxed_gauge_gradient,
)
from ipie.hamiltonians.optimize_cholesky.loss import commutator_loss, loss_pullback, objective_loss, raw_loss
from ipie.hamiltonians.optimize_cholesky.models import InnerOptions, LBFGSOptions
from ipie.hamiltonians.optimize_cholesky.optimizers import optimize_gauge
from ipie.hamiltonians.optimize_cholesky.partitions import optimize_partitions, partition_bounds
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
    fixture,
    green_function,
    one_body_shift,
    sector,
    shift_of,
)
from ipie.hamiltonians.optimize_cholesky.tests.test_factor_tau2 import KINDS, MODES, TAU2, active_bounds, build
from ipie.hamiltonians.optimize_cholesky.tests.test_io_sor import (
    assert_same_qcsor,
    sector_basis,
    sector_lambda,
    sor_green_function,
)
from ipie.hamiltonians.optimize_cholesky.tests.tolerance import assert_close, assert_same_evaluation

try:
    import h5py
    from ipie.hamiltonians.optimize_cholesky.io import save_decomposition
    HAVE_H5PY = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_H5PY = False

try:
    from ipie.hamiltonians.sor_base import QCSOR
    HAVE_SOR = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_SOR = False


def cholesky_shift(kind, problem):
    return None if kind is None else shift_of(kind, problem)


def evaluator(problem, tau2=None, partition="balanced_log", kind=None, **kwargs):
    return GaugeEvaluator(problem, tau1=TAU1, tau2=tau2, partition=partition, shift=one_body_shift(problem),
                          cholesky_shift=cholesky_shift(kind, problem), cholesky_gradient=kind, **kwargs)


def large_fixture(nelec=(2, 1), scale=4.):
    """The 3-orbital fixture with its factors scaled so unit-scale kicks exceed 1."""
    h, _, chol = example_tensors(n=3, r=2)
    chol = scale*chol
    problem = prepare_problem(h, np.einsum("gpr,gqs->prqs", chol, chol), chol, nelec=nelec)
    return problem, build_gauge_state(problem.data)


class UnitDecompositionTests(unittest.TestCase):
    def test_unit_tables(self):
        """tau2 = 1, branch-factor weights, d_L d_R = -lambda lambda, and d = d(tau2)/sqrt(tau2[g])."""
        for nelec, partition, kind in itertools.product(SECTORS, MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                unit = build(problem, gauge, None, mu, partition).two_body
                self.assertTrue(unit.unit_scale)
                self.assertEqual((unit.tau2, unit.amplitude_bound), (1.0, None))
                np.testing.assert_array_equal(unit.table.a, unit.sources.channel_weight)
                lam, table = unit.spin_eigenvalues, unit.table
                W = lam[table.spins[:, 0], table.bix, table.modes[:, 0]]*lam[table.spins[:, 1], table.bix,
                                                                             table.modes[:, 1]]
                assert_close(table.d[:, 0]*table.d[:, 1], -W, label="d_L d_R")
                physical = build(problem, gauge, TAU2, mu, partition).two_body
                scale = np.sqrt(TAU2)[physical.sources.bix].reshape((-1,) + (1,)*(physical.amplitudes.ndim - 1))
                assert_close(physical.amplitudes/scale, unit.amplitudes, label="amplitudes")
                np.testing.assert_array_equal(physical.t, unit.t)

    def test_exact_and_weighted_loss_and_shift(self):
        for nelec, partition, kind in itertools.product(SECTORS, MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                unit, physical = build(problem, gauge, None, mu, partition), build(problem, gauge, TAU2, mu, partition)
                basis, basis_map = sector(problem)
                H = physical2MB(problem.data.h1, problem.data.eri, basis, basis_map)
                G = green_function(unit, basis, basis_map, problem.data.nbasis)
                check_norm(G, unit.lambda_electronic*np.eye(len(basis)) - H)
                assert_close(objective_loss(unit), objective_loss(physical), label="L_w")
                assert_close(optimal_shift(unit), optimal_shift(physical), label="mu_1")

    def test_kicks_above_one_are_allowed(self):
        problem, gauge = large_fixture()
        unit = build(problem, gauge, None, t=0.)
        self.assertGreater(np.max(np.abs(unit.two_body.table.d)), 1.)
        with self.assertRaisesRegex(ValueError, "abs\\(d\\)"):
            build(problem, gauge, 1., t=0.)

    def test_raw_loss_and_amplitude_settings_are_refused(self):
        problem, gauge = fixture((2, 1))
        unit = build(problem, gauge, None)
        for call in (lambda: raw_loss(unit), lambda: objective_loss(unit, loss_kind="raw"),
                     lambda: commutator_loss(unit), lambda: loss_pullback(unit, "raw"),
                     lambda: optimize_partitions(unit, InnerOptions(), loss_kind="raw")):
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, "raw loss depends on tau2"):
                call()
        with self.assertRaisesRegex(ValueError, "amplitude_bound needs a physical tau2"):
            build(problem, gauge, None, amplitude_bound=.9)
        for call in (lambda: partition_bounds(unit, amplitude_limit=.5),
                     lambda: optimize_partitions(unit, InnerOptions(amplitude_limit=.5))):
            with self.subTest(call=call), self.assertRaisesRegex(ValueError, "amplitude_limit needs a physical tau2"):
                call()


class UnitInnerTests(unittest.TestCase):
    def test_intervals_are_the_cap(self):
        problem, gauge = fixture((2, 1))
        unit = build(problem, gauge, None)
        count = len(unit.two_body.sources)
        np.testing.assert_array_equal(partition_bounds(unit), np.tile([-1., 1.], (count, 1)))
        np.testing.assert_array_equal(partition_bounds(unit, max_abs_t=.3), np.tile([-.3, .3], (count, 1)))
        physical = build(problem, gauge, TAU2)
        np.testing.assert_array_equal(partition_bounds(physical), partition_bounds(physical, max_abs_t=30.))

    def test_recorded_limits(self):
        problem, gauge = fixture((2, 1))
        unit = optimize_partitions(build(problem, gauge, None, t=0.), InnerOptions(max_sweeps=50))
        physical = optimize_partitions(build(problem, gauge, TAU2, t=0.), InnerOptions(max_sweeps=50))
        self.assertEqual((unit.max_abs_t, unit.amplitude_limit), (1.0, np.inf))
        self.assertEqual(physical.max_abs_t, 30.0)
        self.assertEqual(physical.amplitude_limit, (1 - 1e-8)*1.0)

    def test_relaxed_solution_equals_the_physical_one(self):
        """With no amplitude bound active, a physical tau2 and the cap 1 give the unit solution."""
        for nelec, partition, kind in itertools.product(((2, 1), (2, 0), (2, 2)), MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                a = evaluator(problem, None, partition, kind).relaxed(gauge.O, t0=0., options=TIGHT)
                b = evaluator(problem, TAU2, partition, kind).relaxed(gauge.O, t0=0.,
                                                                      options=replace(TIGHT, max_abs_t=1.))
                self.assertFalse(np.any((b.inner_result.bounds[:, 0] > -1) | (b.inner_result.bounds[:, 1] < 1)))
                assert_close(a.decomposition.two_body.t, b.decomposition.two_body.t, rtol=1e-9, scale=1., label="t")
                assert_same_evaluation(a, b, rtol=1e-9)
                if kind is not None:
                    assert_close(a.cholesky_gradient, b.cholesky_gradient, rtol=1e-9, label="mu gradient")


class UnitGradientTests(unittest.TestCase):
    def check_gauge_direction(self, engine, mode, O, inner, rng):
        center = evaluate(engine, mode, O, inner=inner)
        t0 = center.decomposition.two_body.t if mode == "relaxed" else None
        K = skew(rng, engine.problem.data.nchol)
        error = central_error(lambda s: evaluate(engine, mode, expm(s*K) @ O, t0=t0, inner=inner).loss,
                              float(np.sum(center.gradient_O*(K @ O))),
                              np.linalg.norm(center.gradient_O)*np.linalg.norm(K @ O))
        self.assertLess(error, 1e-6)
        return center

    def test_gradients_match_central_differences(self):
        """Every mode, both maps and shift forms, with the default cap and with a binding cap.

        The binding cap is half the largest |t| of the default-cap relaxed solution.
        """
        rng = np.random.default_rng(31)
        for nelec, partition, kind, binding in itertools.product(((2, 1), (2, 0), (2, 2)), MAPS, KINDS,
                                                                 (False, True)):
            problem, gauge = fixture(nelec)
            engine = evaluator(problem, None, partition, kind)
            cap = None
            if binding:
                free = engine.relaxed(gauge.O, options=TIGHT).decomposition.two_body.t
                cap = .5*float(np.max(np.abs(free)))
            inner = replace(TIGHT, max_abs_t=cap)
            for mode in MODES:
                with self.subTest(nelec=nelec, partition=partition, shift=kind, cap=cap, mode=mode):
                    if kind is None:
                        center = self.check_gauge_direction(engine, mode, gauge.O, inner, rng)
                    else:
                        center = check_gradients(self, engine, mode, gauge.O, kind, rng, inner=inner)
                    if mode == "relaxed" and binding:
                        self.assertGreater(active_bounds(center.inner_result), 0)

    def test_public_functions_match_the_evaluator(self):
        for nelec, partition, kind in itertools.product(((2, 1), (2, 0), (2, 2)), MAPS, KINDS):
            with self.subTest(nelec=nelec, partition=partition, shift=kind):
                problem, gauge = fixture(nelec)
                engine = evaluator(problem, None, partition, kind)
                a = engine.fixed(gauge.O, t=.1)
                b = fixed_partition_gradient(problem, a.decomposition, cholesky_gradient=kind)
                c = engine.fixed_z(gauge.O, z=.3)
                d = normalized_partition_gradient(problem, c.decomposition, cholesky_gradient=kind)
                e = engine.relaxed(gauge.O, options=InnerOptions(optimize_shift=True, max_sweeps=20000))
                f = relaxed_gauge_gradient(problem, e.inner_result, cholesky_gradient=kind)
                for x, y in ((a, b), (c, d), (e, f)):
                    assert_same_evaluation(y, x)


class UnitEvaluatorTests(unittest.TestCase):
    def test_default_and_round_trips(self):
        problem, gauge = fixture((2, 1))
        unit = GaugeEvaluator(problem, tau1=TAU1)
        self.assertTrue(unit.unit_scale)
        self.assertEqual((unit.tau2, unit.amplitude_bound), (1.0, None))
        physical = unit.with_tau2(TAU2)
        fresh = GaugeEvaluator(problem, tau1=TAU1, tau2=TAU2)
        self.assertEqual(physical.amplitude_bound, 1.0)
        for mode in MODES:
            with self.subTest(mode=mode):
                x, y = evaluate(physical, mode, gauge.O), evaluate(fresh, mode, gauge.O)
                self.assertEqual(x.loss, y.loss)
                np.testing.assert_array_equal(x.gradient_O, y.gradient_O)
        again = physical.with_tau2(None)
        self.assertTrue(again.unit_scale)
        self.assertEqual(evaluate(again, "fixed", gauge.O).loss, evaluate(unit, "fixed", gauge.O).loss)
        bounded = GaugeEvaluator(problem, tau1=TAU1, tau2=.04, amplitude_bound=.8)
        self.assertEqual(bounded.with_tau2(None).with_tau2(.02).amplitude_bound, .8)

    def test_refusals(self):
        problem, _ = fixture((2, 1))
        with self.assertRaisesRegex(ValueError, "raw"):
            GaugeEvaluator(problem, tau1=TAU1, loss_kind="raw")
        with self.assertRaisesRegex(ValueError, "raw"):
            GaugeEvaluator(problem, tau1=TAU1, tau2=.04, loss_kind="raw").with_tau2(None)
        with self.assertRaisesRegex(ValueError, "amplitude_bound needs a physical tau2"):
            GaugeEvaluator(problem, tau1=TAU1, amplitude_bound=.9)

    def test_optimize_gauge(self):
        for nelec, mode in itertools.product(((2, 1), (2, 2)), (False, "tied")):
            with self.subTest(nelec=nelec, mode=mode):
                problem, _ = fixture(nelec)
                r = problem.data.nchol
                theta0 = .1*np.ones(r*(r - 1)//2)
                options = LBFGSOptions(max_iterations=4, line_search="weak_wolfe")
                inner = InnerOptions(optimize_shift=True, max_sweeps=5000)
                unit = optimize_gauge(GaugeEvaluator(problem, tau1=TAU1), theta0=theta0, options=options,
                                      inner_options=inner, optimize_cholesky_shift=mode)
                physical = optimize_gauge(GaugeEvaluator(problem, tau1=TAU1, tau2=TAU2), theta0=theta0,
                                          options=options, inner_options=replace(inner, max_abs_t=1.),
                                          optimize_cholesky_shift=mode)
                assert_close(unit.initial_loss, physical.initial_loss, rtol=1e-10, label="initial loss")
                self.assertLess(unit.loss, unit.initial_loss)
                self.assertTrue(unit.decomposition.two_body.unit_scale)
                self.assertLessEqual(np.max(np.abs(unit.decomposition.two_body.t)), 1.)


@unittest.skipUnless(HAVE_H5PY and HAVE_SOR, "h5py and sor_base are required")
class UnitFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def save(self, decomposition, name="d.h5"):
        return save_decomposition(os.path.join(self.tmp.name, name), decomposition, overwrite=True)

    def test_unit_files(self):
        for nelec, kind in itertools.product(SECTORS, KINDS):
            with self.subTest(nelec=nelec, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                path = self.save(build(problem, gauge, None, mu))
                with h5py.File(path, "r") as f:
                    self.assertEqual(str(f.attrs["amplitude_scale"]), "unit")
                    np.testing.assert_array_equal(f["tau2"][()], [1., 1.])
                    self.assertEqual(float(f.attrs["amplitude_bound"]), 1.)
                with self.assertRaisesRegex(ValueError, "unit scale"):
                    QCSOR.from_file(path)
                for tau2 in (.04, TAU2):
                    loaded = QCSOR.from_file(path, tau2=tau2, thresh=None)
                    reference = QCSOR.from_file(self.save(build(problem, gauge, tau2, mu), "p.h5"), thresh=None)
                    assert_same_qcsor(self, reference, loaded)
                    np.testing.assert_array_equal(loaded.tau2, np.broadcast_to(tau2, (2,)))
                basis, basis_map = sector_basis(problem.data.nbasis, nelec)
                H = physical2MB(problem.data.h1, problem.data.eri, basis, basis_map)
                G = sor_green_function(loaded, basis, basis_map, problem.data.nbasis)
                check_norm(sector_lambda(loaded, loaded.mu, nelec)*np.eye(len(basis)) - G, H)

    def test_kicks_above_one_need_a_small_enough_tau2(self):
        problem, gauge = large_fixture()
        decomposition = build(problem, gauge, None, t=0.)
        path = self.save(decomposition)
        table = decomposition.two_body.table
        largest = np.zeros(2)
        np.maximum.at(largest, table.bix, np.abs(table.d).max(axis=1))
        self.assertGreater(largest.max(), 1.)
        limit = 1./largest**2                       # the largest tau2 each factor allows
        QCSOR.from_file(path, tau2=.999*limit, thresh=None)
        g = int(np.argmax(largest))
        tau2 = .5*limit
        tau2[g] = 1.001*limit[g]
        with self.assertRaisesRegex(ValueError, f"tau2\\[{g}\\].*factor {g}; this factor needs tau2 < "):
            QCSOR.from_file(path, tau2=tau2)

    def test_physical_files_rescale_at_load(self):
        for nelec, kind in itertools.product(((2, 1), (1, 1), (2, 0)), KINDS):
            with self.subTest(nelec=nelec, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                path = self.save(build(problem, gauge, TAU2, mu))
                np.testing.assert_array_equal(QCSOR.from_file(path, thresh=None).tau2, TAU2)
                other = np.array([.02, .05])
                for thresh in (None, 1e-2):
                    reference = QCSOR.from_file(self.save(build(problem, gauge, other, mu), "o.h5"), thresh=thresh)
                    assert_same_qcsor(self, reference, QCSOR.from_file(path, tau2=other, thresh=thresh))

    def test_version_3_files_rescale(self):
        problem, gauge = fixture((2, 1))
        path = self.save(build(problem, gauge, .04))
        with h5py.File(path, "r+") as f:
            del f["tau2"]
            for name in ("uniform_tau2", "amplitude_scale"):
                del f.attrs[name]
            f.attrs["format_version"] = 3
        reference = QCSOR.from_file(self.save(build(problem, gauge, TAU2), "p.h5"), thresh=None)
        assert_same_qcsor(self, reference, QCSOR.from_file(path, tau2=TAU2, thresh=None))


OPTIMIZE = "ipie.hamiltonians.optimize_cholesky.optimizers.optimize_gauge"
SAVE = "ipie.hamiltonians.optimize_cholesky.io.save_decomposition"
PREPARE = "ipie.hamiltonians.optimize_cholesky.problem.prepare_problem"


@unittest.skipUnless(HAVE_H5PY and HAVE_SOR, "h5py and sor_base are required")
class UnitWrapperTests(unittest.TestCase):
    @staticmethod
    def captured(*args, **kwargs):
        """(evaluator, optimize_gauge kwargs) of a wrapper call with dt1 = .03 and the given rest."""
        h, _, chol = example_tensors(n=3, r=2)
        with ExitStack() as stack:
            optimize = stack.enter_context(patch(OPTIMIZE, return_value="result"))
            stack.enter_context(patch(SAVE))
            QCSOR.optimize_from_cholesky(h, chol, (2, 1), .03, *args, seed=4, **kwargs)
        return optimize.call_args.args[0], optimize.call_args.kwargs

    def test_default_is_unit_scale(self):
        engine, call = self.captured(source="unused.h5")
        self.assertTrue(engine.unit_scale)
        self.assertEqual(engine.loss_kind, "weighted")
        self.assertIsNone(call["inner_options"].max_abs_t)
        engine, call = self.captured(None, "unused.h5", max_abs_t=.5)
        self.assertTrue(engine.unit_scale)
        self.assertEqual(call["inner_options"].max_abs_t, .5)
        engine, _ = self.captured(.04, "unused.h5")                    # the positional call is unchanged
        self.assertEqual((engine.tau2, engine.amplitude_bound), (.04, 1.0))

    def test_invalid_calls_fail_before_numerical_work(self):
        for args, kwargs, error, message in (
                ((), dict(source="u.h5", loss_kind="raw"), ValueError, "only loss_kind='weighted'"),
                ((), dict(source="u.h5", amplitude_limit=.5), ValueError, "amplitude_limit needs a physical dt2"),
                ((), dict(source="u.h5", inner_options=InnerOptions(amplitude_limit=.5)), ValueError,
                 "amplitude_limit needs a physical dt2"),
                ((), dict(source="u.h5", max_amplitude=.5), ValueError, "only used with dt2='band'"),
                ((), {}, TypeError, "missing required argument: source"),
                (("run.h5",), {}, TypeError, "looks like a path")):
            with self.subTest(args=args, kwargs=kwargs), \
                    patch(PREPARE, side_effect=AssertionError("prepare_problem ran")), \
                    self.assertRaisesRegex(error, message):
                self.captured(*args, **kwargs)

    def test_end_to_end(self):
        h, eri, chol = example_tensors(n=3, r=2)
        basis, basis_map = sector_basis(3, (2, 1))
        H = physical2MB(h, eri, basis, basis_map)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "run.h5")
            result = QCSOR.optimize_from_cholesky(h, chol, (2, 1), .03, source=path, seed=4, maxiter=3, verbosity=0)
            two = result.decomposition.two_body
            self.assertTrue(two.unit_scale)
            self.assertLessEqual(np.max(np.abs(two.t)), 1.)
            with h5py.File(path, "r") as f:
                self.assertEqual(str(f.attrs["amplitude_scale"]), "unit")
                lam = f["chol_lam"][()]
            tau2 = .25/np.max(np.abs(lam), axis=(0, 2))**2/np.e**2      # kick <= .5 within the cap
            ham = QCSOR.from_file(path, tau2=tau2, thresh=None)
            pairs = ham.spin[:, 1] >= 0                              # the two-body (pair) channels
            self.assertLess(float(np.max(np.abs(ham.d[pairs]))), .5)
            check_norm(sector_lambda(ham, ham.mu, (2, 1))*np.eye(len(basis))
                       - sor_green_function(ham, basis, basis_map, 3), H)


if __name__ == "__main__":
    unittest.main()
