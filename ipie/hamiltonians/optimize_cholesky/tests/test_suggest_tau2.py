"""Step 17 (tau2 roadmap step C): suggesting tau2 when a decomposition file is loaded.

tau2_g = c^2/M_g^2, with M_g the largest unit-scale kick |d|/sqrt(stored tau2_g)
among factor g's two-body terms that survive the truncation, so every
factor's largest |d| is exactly c = max_amplitude after loading.
per_factor=False uses one tau2 = c^2/max(M)^2. Checked here:
  * suggest_tau2 reports tau2, M (against the decomposition's own table), the
    band B, and the two- and one-body weights, for unit and physical files;
  * from_file(max_amplitude=c) gives largest |d| = c per factor (or overall),
    equals from_file(tau2=suggested), is exact in Fock space, and gives the same
    terms for a unit file and a physical file of the same decomposition;
  * M uses only the kept terms: a factor whose terms are all truncated gets the
    largest tau2 of the others, and its dropped terms are not checked against |d| < 1;
  * validation: no default c, tau2 and max_amplitude exclusive, per_factor only
    with max_amplitude; the unit-file error names max_amplitude; iprint table;
  * end to end from the wrapper's unit-scale file.
"""

import contextlib
import io
import itertools
import os
import tempfile
import unittest

import numpy as np

from ipie.hamiltonians.optimize_cholesky.problem import build_gauge_state, prepare_problem
from ipie.hamiltonians.optimize_cholesky.tests.test_channels import check_norm, example_tensors, physical2MB
from ipie.hamiltonians.optimize_cholesky.tests.test_cholesky_shift import SECTORS, fixture, sector
from ipie.hamiltonians.optimize_cholesky.tests.test_factor_tau2 import KINDS, TAU2, build
from ipie.hamiltonians.optimize_cholesky.tests.test_io_sor import (
    assert_same_qcsor,
    sector_basis,
    sector_lambda,
    sor_green_function,
)
from ipie.hamiltonians.optimize_cholesky.tests.test_unit_scale import cholesky_shift
from ipie.hamiltonians.optimize_cholesky.tests.tolerance import assert_close

try:
    import h5py  # noqa: F401
    from ipie.hamiltonians.optimize_cholesky.io import save_decomposition
    from ipie.hamiltonians.sor_base import QCSOR, Tau2Suggestion, suggest_tau2, SAME_SPIN, OPPOSITE_SPIN
    HAVE_FILES = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_FILES = False


def largest_kicks(ham, r):
    """Largest two-body |d| of each factor in a loaded QCSOR (0 for a factor without terms): the pair
    channels of the flat table (both legs)."""
    kicks = np.zeros(r)
    pairs = (ham.kind == SAME_SPIN) | (ham.kind == OPPOSITE_SPIN)
    if np.any(pairs):
        np.maximum.at(kicks, ham.bix[pairs], np.abs(ham.d[pairs]).max(axis=1))
    return kicks


def table_kicks(decomposition):
    """Largest unit-scale |d| of each factor, from the decomposition's own channel table."""
    two = decomposition.two_body
    kicks = np.zeros(two.gauge.X.shape[0])
    np.maximum.at(kicks, two.table.bix, np.abs(two.table.d).max(axis=1)/np.sqrt(two.factor_tau2[two.table.bix]))
    return kicks


@unittest.skipUnless(HAVE_FILES, "h5py and sor_base are required")
class SuggestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def save(self, decomposition, name="d.h5"):
        return save_decomposition(os.path.join(self.tmp.name, name), decomposition, overwrite=True)

    def test_report(self):
        for nelec, kind, tau2 in itertools.product(SECTORS, KINDS, (None, TAU2)):
            with self.subTest(nelec=nelec, shift=kind, tau2=tau2):
                problem, gauge = fixture(nelec)
                decomposition = build(problem, gauge, tau2, cholesky_shift(kind, problem))
                path = self.save(decomposition)
                report = suggest_tau2(path, .5, thresh=None)
                self.assertIsInstance(report, Tau2Suggestion)
                M = table_kicks(decomposition)
                assert_close(report.max_kick, M, label="M")
                assert_close(report.tau2, .25/M**2, label="tau2")
                two = decomposition.two_body
                lam = two.spin_eigenvalues[[0] if problem.policy == "aa_only" else [0, 1]]
                assert_close(report.band, np.abs(lam).max(axis=(0, 2)), label="B")
                assert_close(report.two_body_weight, np.sum(two.sources.channel_weight/report.tau2[two.sources.bix[
                    two.sources.channel_source]]), label="two-body weight")
                assert_close(report.one_body_weight, np.sum(decomposition.one_body.table.a), label="one-body weight")
                np.testing.assert_array_equal(report.stored_tau2, two.factor_tau2)
                self.assertEqual(report.amplitude_scale, "unit" if tau2 is None else "physical")
                self.assertIs(QCSOR.suggest_tau2, suggest_tau2)

    def test_loading_with_max_amplitude(self):
        for nelec, kind in itertools.product(SECTORS, KINDS):
            with self.subTest(nelec=nelec, shift=kind):
                problem, gauge = fixture(nelec)
                mu = cholesky_shift(kind, problem)
                unit_path = self.save(build(problem, gauge, None, mu), "u.h5")
                physical_path = self.save(build(problem, gauge, TAU2, mu), "p.h5")
                ham = QCSOR.from_file(unit_path, max_amplitude=.4, thresh=None)
                assert_close(largest_kicks(ham, 2), np.full(2, .4), label="largest |d| per factor")
                reference = QCSOR.from_file(unit_path, tau2=suggest_tau2(unit_path, .4, thresh=None).tau2,
                                            thresh=None)
                assert_same_qcsor(self, reference, ham)
                assert_same_qcsor(self, ham, QCSOR.from_file(physical_path, max_amplitude=.4, thresh=None))
                one = QCSOR.from_file(unit_path, max_amplitude=.4, per_factor=False, thresh=None)
                self.assertEqual(one.tau2[0], one.tau2[1])
                kicks = largest_kicks(one, 2)
                assert_close(kicks.max(), .4, label="largest |d| overall")
                self.assertTrue(np.all(kicks <= .4*(1 + 1e-12)))
                self.assertGreaterEqual(float(one.denom), float(ham.denom)*(1 - 1e-12))
                basis, basis_map = sector_basis(problem.data.nbasis, nelec)
                H = physical2MB(problem.data.h1, problem.data.eri, basis, basis_map)
                for loaded in (ham, one):
                    G = sor_green_function(loaded, basis, basis_map, problem.data.nbasis)
                    check_norm(sector_lambda(loaded, loaded.mu, nelec)*np.eye(len(basis)) - G, H)

    def test_kicks_use_the_kept_terms(self):
        """With every term of one factor truncated, that factor takes the largest tau2 of the others."""
        problem, gauge = fixture((2, 1))
        decomposition = build(problem, gauge, None)
        two = decomposition.two_body
        ell, table = two.spin_eigenvalues, two.table
        W = np.abs(ell[table.spins[:, 0], table.bix, table.modes[:, 0]]*ell[table.spins[:, 1], table.bix,
                                                                           table.modes[:, 1]])
        largest_W = np.array([W[table.bix == g].max() for g in range(2)])
        small = int(np.argmin(largest_W))
        thresh = .5*(largest_W[small] + largest_W[1 - small])      # drops all of factor `small`
        path = self.save(decomposition)
        full, cut = suggest_tau2(path, .5, thresh=None), suggest_tau2(path, .5, thresh=thresh)
        self.assertEqual(cut.max_kick[small], 0.)
        self.assertEqual(cut.tau2[small], cut.tau2[1 - small])
        kept = (table.bix == 1 - small) & (W >= thresh)
        assert_close(cut.max_kick[1 - small], np.abs(table.d[kept]).max(), label="M over kept terms")
        self.assertGreater(full.max_kick[small], 0.)
        ham = QCSOR.from_file(path, max_amplitude=.5, thresh=thresh)
        assert_close(largest_kicks(ham, 2)[1 - small], .5, label="kept factor")
        np.testing.assert_array_equal(ham.tau2, cut.tau2)

    def test_truncated_factor_takes_the_largest_tau2(self):
        """Three factors, the third small enough to truncate: it gets the larger of the other two tau2.

        Its terms are dropped, so they are not checked against |d| < 1 either.
        """
        h, _, chol = example_tensors(n=3, r=3)
        chol[2] *= .1
        problem = prepare_problem(h, np.einsum("gpr,gqs->prqs", chol, chol), chol, nelec=(2, 1))
        decomposition = build(problem, build_gauge_state(problem.data), None)
        table, ell = decomposition.two_body.table, decomposition.two_body.spin_eigenvalues
        W = np.abs(ell[table.spins[:, 0], table.bix, table.modes[:, 0]]*ell[table.spins[:, 1], table.bix,
                                                                           table.modes[:, 1]])
        largest_W = np.array([W[table.bix == g].max() for g in range(3)])
        self.assertLess(largest_W[2], largest_W[:2].min())
        thresh = 2*largest_W[2]
        self.assertLess(thresh, (W[table.bix < 2]).max())
        path = self.save(decomposition)
        report = suggest_tau2(path, .5, thresh=thresh)
        self.assertEqual(report.max_kick[2], 0.)
        self.assertNotEqual(report.tau2[0], report.tau2[1])
        self.assertEqual(report.tau2[2], max(report.tau2[0], report.tau2[1]))
        tau2 = np.array([report.tau2[0], report.tau2[1], 1e6])        # factor 2's terms would exceed |d| = 1
        QCSOR.from_file(path, tau2=tau2, thresh=thresh)
        with self.assertRaisesRegex(ValueError, "factor 2"):
            QCSOR.from_file(path, tau2=tau2, thresh=None)

    def test_validation(self):
        problem, gauge = fixture((2, 1))
        path = self.save(build(problem, gauge, None))
        for kwargs, error, message in ((dict(tau2=.04, max_amplitude=.5), ValueError, "not both"),
                                       (dict(max_amplitude=1.), ValueError, "max_amplitude must lie in"),
                                       (dict(max_amplitude=0.), ValueError, "positive"),
                                       (dict(max_amplitude=-.3), ValueError, "positive"),
                                       (dict(per_factor=False), ValueError, "only used with max_amplitude"),
                                       (dict(max_amplitude=.5, per_factor=1), TypeError, "per_factor"),
                                       ({}, ValueError, "max_amplitude=c")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(error, message):
                QCSOR.from_file(path, **kwargs)
        for value in (0., 1., 2.):
            with self.subTest(suggest=value), self.assertRaises(ValueError):
                suggest_tau2(path, value)
        with self.assertRaises(TypeError):
            suggest_tau2(path)                                     # no default max_amplitude

    def test_iprint_table(self):
        problem, gauge = fixture((2, 1))
        path = self.save(build(problem, gauge, None))
        report = suggest_tau2(path, .5)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            QCSOR.from_file(path, max_amplitude=.5, iprint=1)
        printed = text.getvalue()
        self.assertIn("tau2 from max_amplitude=0.5 (per factor)", printed)
        self.assertIn("M (largest unit kick)", printed)
        self.assertIn(f"{report.tau2[1]:.6g}", printed)

    def test_end_to_end(self):
        h, eri, chol = example_tensors(n=3, r=2)
        basis, basis_map = sector_basis(3, (2, 1))
        H = physical2MB(h, eri, basis, basis_map)
        path = os.path.join(self.tmp.name, "run.h5")
        QCSOR.optimize_from_cholesky(h, chol, (2, 1), .03, source=path, seed=4, maxiter=3, verbosity=0)
        for per_factor in (True, False):
            with self.subTest(per_factor=per_factor):
                ham = QCSOR.from_file(path, max_amplitude=.5, per_factor=per_factor, thresh=None)
                kicks = largest_kicks(ham, 2)
                assert_close(kicks if per_factor else kicks.max(), np.full(2, .5) if per_factor else .5,
                             label="largest |d|")
                check_norm(sector_lambda(ham, ham.mu, (2, 1))*np.eye(len(basis))
                           - sor_green_function(ham, basis, basis_map, 3), H)


if __name__ == "__main__":
    unittest.main()
