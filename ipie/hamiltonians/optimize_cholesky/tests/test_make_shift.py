"""Step 8, rewritten for the force-bias roadmap (FB8): the make_shift route in sor_base.

QCSOR.make_shift is gone since FB1. QCSOR.from_cholesky(..., cholesky_shift='median',
one_body_shift='optimal') is the same route (the FB0 golden case chol_hybrid_21_make_shift pins
its channels and Lambda against the f0eda69 make_shift). With the median c_g of each factor's
eigenvalues, L'_g = L_g - c_g I and N = N_up + N_down, the exact identity on the (N_up, N_down)
sector is

    H = bare(h + (N-1) sum_g c_g L'_g, L' x L') + 1/2 N(N-1) sum_g c_g^2,

and compute_h1e_shift picks the one-body shift mu for that bare form (N - 1, not N). In
sor_base's convention the same H reads

    H = bare(h_s, L' x L') + E_c,   h_s = h + (N-1) sum_g c_g L_g,   E_c = -1/2 N(N-1) sum_g c_g^2,

i.e. H = sum_s (h_s - 1/2 sum_g L'_g^2) n_s + 1/2 sum_g rho'_g^2 + E_c. The shift constants go
to Lambda = denom + mu.N + E_c, not to E0, and sum_i a_i U_i = Lambda - H. Every form is checked
in Fock space.
"""

import itertools
import unittest
from unittest.mock import patch

import numpy as np

from ipie.hamiltonians.bitstring_utils import get_all_configs_u11
from ipie.hamiltonians.optimize_cholesky.tests.test_channels import (
    check_norm,
    eri2MB,
    physical2MB,
    quadratic2MB,
    rotation2MB,
)
from ipie.hamiltonians.sor_base import QCSOR, compute_cholesky_shift, compute_h1e_shift

H1E_SHIFT = "ipie.hamiltonians.sor_base.compute_h1e_shift"
TAU1, TAU2 = .03, .04


def tensors(n=4, r=3, seed=5):
    """(h, chol) with nonzero medians, so every factor is actually shifted."""
    rng = np.random.default_rng(seed)
    chol = []
    for g in range(r):
        X, _ = np.linalg.qr(rng.normal(size=(n, n)))
        chol.append((X*(.3*rng.normal(size=n) + (-1)**g*.4*(g + 1))) @ X.T)
    A = rng.normal(size=(n, n))
    return .3*(A + A.T), np.array(chol)


def sector(n, nelec):
    basis = get_all_configs_u11((n, n), nelec)
    return basis, {cf: i for i, cf in enumerate(basis)}


def make_shift_route(h, chol, nelec, **kwargs):
    return QCSOR.from_cholesky(h, chol, nelec, TAU1, TAU2, cholesky_shift="median", one_body_shift="optimal",
                               thresh=None, **kwargs)


class MakeShiftTests(unittest.TestCase):
    SECTORS = ((2, 1), (1, 1), (2, 2))

    def run_route(self, h, chol, nelec):
        """The route, plus copies of the arguments compute_h1e_shift received and what it returned."""
        received, returned = [], []

        def spy(*args):
            received.append(tuple(np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in args))
            returned.append(np.array(compute_h1e_shift(*args), dtype=np.float64))
            return returned[-1]

        with patch(H1E_SHIFT, side_effect=spy):
            ham = make_shift_route(h.copy(), chol.copy(), nelec)
        self.assertEqual(len(received), 1)
        return ham, received[0], returned[0]

    def test_factors_are_shifted_by_their_medians(self):
        h, chol = tensors()
        ell, c = compute_cholesky_shift(chol)
        self.assertTrue(np.all(np.abs(c) > .1))
        ham, _, _ = self.run_route(h, chol, (2, 1))
        np.testing.assert_array_equal(ham.cholesky_shift, np.stack([c, c], axis=1))       # tied, (r, 2)
        np.testing.assert_allclose(ham.chol_lam, np.stack([ell - c[:, None]]*2), atol=1e-14)
        np.testing.assert_allclose(np.median(ham.chol_lam, axis=2), 0., atol=1e-14)

    def test_mu_is_chosen_for_the_shifted_hamiltonian(self):
        """compute_h1e_shift receives the bare form of H for L' (N-1, not N)."""
        h, chol = tensors()
        n = h.shape[0]
        _, c = compute_cholesky_shift(chol)
        Lp = chol - c[:, None, None]*np.eye(n)
        for nelec in self.SECTORS:
            with self.subTest(nelec=nelec):
                ham, (h_bare, eri_bare, chol_bare, nelec_bare, dt1, dt2), mu_bare = self.run_route(h, chol, nelec)
                N = sum(nelec)
                np.testing.assert_allclose(chol_bare, Lp, atol=1e-15)
                np.testing.assert_allclose(eri_bare, np.einsum("gpr,gqs->prqs", Lp, Lp), atol=1e-15)
                self.assertEqual((tuple(nelec_bare), dt1, dt2), (nelec, TAU1, TAU2))
                np.testing.assert_allclose(h_bare, h + (N - 1)*np.einsum("g,gpq->pq", c, Lp), atol=1e-14)
                basis, basis_map = sector(n, nelec)
                H = physical2MB(h, np.einsum("gpr,gqs->prqs", chol, chol), basis, basis_map)
                const = .5*N*(N - 1)*np.sum(c**2)
                check_norm(physical2MB(h_bare, eri_bare, basis, basis_map) + const*np.eye(len(basis)), H)
                # sor_base's h_s differs from the bare h by (N-1) sum c^2 I, and mu by the same constant.
                np.testing.assert_allclose(ham.mu, mu_bare + (N - 1)*np.sum(c**2), rtol=1e-14)

    def test_shifted_form_constants_and_decomposition_reproduce_H(self):
        """H = sum_s (h_s - 1/2 L'^2) n_s + 1/2 sum_g rho'^2 + E_c, and Lambda - sum a U = H."""
        h, chol = tensors()
        n = h.shape[0]
        _, c = compute_cholesky_shift(chol)
        Lp = chol - c[:, None, None]*np.eye(n)
        for nelec in self.SECTORS:
            with self.subTest(nelec=nelec):
                ham, _, _ = self.run_route(h, chol, nelec)
                N = sum(nelec)
                np.testing.assert_allclose(ham.cholesky_energy, -.5*N*(N - 1)*np.sum(c**2), rtol=1e-14)
                np.testing.assert_allclose(ham.Lambda, ham.denom + np.dot(ham.mu, nelec) + ham.cholesky_energy,
                                           rtol=1e-15)
                self.assertEqual(float(ham.E0), 0.)
                basis, basis_map = sector(n, nelec)
                H = physical2MB(h, np.einsum("gpr,gqs->prqs", chol, chol), basis, basis_map)
                # 1/2 sum_g rho'_g^2 = one-body 1/2 sum_g L'_g^2 + the normal-ordered two-body part.
                half_square = .5*np.einsum("gpr,grs->ps", Lp, Lp)
                eri_p = np.einsum("gpr,gqs->prqs", Lp, Lp)
                rho_square = sum(quadratic2MB(half_square, basis, basis_map, s) for s in (0, 1))
                for s, t in itertools.product((0, 1), repeat=2):
                    rho_square = rho_square + .5*eri2MB(eri_p, basis, basis_map, s, t)
                one_body = sum(quadratic2MB(ham.h_sigma[s] - half_square, basis, basis_map, s) for s in (0, 1))
                check_norm(one_body + rho_square + ham.cholesky_energy*np.eye(len(basis)), H)
                G = sum(ham.a_raw[i]*rotation2MB(ham.rotation_matrix(i), basis, basis_map, n)
                        for i in range(ham.nterms))
                check_norm(ham.Lambda*np.eye(len(basis)) - G, H)

    def test_per_factor_tau2(self):
        """one_body_shift='optimal' with a per-factor tau2: compute_h1e_shift gets the (r,) tau2,
        mu is make_shift's (the weighted shift does not depend on tau2), the channels are those of
        the two-call route (mu from a scalar build, then the per-factor build with that mu), and
        Lambda - sum a U = H."""
        h, chol = tensors()
        n = h.shape[0]
        tau2 = np.array([.04, .09, .02])
        for nelec in self.SECTORS:
            with self.subTest(nelec=nelec):
                received = []

                def spy(*args):
                    received.append(args[-1])
                    return compute_h1e_shift(*args)

                with patch(H1E_SHIFT, side_effect=spy):
                    ham = QCSOR.from_cholesky(h, chol, nelec, TAU1, tau2, cholesky_shift="median",
                                              one_body_shift="optimal", thresh=None)
                np.testing.assert_array_equal(received[0], tau2)
                scalar = make_shift_route(h, chol, nelec)
                other = QCSOR.from_cholesky(h, chol, nelec, TAU1, .2, cholesky_shift="median",
                                            one_body_shift="optimal", thresh=None)
                np.testing.assert_allclose(ham.mu, scalar.mu, rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(other.mu, scalar.mu, rtol=1e-12, atol=1e-13)
                two_calls = QCSOR.from_cholesky(h, chol, nelec, TAU1, tau2, cholesky_shift="median",
                                                one_body_shift=tuple(scalar.mu), thresh=None)
                for name in ("kind", "bix", "spin", "mode"):
                    np.testing.assert_array_equal(getattr(ham, name), getattr(two_calls, name))
                for name in ("a_raw", "d"):
                    np.testing.assert_allclose(getattr(ham, name), getattr(two_calls, name), rtol=1e-11, atol=1e-13)
                np.testing.assert_allclose(ham.Lambda, two_calls.Lambda, rtol=1e-13)
                np.testing.assert_array_equal(ham.tau2, tau2)
                basis, basis_map = sector(n, nelec)
                H = physical2MB(h, np.einsum("gpr,gqs->prqs", chol, chol), basis, basis_map)
                G = sum(ham.a_raw[i]*rotation2MB(ham.rotation_matrix(i), basis, basis_map, n)
                        for i in range(ham.nterms))
                check_norm(ham.Lambda*np.eye(len(basis)) - G, H)

    def test_E0_is_left_alone_and_the_constants_go_to_Lambda(self):
        """make_shift added its constants to E0; from_cholesky keeps E0 as given and puts them in Lambda."""
        h, chol = tensors()
        plain = make_shift_route(h, chol, (2, 1))
        offset = make_shift_route(h, chol, (2, 1), E0=1.25)
        self.assertEqual((float(plain.E0), float(offset.E0)), (0., 1.25))
        self.assertEqual(plain.Lambda, offset.Lambda)
        np.testing.assert_array_equal(plain.mu, offset.mu)
        np.testing.assert_array_equal(plain.h_sigma, offset.h_sigma)


if __name__ == "__main__":
    unittest.main()
