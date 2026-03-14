"""Tests for the NV-centre + nitrogen Hamiltonian model."""

from __future__ import annotations

import unittest

import numpy as np

from nvcentre_spin_simulation.nv_model import build_nv_nitrogen_model, propagate_nv_exact


class TestNVNitrogenModel(unittest.TestCase):
    def test_hermiticity_14n(self) -> None:
        model = build_nv_nitrogen_model(14)
        diff = np.linalg.norm(model.hamiltonian - model.hamiltonian.conj().T)
        self.assertAlmostEqual(diff, 0.0, places=12)

    def test_hermiticity_15n(self) -> None:
        model = build_nv_nitrogen_model(15)
        diff = np.linalg.norm(model.hamiltonian - model.hamiltonian.conj().T)
        self.assertAlmostEqual(diff, 0.0, places=12)

    def test_real_eigenvalues_14n(self) -> None:
        model = build_nv_nitrogen_model(14)
        eigenvalues = np.linalg.eigvalsh(model.hamiltonian)
        self.assertTrue(np.allclose(eigenvalues.imag, 0.0, atol=1e-12))

    def test_real_eigenvalues_15n(self) -> None:
        model = build_nv_nitrogen_model(15)
        eigenvalues = np.linalg.eigvalsh(model.hamiltonian)
        self.assertTrue(np.allclose(eigenvalues.imag, 0.0, atol=1e-12))

    def test_norm_preservation_14n(self) -> None:
        model = build_nv_nitrogen_model(14, dt=1e-2, t_max=1.0)
        phi = propagate_nv_exact(model)
        self.assertAlmostEqual(np.linalg.norm(phi), 1.0, places=12)

    def test_norm_preservation_15n(self) -> None:
        model = build_nv_nitrogen_model(15, dt=1e-2, t_max=1.0)
        phi = propagate_nv_exact(model)
        self.assertAlmostEqual(np.linalg.norm(phi), 1.0, places=12)

    def test_eigenvalues_match_verification(self) -> None:
        """Cross-check eigenvalues against the verification model."""
        from verification.models import build_nv_model

        for isotope in [14, 15]:
            with self.subTest(isotope=isotope):
                our_model = build_nv_nitrogen_model(isotope)
                ref_model = build_nv_model(isotope)
                our_eigs = np.sort(np.linalg.eigvalsh(our_model.hamiltonian))
                ref_eigs = np.sort(np.linalg.eigvalsh(ref_model.hamiltonian))
                np.testing.assert_allclose(our_eigs, ref_eigs, atol=1e-10)

    def test_hamiltonian_dimensions(self) -> None:
        model_14 = build_nv_nitrogen_model(14)
        self.assertEqual(model_14.hamiltonian.shape, (9, 9))  # S=1 x I=1
        model_15 = build_nv_nitrogen_model(15)
        self.assertEqual(model_15.hamiltonian.shape, (6, 6))  # S=1 x I=1/2

    def test_invalid_isotope_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_nv_nitrogen_model(13)


if __name__ == "__main__":
    unittest.main()
