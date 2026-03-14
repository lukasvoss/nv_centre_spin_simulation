"""Tests for bath geometry and dipolar coupling tensors."""

from __future__ import annotations

import unittest

import numpy as np

from nvcentre_spin_simulation.bath_geometry import (
    build_bath_configuration,
    compute_dipolar_tensor,
    generate_bath_positions,
)


class TestDipolarTensor(unittest.TestCase):
    def test_symmetry(self) -> None:
        rng = np.random.default_rng(42)
        r_vec = rng.normal(size=3)
        r_vec = r_vec / np.linalg.norm(r_vec) * 5.0
        T = compute_dipolar_tensor(r_vec)
        np.testing.assert_allclose(T, T.T, atol=1e-15)

    def test_tracelessness(self) -> None:
        rng = np.random.default_rng(42)
        r_vec = rng.normal(size=3)
        r_vec = r_vec / np.linalg.norm(r_vec) * 5.0
        T = compute_dipolar_tensor(r_vec)
        self.assertAlmostEqual(np.trace(T), 0.0, places=12)

    def test_z_axis_structure(self) -> None:
        """Spin on z-axis -> T = prefactor * diag(-1, -1, 2)."""
        r_vec = np.array([0.0, 0.0, 10.0])
        T = compute_dipolar_tensor(r_vec)
        # r_hat = (0,0,1), so 3*outer - I = diag(-1,-1,2)
        # Check ratio of diagonal elements
        self.assertAlmostEqual(T[0, 0] / T[2, 2], -0.5, places=10)
        self.assertAlmostEqual(T[1, 1] / T[2, 2], -0.5, places=10)
        # Off-diagonal should be zero
        for i in range(3):
            for j in range(3):
                if i != j:
                    self.assertAlmostEqual(T[i, j], 0.0, places=15)

    def test_inverse_cube_scaling(self) -> None:
        """Doubling distance should reduce coupling by factor 8."""
        r_vec1 = np.array([5.0, 0.0, 0.0])
        r_vec2 = np.array([10.0, 0.0, 0.0])
        T1 = compute_dipolar_tensor(r_vec1)
        T2 = compute_dipolar_tensor(r_vec2)
        ratio = np.linalg.norm(T1) / np.linalg.norm(T2)
        self.assertAlmostEqual(ratio, 8.0, places=8)


class TestBathPositions(unittest.TestCase):
    def test_positions_within_shell(self) -> None:
        rng = np.random.default_rng(42)
        positions = generate_bath_positions(1000, 5.0, 30.0, rng)
        distances = np.linalg.norm(positions, axis=1)
        self.assertTrue(np.all(distances >= 5.0 - 1e-10))
        self.assertTrue(np.all(distances <= 30.0 + 1e-10))

    def test_volume_uniformity(self) -> None:
        """Radial distribution should follow r^2 weighting (uniform in volume)."""
        rng = np.random.default_rng(42)
        positions = generate_bath_positions(10000, 5.0, 30.0, rng)
        distances = np.linalg.norm(positions, axis=1)
        r_mid = (5.0 + 30.0) / 2.0
        # More points should be at larger radii (volume goes as r^3)
        n_inner = np.sum(distances < r_mid)
        n_outer = np.sum(distances >= r_mid)
        # Expected ratio: (r_mid^3 - r_min^3) / (r_max^3 - r_min^3)
        expected_inner_frac = (r_mid**3 - 5.0**3) / (30.0**3 - 5.0**3)
        actual_inner_frac = n_inner / len(distances)
        self.assertAlmostEqual(actual_inner_frac, expected_inner_frac, delta=0.03)


class TestBathConfiguration(unittest.TestCase):
    def test_build_configuration(self) -> None:
        rng = np.random.default_rng(42)
        config = build_bath_configuration(10, 5.0, 30.0, rng)
        self.assertEqual(config.n_bath, 10)
        self.assertEqual(config.positions.shape, (10, 3))
        self.assertEqual(config.distances.shape, (10,))
        self.assertEqual(config.coupling_tensors.shape, (10, 3, 3))

    def test_all_tensors_traceless(self) -> None:
        rng = np.random.default_rng(42)
        config = build_bath_configuration(20, 5.0, 30.0, rng)
        for alpha in range(config.n_bath):
            trace = np.trace(config.coupling_tensors[alpha])
            self.assertAlmostEqual(trace, 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
