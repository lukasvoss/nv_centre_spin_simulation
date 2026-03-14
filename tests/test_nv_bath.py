"""Tests for the NV + 13C bath simulation."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.linalg import expm

from nvcentre_spin_simulation.bath_geometry import compute_dipolar_tensor
from nvcentre_spin_simulation.bath_solvers import run_bath_ensemble, run_bath_jump_trajectory
from nvcentre_spin_simulation.nv_bath_model import NVBathModel, build_nv_bath_model
from nvcentre_spin_simulation.operators import pauli_x, pauli_y, pauli_z, spin_matrices


class TestNVBath(unittest.TestCase):

    def test_single_bath_spin_exact_comparison(self) -> None:
        """Critical test: compare jump ensemble against exact propagation for NV + 1 bath spin.

        The NV (S=1, dim=3) + one 13C (I=1/2, dim=2) gives a 6-dim Hilbert space.
        We build the full 6x6 Hamiltonian and compare exact evolution against ensemble average.
        """
        # Build model with 1 bath spin at known position
        model = build_nv_bath_model(1, 8.0, 8.01, seed=42, dt=5e-3, t_max=0.2)

        # Build the full 6x6 Hamiltonian for exact comparison
        sx_e, sy_e, sz_e = spin_matrices(1.0)
        ix = 0.5 * pauli_x()
        iy = 0.5 * pauli_y()
        iz = 0.5 * pauli_z()
        nuclear_ops = [ix, iy, iz]

        eye_s = np.eye(3, dtype=np.complex128)
        eye_b = np.eye(2, dtype=np.complex128)

        # Full Hamiltonian: H_NV x I_b + I_s x H_bath + H_int
        h_full = np.kron(model.h_nv, eye_b) + np.kron(eye_s, model.h_bath[0])

        # Interaction: sum_j S_j x B_{j,0}
        system_ops = [sx_e, sy_e, sz_e]
        for j in range(3):
            h_full += np.kron(system_ops[j], model.bath_ops[0][j])

        # Exact propagation
        phi0 = np.kron(model.psi0, model.chi0_list[0])
        n_steps = model.n_steps
        u_exact = expm(-1.0j * h_full * model.dt)
        phi = phi0.copy()
        for _ in range(n_steps):
            phi = u_exact @ phi

        # Extract exact <S_z> at final time
        sz_full = np.kron(sz_e, eye_b)
        exact_sz = float(np.real(phi.conj() @ sz_full @ phi))

        # Ensemble average from jump solver
        ensemble = run_bath_ensemble(model, n_samples=2000, seed=0, solver="jump")
        ensemble_sz = float(ensemble.mean_sz[-1])

        # Should agree within statistical uncertainty
        self.assertAlmostEqual(ensemble_sz, exact_sz, delta=0.15,
                               msg=f"Ensemble <Sz>={ensemble_sz:.4f} vs exact <Sz>={exact_sz:.4f}")

    def test_zero_coupling_unitary_evolution(self) -> None:
        """With zero coupling tensors, NV evolves unitarily and bath spins are unchanged."""
        model = build_nv_bath_model(3, 5.0, 30.0, seed=42, dt=1e-2, t_max=0.1)

        # Zero out all coupling tensors
        zero_bath_ops = []
        for alpha in range(model.n_bath):
            zero_ops = [np.zeros((2, 2), dtype=np.complex128) for _ in range(3)]
            zero_bath_ops.append(zero_ops)

        model_zero = NVBathModel(
            h_nv=model.h_nv,
            system_ops=model.system_ops,
            psi0=model.psi0,
            n_bath=model.n_bath,
            h_bath=model.h_bath,
            bath_ops=zero_bath_ops,
            chi0_list=model.chi0_list,
            bath_config=model.bath_config,
            hbar=model.hbar,
            dt=model.dt,
            t_max=model.t_max,
            nv_state_label=model.nv_state_label,
        )

        rng = np.random.default_rng(42)
        result = run_bath_jump_trajectory(model_zero, rng)

        # NV should evolve unitarily: norm preserved exactly
        self.assertAlmostEqual(result.psi_norm, 1.0, places=10)
        # No jumps should occur
        self.assertEqual(result.jump_count, 0)
        # Bath spins unchanged (unitary with h_bath, but norms preserved)
        for chi_norm in result.chi_norms:
            self.assertAlmostEqual(chi_norm, 1.0, places=10)

    def test_norm_preservation(self) -> None:
        """Norms of psi and chi should stay near 1 across trajectories."""
        model = build_nv_bath_model(5, 5.0, 30.0, seed=42, dt=1e-2, t_max=0.5)
        rng = np.random.default_rng(0)

        for _ in range(10):
            result = run_bath_jump_trajectory(model, rng)
            self.assertAlmostEqual(result.psi_norm, 1.0, delta=0.3)
            for chi_norm in result.chi_norms:
                self.assertAlmostEqual(chi_norm, 1.0, delta=0.3)

    def test_jump_channel_rates(self) -> None:
        """Verify that rates computation gives physically sensible values."""
        model = build_nv_bath_model(2, 5.0, 30.0, seed=42, dt=1e-2, t_max=0.01)

        psi = model.psi0.copy()
        chi_list = [chi.copy() for chi in model.chi0_list]

        psi_norm = np.linalg.norm(psi)
        total_rate = 0.0
        for alpha in range(model.n_bath):
            chi_norm = np.linalg.norm(chi_list[alpha])
            for j in range(3):
                s_psi = model.system_ops[j] @ psi
                b_chi = model.bath_ops[alpha][j] @ chi_list[alpha]
                rate = (np.linalg.norm(s_psi) * np.linalg.norm(b_chi)) / (psi_norm * chi_norm)
                self.assertGreaterEqual(rate, 0.0)
                total_rate += rate

        # Total rate should be finite and positive for non-trivial coupling
        self.assertGreater(total_rate, 0.0)
        self.assertTrue(np.isfinite(total_rate))

    def test_mean_field_zero_coupling_matches_jump(self) -> None:
        """With zero coupling, mean-field and jump should both give pure unitary evolution."""
        model = build_nv_bath_model(2, 5.0, 30.0, seed=42, dt=1e-2, t_max=0.1)

        zero_bath_ops = []
        for alpha in range(model.n_bath):
            zero_ops = [np.zeros((2, 2), dtype=np.complex128) for _ in range(3)]
            zero_bath_ops.append(zero_ops)

        model_zero = NVBathModel(
            h_nv=model.h_nv,
            system_ops=model.system_ops,
            psi0=model.psi0,
            n_bath=model.n_bath,
            h_bath=model.h_bath,
            bath_ops=zero_bath_ops,
            chi0_list=model.chi0_list,
            bath_config=model.bath_config,
            hbar=model.hbar,
            dt=model.dt,
            t_max=model.t_max,
            nv_state_label=model.nv_state_label,
        )

        ens_jump = run_bath_ensemble(model_zero, n_samples=1, seed=0, solver="jump")
        ens_mf = run_bath_ensemble(model_zero, n_samples=1, seed=0, solver="mean_field")

        np.testing.assert_allclose(ens_jump.mean_sz, ens_mf.mean_sz, atol=1e-10)

    def test_weak_coupling_regime(self) -> None:
        """For realistic parameters (r > 5A), total jump rate * dt should be << 1."""
        model = build_nv_bath_model(10, 5.0, 30.0, seed=42, dt=1e-2, t_max=0.01)

        psi = model.psi0.copy()
        psi_norm = np.linalg.norm(psi)

        total_rate = 0.0
        for alpha in range(model.n_bath):
            chi = model.chi0_list[alpha]
            chi_norm = np.linalg.norm(chi)
            for j in range(3):
                s_psi = model.system_ops[j] @ psi
                b_chi = model.bath_ops[alpha][j] @ chi
                total_rate += (np.linalg.norm(s_psi) * np.linalg.norm(b_chi)) / (psi_norm * chi_norm)

        # gamma_total * dt should be small
        self.assertLess(total_rate * model.dt, 1.0,
                        msg=f"Total rate * dt = {total_rate * model.dt:.4f} is not << 1")


if __name__ == "__main__":
    unittest.main()
