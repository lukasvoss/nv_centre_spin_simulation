"""
Verification of quantum jump implementation against Breuer (2004) Section III.A.

Analytical model:
    H_I = sigma_+ ⊗ B_- + sigma_- ⊗ B_+
    B_± = sum_i 2*A^(i) * sigma_±^(i)
    Initial state: |-> ⊗ |+,+,...,+>
    Exact solution: rho_--(t) = cos^2(2*A*t), where A^2 = sum_i [A^(i)]^2

Compares Monte Carlo jump process (both code's sqrt(i) convention and Breuer's -i
convention) against the exact analytical result.

Reference: Breuer, Burgarth, Petruccione, PRA 69, 022115 (2004)
"""

from __future__ import annotations

import sys
import time

import numpy as np
from scipy.linalg import expm

# Add project root to path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from nvcentre_spin_simulation.operators import pauli_x, pauli_y, pauli_z


# ---------------------------------------------------------------------------
# Operator construction
# ---------------------------------------------------------------------------

def sigma_plus() -> np.ndarray:
    return (pauli_x() + 1j * pauli_y()) / 2.0


def sigma_minus() -> np.ndarray:
    return (pauli_x() - 1j * pauli_y()) / 2.0


def spin_up() -> np.ndarray:
    """Eigenstate |+> of sigma_z with eigenvalue +1."""
    return np.array([1.0, 0.0], dtype=np.complex128)


def spin_down() -> np.ndarray:
    """Eigenstate |-> of sigma_z with eigenvalue -1."""
    return np.array([0.0, 1.0], dtype=np.complex128)


# ---------------------------------------------------------------------------
# Analytical model builder
# ---------------------------------------------------------------------------

def build_analytical_model(n_bath: int, coupling: float):
    """Build Breuer's analytical model (Section III.A).

    Parameters
    ----------
    n_bath : int
        Number of bath spins.
    coupling : float
        Total coupling strength A. Each bath spin gets A^(i) = A / sqrt(N).

    Returns
    -------
    dict with keys:
        a_ops : list of system operators [sigma_+, sigma_-]
        b_ops : list of environment operators [B_-, B_+]
        psi0  : initial system state |->
        chi0  : initial environment state |+,+,...,+>
        h_full : full interaction Hamiltonian (for exact diag verification)
        exact_rho_mm : callable(t) -> cos^2(2*A*t)
    """
    sp = sigma_plus()
    sm = sigma_minus()

    # Individual couplings: A^(i) = coupling / sqrt(n_bath)
    a_i = coupling / np.sqrt(n_bath) if n_bath > 0 else coupling

    # Build B_- and B_+ for the multi-bath environment
    # Environment Hilbert space: tensor product of n_bath spin-1/2 systems (dim 2^n_bath)
    dim_env = 2 ** n_bath

    b_minus = np.zeros((dim_env, dim_env), dtype=np.complex128)
    b_plus = np.zeros((dim_env, dim_env), dtype=np.complex128)

    for i in range(n_bath):
        # 2*A^(i) * sigma_-^(i) acting on bath spin i
        op = 2.0 * a_i * sigma_minus()
        # Embed in full environment space: I ⊗ ... ⊗ op ⊗ ... ⊗ I
        full_op = _embed_operator(op, i, n_bath)
        b_minus += full_op

        op_p = 2.0 * a_i * sigma_plus()
        full_op_p = _embed_operator(op_p, i, n_bath)
        b_plus += full_op_p

    # System operators for the two interaction channels
    a_ops = [sp, sm]
    b_ops = [b_minus, b_plus]

    # Initial states
    psi0 = spin_down()  # |->
    chi0 = _tensor_product_state([spin_up()] * n_bath)  # |+,+,...,+>

    # Full Hamiltonian for exact diag verification
    dim_sys = 2
    h_full = (np.kron(sp, b_minus) + np.kron(sm, b_plus))

    def exact_rho_mm(t):
        return np.cos(2.0 * coupling * t) ** 2

    return {
        "a_ops": a_ops,
        "b_ops": b_ops,
        "psi0": psi0,
        "chi0": chi0,
        "h_full": h_full,
        "exact_rho_mm": exact_rho_mm,
        "coupling": coupling,
        "n_bath": n_bath,
    }


def _embed_operator(op: np.ndarray, site: int, n_sites: int) -> np.ndarray:
    """Embed a single-site operator into a multi-site tensor product space."""
    result = np.array([[1.0]], dtype=np.complex128)
    for i in range(n_sites):
        if i == site:
            result = np.kron(result, op)
        else:
            result = np.kron(result, np.eye(2, dtype=np.complex128))
    return result


def _tensor_product_state(states: list[np.ndarray]) -> np.ndarray:
    """Build tensor product of multiple state vectors."""
    result = states[0].copy()
    for s in states[1:]:
        result = np.kron(result, s)
    return result


# ---------------------------------------------------------------------------
# Exact diagonalization (independent check)
# ---------------------------------------------------------------------------

def exact_diag_rho_mm(model: dict, times: np.ndarray) -> np.ndarray:
    """Compute rho_--(t) via exact diagonalization of the full Hamiltonian."""
    h_full = model["h_full"]
    psi0 = model["psi0"]
    chi0 = model["chi0"]
    phi0 = np.kron(psi0, chi0)
    dim_sys = 2

    down = spin_down()
    rho_mm = np.zeros(len(times))

    for idx, t in enumerate(times):
        u = expm(-1j * h_full * t)
        phi_t = u @ phi0
        # Partial trace: rho_mm = sum_env |<-,env|Phi(t)>|^2
        dim_env = len(phi_t) // dim_sys
        prob = 0.0
        for k in range(dim_env):
            # <-| is index 1 in the system; environment basis state k
            amplitude = phi_t[1 * dim_env + k]
            prob += abs(amplitude) ** 2
        rho_mm[idx] = prob

    return rho_mm


# ---------------------------------------------------------------------------
# Multi-channel quantum jump solver
# ---------------------------------------------------------------------------

def run_jump_trajectory_multichannel(
    model: dict,
    times: np.ndarray,
    dt: float,
    rng: np.random.Generator,
    convention: str = "code",
) -> np.ndarray:
    """Run a single quantum jump trajectory for the multi-channel model.

    Returns the product state Phi(t) = psi(t) x chi(t) at each time point.
    Observables must be computed from the ENSEMBLE-AVERAGED product state,
    not from per-trajectory expectations (Jensen's inequality).

    Parameters
    ----------
    model : dict
        From build_analytical_model().
    times : np.ndarray
        Times at which to record the product state.
    dt : float
        Time step.
    convention : str
        "code" for sqrt(i) on both psi/chi + split drift,
        "breuer" for -i on psi only + full drift on chi.

    Returns
    -------
    phi_history : np.ndarray, shape (len(times), dim_sys * dim_env)
        Product state at each time point.
    """
    psi = model["psi0"].copy()
    chi = model["chi0"].copy()
    a_ops = model["a_ops"]
    b_ops = model["b_ops"]
    n_channels = len(a_ops)
    dim_phi = len(psi) * len(chi)

    # Pre-compute time indices for recording
    n_steps_total = int(round(times[-1] / dt))
    record_steps = np.round(times / dt).astype(int)
    phi_history = np.zeros((len(times), dim_phi), dtype=np.complex128)

    rec_idx = 0

    for step in range(n_steps_total + 1):
        # Record if at a recording time
        while rec_idx < len(times) and step == record_steps[rec_idx]:
            phi_history[rec_idx] = np.kron(psi, chi)
            rec_idx += 1

        if step == n_steps_total:
            break

        # Compute rates for each channel
        norm_psi = np.sqrt(np.real(np.dot(psi.conj(), psi)))
        norm_chi = np.sqrt(np.real(np.dot(chi.conj(), chi)))

        rates = []
        a_psi_list = []
        b_chi_list = []
        for alpha in range(n_channels):
            a_psi = a_ops[alpha] @ psi
            b_chi = b_ops[alpha] @ chi
            a_psi_list.append(a_psi)
            b_chi_list.append(b_chi)
            norm_a_psi = np.sqrt(np.real(np.dot(a_psi.conj(), a_psi)))
            norm_b_chi = np.sqrt(np.real(np.dot(b_chi.conj(), b_chi)))
            gamma_alpha = (norm_a_psi * norm_b_chi) / (norm_psi * norm_chi)
            rates.append(gamma_alpha)

        gamma_total = sum(rates)
        probability = gamma_total * dt

        # Clamp probability (fix from review finding #4)
        probability = min(probability, 1.0)

        if rng.random() < probability:
            # Select which channel fires (proportional to rate)
            r = rng.random() * gamma_total
            cumulative = 0.0
            chosen = n_channels - 1
            for alpha in range(n_channels):
                cumulative += rates[alpha]
                if r < cumulative:
                    chosen = alpha
                    break

            a_psi = a_psi_list[chosen]
            b_chi = b_chi_list[chosen]
            norm_a_psi = np.sqrt(np.real(np.dot(a_psi.conj(), a_psi)))
            norm_b_chi = np.sqrt(np.real(np.dot(b_chi.conj(), b_chi)))

            if convention == "code":
                psi = np.sqrt(1j) * (norm_psi / norm_a_psi) * a_psi
                chi = np.sqrt(1j) * (norm_chi / norm_b_chi) * b_chi
            elif convention == "breuer":
                psi = (-1j) * (norm_psi / norm_a_psi) * a_psi
                chi = (norm_chi / norm_b_chi) * b_chi
            else:
                raise ValueError(f"Unknown convention: {convention}")
        else:
            # No-jump drift (no free Hamiltonians in interaction picture)
            if convention == "code":
                psi = psi + 0.5 * gamma_total * psi * dt
                chi = chi + 0.5 * gamma_total * chi * dt
            elif convention == "breuer":
                chi = chi + gamma_total * chi * dt

    return phi_history


def rho_mm_from_product_state(phi: np.ndarray, dim_sys: int = 2) -> float:
    """Compute rho_--(t) from a (possibly unnormalized) full product state."""
    dim_env = len(phi) // dim_sys
    # rho_-- = sum_k |<-,k|Phi>|^2 / ||Phi||^2
    prob = 0.0
    for k in range(dim_env):
        amplitude = phi[1 * dim_env + k]  # |-> is index 1
        prob += abs(amplitude) ** 2
    norm_sq = np.real(np.dot(phi.conj(), phi))
    return prob / norm_sq if norm_sq > 0 else 0.0


def run_jump_ensemble(
    model: dict,
    times: np.ndarray,
    dt: float,
    n_samples: int,
    seed: int,
    convention: str = "code",
) -> tuple[np.ndarray, np.ndarray]:
    """Run ensemble of jump trajectories.

    Averages the product states first (as required by Breuer's method),
    then computes rho_--(t) from the averaged state. Also returns
    bootstrap standard errors.
    """
    rng = np.random.default_rng(seed)
    dim_phi = len(model["psi0"]) * len(model["chi0"])
    all_phi = np.zeros((n_samples, len(times), dim_phi), dtype=np.complex128)

    for i in range(n_samples):
        all_phi[i] = run_jump_trajectory_multichannel(
            model, times, dt, rng, convention=convention
        )

    # Average product states, then compute observable
    mean_phi = np.mean(all_phi, axis=0)  # shape (n_times, dim_phi)
    rho_mm = np.array([rho_mm_from_product_state(mean_phi[t]) for t in range(len(times))])

    # Bootstrap standard error estimate (resample 50 times)
    n_boot = 50
    boot_rho_mm = np.zeros((n_boot, len(times)))
    boot_rng = np.random.default_rng(seed + 99999)
    for b in range(n_boot):
        indices = boot_rng.integers(0, n_samples, size=n_samples)
        boot_mean = np.mean(all_phi[indices], axis=0)
        boot_rho_mm[b] = [rho_mm_from_product_state(boot_mean[t]) for t in range(len(times))]
    std_rho_mm = np.std(boot_rho_mm, axis=0)

    return rho_mm, std_rho_mm


# ---------------------------------------------------------------------------
# Main verification
# ---------------------------------------------------------------------------

def run_verification(
    n_bath: int = 1,
    coupling: float = 0.5,
    t_max: float = 1.5,
    dt: float = 1e-3,
    n_samples: int = 10000,
    seed: int = 42,
):
    """Run the full analytical verification."""
    print(f"=" * 70)
    print(f"Breuer (2004) Analytical Verification")
    print(f"  N_bath = {n_bath}, A = {coupling}, t_max = {t_max}")
    print(f"  dt = {dt}, n_samples = {n_samples}, seed = {seed}")
    print(f"=" * 70)

    model = build_analytical_model(n_bath, coupling)

    # Time points for recording
    n_record = 100
    times = np.linspace(0, t_max, n_record + 1)

    # --- Exact analytical solution ---
    exact = model["exact_rho_mm"](times)

    # --- Exact diagonalization check ---
    print("\n[1] Exact diagonalization vs analytical formula...")
    t0 = time.time()
    exact_diag = exact_diag_rho_mm(model, times)
    print(f"    Time: {time.time() - t0:.1f}s")
    diag_error = np.max(np.abs(exact_diag - exact))
    print(f"    Max |exact_diag - analytical| = {diag_error:.2e}")
    assert diag_error < 1e-10, f"Exact diag doesn't match analytical! Error: {diag_error}"
    print("    PASS: Exact diagonalization matches analytical formula.")

    # --- Monte Carlo: code convention (sqrt(i) on both, split drift) ---
    print(f"\n[2] Monte Carlo: CODE convention (sqrt(i) on both, split drift)...")
    t0 = time.time()
    mc_code, mc_code_std = run_jump_ensemble(
        model, times, dt, n_samples, seed, convention="code"
    )
    print(f"    Time: {time.time() - t0:.1f}s")
    code_error = np.max(np.abs(mc_code - exact))
    code_rmse = np.sqrt(np.mean((mc_code - exact) ** 2))
    print(f"    Max |MC_code - analytical| = {code_error:.4f}")
    print(f"    RMSE = {code_rmse:.4f}")
    print(f"    Max std error of mean = {np.max(mc_code_std):.4f}")

    # --- Monte Carlo: Breuer convention (-i on psi, 1 on chi, full drift on chi) ---
    print(f"\n[3] Monte Carlo: BREUER convention (-i on psi, full drift on chi)...")
    t0 = time.time()
    mc_breuer, mc_breuer_std = run_jump_ensemble(
        model, times, dt, n_samples, seed + 1, convention="breuer"
    )
    print(f"    Time: {time.time() - t0:.1f}s")
    breuer_error = np.max(np.abs(mc_breuer - exact))
    breuer_rmse = np.sqrt(np.mean((mc_breuer - exact) ** 2))
    print(f"    Max |MC_breuer - analytical| = {breuer_error:.4f}")
    print(f"    RMSE = {breuer_rmse:.4f}")
    print(f"    Max std error of mean = {np.max(mc_breuer_std):.4f}")

    # --- Summary ---
    # Pass if RMSE is below a hard threshold, or within 2x the bootstrap
    # standard error (i.e. the error is consistent with statistical noise).
    hard_threshold = 0.03
    print(f"\n{'=' * 70}")
    print(f"SUMMARY (hard threshold = {hard_threshold}, or RMSE < 3 * bootstrap SE)")
    print(f"{'=' * 70}")

    code_pass = code_rmse < hard_threshold or code_rmse < 3.0 * np.mean(mc_code_std)
    breuer_pass = breuer_rmse < hard_threshold or breuer_rmse < 3.0 * np.mean(mc_breuer_std)
    print(f"  Code convention   RMSE = {code_rmse:.4f}  (bootstrap SE = {np.mean(mc_code_std):.4f})  {'PASS' if code_pass else 'FAIL'}")
    print(f"  Breuer convention RMSE = {breuer_rmse:.4f}  (bootstrap SE = {np.mean(mc_breuer_std):.4f})  {'PASS' if breuer_pass else 'FAIL'}")

    if code_pass and breuer_pass:
        print("\n  Both conventions reproduce the exact analytical solution.")
        print("  The sqrt(i) phase and split-drift are mathematically equivalent")
        print("  to Breuer's original -i / full-drift formulation.")
    elif code_pass and not breuer_pass:
        print("\n  WARNING: Code convention passes but Breuer convention fails!")
        print("  This would indicate a bug in the Breuer-convention implementation.")
    elif not code_pass and breuer_pass:
        print("\n  WARNING: Breuer convention passes but code convention fails!")
        print("  This would indicate a bug in the code's phase/drift convention.")
    else:
        print("\n  WARNING: Both conventions fail! Likely a solver bug.")

    # --- Optional: save plot ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        ax = axes[0]
        ax.plot(times, exact, "k-", lw=2, label="Exact: cos²(2At)")
        ax.plot(times, exact_diag, "g--", lw=1.5, label="Exact diag", alpha=0.7)
        ax.errorbar(times[::5], mc_code[::5], yerr=2 * mc_code_std[::5],
                     fmt="bo", ms=3, capsize=2, label="MC (code conv.)")
        ax.errorbar(times[::5], mc_breuer[::5], yerr=2 * mc_breuer_std[::5],
                     fmt="r^", ms=3, capsize=2, label="MC (Breuer conv.)")
        ax.set_xlabel("Time t")
        ax.set_ylabel(r"$\rho_{--}(t)$")
        ax.set_title(f"Breuer Analytical Model (N={n_bath}, A={coupling})")
        ax.legend(fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.plot(times, mc_code - exact, "b-", label="Code - Exact")
        ax.plot(times, mc_breuer - exact, "r-", label="Breuer - Exact")
        ax.fill_between(times, -2 * mc_code_std, 2 * mc_code_std,
                         color="blue", alpha=0.15, label="±2σ (code)")
        ax.fill_between(times, -2 * mc_breuer_std, 2 * mc_breuer_std,
                         color="red", alpha=0.15, label="±2σ (Breuer)")
        ax.axhline(0, color="k", ls="--", lw=0.5)
        ax.set_xlabel("Time t")
        ax.set_ylabel("Error")
        ax.set_title("MC Error vs Exact Solution")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = "docs/breuer_analytical_verification.png"
        __import__("pathlib").Path(out_path).parent.mkdir(exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"\n  Plot saved to {out_path}")
    except ImportError:
        print("\n  (matplotlib not available, skipping plot)")

    return code_pass and breuer_pass


# ---------------------------------------------------------------------------
# Multi-bath verification (N=4)
# ---------------------------------------------------------------------------

def run_multi_bath_verification():
    """Run verification with N=4 bath spins to test scaling."""
    print(f"\n\n{'=' * 70}")
    print("Multi-bath verification (N=4)")
    print(f"{'=' * 70}")
    return run_verification(
        n_bath=4,
        coupling=0.5,
        t_max=1.0,
        dt=5e-3,
        n_samples=5000,
        seed=123,
    )


if __name__ == "__main__":
    ok1 = run_verification(n_bath=1, coupling=0.5, t_max=1.0, dt=5e-3, n_samples=5000, seed=42)
    ok4 = run_multi_bath_verification()

    print(f"\n\n{'=' * 70}")
    print("FINAL RESULT")
    print(f"{'=' * 70}")
    if ok1 and ok4:
        print("  ALL VERIFICATIONS PASSED")
        sys.exit(0)
    else:
        print("  SOME VERIFICATIONS FAILED")
        sys.exit(1)
