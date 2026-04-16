# Measurement-conditioned bath entanglement in an NV–two-spin Ising model

## Setup and operator conventions

We consider a central spin-1 (NV electronic ground-state triplet) coupled to two spin-1/2 bath spins in a \(12\)-dimensional space \(\mathcal H = \mathbb C^3\otimes\mathbb C^2\otimes\mathbb C^2\), with the NV quantisation basis \(\{|+1\rangle,|0\rangle,|-1\rangle\}\) (spin triplet \(S=1\) with \(m_s=0,\pm1\)). citeturn0search0turn0search20

We work in units \(\hbar=1\). The operators are:

- NV \(S_z\) in the \(\{|+1\rangle,|0\rangle,|-1\rangle\}\) basis:
\[
S_z=\mathrm{diag}(+1,0,-1).
\]
- Bath spin-\(\tfrac12\) operators
\[
I_z^{(k)}=\frac{\sigma_z^{(k)}}{2},
\qquad I_z|\uparrow\rangle=\frac12|\uparrow\rangle,\ \ I_z|\downarrow\rangle=-\frac12|\downarrow\rangle.
\]

The Hamiltonian (with \(H_{\rm NV}=0\) in the chosen frame) is the pure-dephasing / Ising form
\[
H = A_1\bigl(S_z\otimes I_z^{(1)}\otimes \mathbb I\bigr)+A_2\bigl(S_z\otimes \mathbb I\otimes I_z^{(2)}\bigr),
\]
i.e. only \(z\!-\!z\) couplings and no bath–bath interaction.

We introduce the dimensionless interaction phases
\[
\theta_1:=A_1 t,\qquad \theta_2:=A_2 t.
\]

Initial state (as specified):
\[
\rho(0)=|\psi_{\rm NV}\rangle\langle\psi_{\rm NV}|\otimes|\uparrow\downarrow\rangle\langle\uparrow\downarrow|,
\qquad
|\psi_{\rm NV}\rangle=\frac{|0\rangle+|-1\rangle}{\sqrt2}.
\]

## Exact unitary evolution for the Ising coupling

Because \(S_z\) is diagonal and the bath operators act on different bath spins, all terms in \(H\) commute:
\[
\Bigl[S_z\otimes I_z^{(1)},\; S_z\otimes I_z^{(2)}\Bigr]=0.
\]
Hence the unitary is straightforward to exponentiate using the spectral decomposition of \(S_z\):
\[
U(t)=e^{-iHt}
=\sum_{m\in\{+1,0,-1\}} |m\rangle\langle m|\otimes U_m^{\rm (bath)}(t),
\]
with bath conditional unitaries
\[
U_m^{\rm (bath)}(t)=\exp\!\Bigl[-im\bigl(\theta_1 I_z^{(1)}+\theta_2 I_z^{(2)}\bigr)\Bigr].
\]
Since \(I_z^{(1)}\) and \(I_z^{(2)}\) commute and act on different spins, the bath unitary factorises for each \(m\):
\[
U_m^{\rm (bath)}(t)
=\exp(-im\theta_1 I_z^{(1)})\ \otimes\ \exp(-im\theta_2 I_z^{(2)}),
\]
i.e. for each fixed NV eigenvalue \(m\), the bath undergoes a **product** of single-spin phase rotations (a standard pure-dephasing structure). citeturn0search9turn0search1

## Evolved joint state from the specified initial condition

Let \(|b_0\rangle:=|\uparrow\downarrow\rangle\). This bath state is an eigenstate of both \(I_z^{(1)}\) and \(I_z^{(2)}\), and therefore also of \(\theta_1 I_z^{(1)}+\theta_2 I_z^{(2)}\):
\[
\bigl(\theta_1 I_z^{(1)}+\theta_2 I_z^{(2)}\bigr)|\uparrow\downarrow\rangle
=\Bigl(\frac{\theta_1}{2}-\frac{\theta_2}{2}\Bigr)|\uparrow\downarrow\rangle
=\frac{\theta_1-\theta_2}{2}|\uparrow\downarrow\rangle.
\]
Thus
\[
U_{0}^{\rm (bath)}(t)|\uparrow\downarrow\rangle = |\uparrow\downarrow\rangle,
\qquad
U_{-1}^{\rm (bath)}(t)|\uparrow\downarrow\rangle
=e^{+i(\theta_1-\theta_2)/2}\,|\uparrow\downarrow\rangle.
\]

Applying \(U\) to the *pure* initial state
\[
|\Psi(0)\rangle=\frac{|0\rangle+|-1\rangle}{\sqrt2}\otimes|\uparrow\downarrow\rangle,
\]
we obtain
\[
|\Psi(t)\rangle
=U(t)|\Psi(0)\rangle
=\frac{1}{\sqrt2}\Bigl(|0\rangle\otimes|\uparrow\downarrow\rangle
+|-1\rangle\otimes e^{+i(\theta_1-\theta_2)/2}|\uparrow\downarrow\rangle\Bigr).
\]
Factorising the common bath vector,
\[
\boxed{
|\Psi(t)\rangle
=
\Bigl[\frac{|0\rangle+e^{+i(\theta_1-\theta_2)/2}|-1\rangle}{\sqrt2}\Bigr]\ \otimes\ |\uparrow\downarrow\rangle.
}
\]
So **the total state remains a product state for all \(t\)**: the Ising interaction only imprints an overall phase on the \(|-1\rangle\) branch because the bath started in a single \(I_z\)-eigenconfiguration.

Equivalently, in density-operator form,
\[
\rho(t)=|\Psi(t)\rangle\langle\Psi(t)|
=\rho_{\rm NV}(t)\otimes|\uparrow\downarrow\rangle\langle\uparrow\downarrow|,
\]
with
\[
\rho_{\rm NV}(t)=\frac12\Bigl(|0\rangle\langle0|+|-1\rangle\langle-1|
+e^{-i(\theta_1-\theta_2)/2}|0\rangle\langle-1|
+e^{+i(\theta_1-\theta_2)/2}|-1\rangle\langle0|\Bigr).
\]

## Conditioned and unconditional bath density matrices

### Conditioned bath state \(\rho_{\rm bath}^{(\mathrm{cond})}\) for post-selection on \(|0\rangle\)

The unnormalised post-measurement bath operator is
\[
\tilde\rho_{\rm bath}^{(\mathrm{cond})}
=\langle0|\rho(t)|0\rangle
=\langle0|\rho_{\rm NV}(t)|0\rangle\ |\uparrow\downarrow\rangle\langle\uparrow\downarrow|
=\frac12\,|\uparrow\downarrow\rangle\langle\uparrow\downarrow|.
\]
Hence the success probability is
\[
P_0=\mathrm{Tr}(\tilde\rho_{\rm bath}^{(\mathrm{cond})})=\frac12,
\]
and the **normalised** conditioned bath state is independent of \(\theta_{1,2}\):
\[
\boxed{
\rho_{\rm bath}^{(\mathrm{cond})}
=
|\uparrow\downarrow\rangle\langle\uparrow\downarrow|.
}
\]

In the ordered bath basis \(\{|\uparrow\uparrow\rangle,|\uparrow\downarrow\rangle,|\downarrow\uparrow\rangle,|\downarrow\downarrow\rangle\}\),
\[
\boxed{
\rho_{\rm bath}^{(\mathrm{cond})}
=
\begin{pmatrix}
0&0&0&0\\
0&1&0&0\\
0&0&0&0\\
0&0&0&0
\end{pmatrix}.
}
\]

### Unconditional bath state \(\rho_{\rm bath}^{(\mathrm{uncond})}\)

Your “unconditional measurement” is the NV trace in the \(\{|+1\rangle,|0\rangle,|-1\rangle\}\) basis:
\[
\rho_{\rm bath}^{(\mathrm{uncond})}
=\sum_{m\in\{+1,0,-1\}}\langle m|\rho(t)|m\rangle
=\mathrm{Tr}_{\rm NV}[\rho(t)].
\]
Since \(\rho(t)=\rho_{\rm NV}(t)\otimes|\uparrow\downarrow\rangle\langle\uparrow\downarrow|\),
\[
\rho_{\rm bath}^{(\mathrm{uncond})}
=\mathrm{Tr}(\rho_{\rm NV}(t))\ |\uparrow\downarrow\rangle\langle\uparrow\downarrow|
=|\uparrow\downarrow\rangle\langle\uparrow\downarrow|.
\]
Thus
\[
\boxed{
\rho_{\rm bath}^{(\mathrm{uncond})}
=
\rho_{\rm bath}^{(\mathrm{cond})}
=
|\uparrow\downarrow\rangle\langle\uparrow\downarrow|
=
\begin{pmatrix}
0&0&0&0\\
0&1&0&0\\
0&0&0&0\\
0&0&0&0
\end{pmatrix}.
}
\]

## Partial transpose and negativity

The (entanglement) negativity for bipartition \(A|B\) is defined by citeturn1search0turn1search2
\[
\mathcal N(\rho)=\frac{\|\rho^{T_A}\|_1-1}{2},
\]
where \(T_A\) denotes the partial transpose with respect to subsystem \(A\), and \(\|\cdot\|_1\) is the trace norm (sum of singular values). An equivalent characterisation is the sum of absolute values of the negative eigenvalues of \(\rho^{T_A}\). citeturn1search0turn1search2

For the present bath states,
\[
\rho_{\rm bath}=|\uparrow\downarrow\rangle\langle\uparrow\downarrow|
\]
is a rank-1 projector onto a **product** basis state. In the computational basis it is diagonal, and partial transposition leaves it unchanged:
\[
\rho_{\rm bath}^{T_1}=\rho_{\rm bath}.
\]
Therefore its eigenvalues are \(\{1,0,0,0\}\), the trace norm is \(\|\rho_{\rm bath}^{T_1}\|_1=1\), and
\[
\boxed{
\mathcal N\!\bigl(\rho_{\rm bath}^{(\mathrm{cond})}\bigr)=0,
\qquad
\mathcal N\!\bigl(\rho_{\rm bath}^{(\mathrm{uncond})}\bigr)=0,
\qquad \forall\,\theta_1,\theta_2.
}
\]
This is consistent with the Peres–Horodecki PPT criterion for separability in \(2\otimes2\) systems: a separable two-qubit state has a positive semidefinite partial transpose and therefore zero negativity. citeturn1search0turn1search3

## Limiting cases and maximum negativity in this model

Because both bath states are exactly the same projector for all parameters, all requested limiting cases are trivially satisfied:

- \(t\to 0\): \(\rho_{\rm bath}\to|\uparrow\downarrow\rangle\langle\uparrow\downarrow|\) and \(\mathcal N=0\).
- \(A_1=A_2\) (i.e. \(\theta_1=\theta_2\)): unchanged, \(\mathcal N=0\).
- \(A_1=0\) or \(A_2=0\): unchanged, \(\mathcal N=0\).

Moreover, the **maximum conditioned negativity over all times** is
\[
\boxed{
\max_t\ \mathcal N\!\bigl(\rho_{\rm bath}^{(\mathrm{cond})}(t)\bigr)=0,
}
\]
independent of the ratio \(A_1/A_2\).

## Effect of partial NV reset in cycle two

You propose that at the start of cycle \(2\) the NV is not perfectly re-prepared, but instead
\[
\rho_{\rm NV}^{(2)}=p|\psi_{\rm NV}\rangle\langle\psi_{\rm NV}|+(1-p)|0\rangle\langle0|.
\]
Let the bath entering cycle \(2\) be \(\rho_{\rm bath}^{(1)}\). From the cycle-1 derivation above (both conditioned and unconditional), under the stated dynamics and measurement the bath remains
\[
\rho_{\rm bath}^{(1)}=|\uparrow\downarrow\rangle\langle\uparrow\downarrow|.
\]

Cycle-2 joint input is \(\rho_{\rm NV}^{(2)}\otimes\rho_{\rm bath}^{(1)}\). Under the same unitary \(U(t)\), the unconditional bath output is
\[
\rho_{\rm bath}^{(2)}=\mathrm{Tr}_{\rm NV}\!\left[U\bigl(\rho_{\rm NV}^{(2)}\otimes\rho_{\rm bath}^{(1)}\bigr)U^\dagger\right].
\]
Because \(|\uparrow\downarrow\rangle\) is an eigenstate of the bath phase operator \(\theta_1 I_z^{(1)}+\theta_2 I_z^{(2)}\), any conditional bath unitary \(U_m^{\rm(bath)}\) only contributes a global phase and leaves \(\rho_{\rm bath}^{(1)}\) invariant:
\[
U_m^{\rm(bath)}\,\rho_{\rm bath}^{(1)}\,U_m^{\rm(bath)\dagger}=\rho_{\rm bath}^{(1)}\quad \forall m.
\]
Hence, regardless of \(p\),
\[
\boxed{
\rho_{\rm bath}^{(2)}=\rho_{\rm bath}^{(1)}=|\uparrow\downarrow\rangle\langle\uparrow\downarrow|,
\qquad
\mathcal N\!\bigl(\rho_{\rm bath}^{(2)}\bigr)=0.
}
\]
Therefore the “correction to leading order in \((1-p)\)” is simply
\[
\boxed{
\delta \mathcal N = 0 + O\!\bigl((1-p)^2\bigr)
\ \ \text{(indeed, }\delta \mathcal N=0\text{ to all orders)}.
}
\]

## What must change for conditioned entanglement to appear

The hypothesis you quoted—*post-selection generates bath entanglement by selecting coherent superpositions of bath configurations, while the unconditional measurement washes out those coherences*—is a **real and widely used mechanism**, but **it does not activate under the exact assumptions in your steps 1–4**, for two independent reasons:

### Post-selecting on \(|0\rangle\) is QND here

With \(H\propto S_z\) and no transverse NV terms, the NV states \(|m_s\rangle\) are eigenstates of the dynamics; in particular, \(|0\rangle\) is unaffected because \(S_z|0\rangle=0\). Thus a projective measurement onto \(|0\rangle\langle0|\) cannot interfere the \(|0\rangle\) and \(|-1\rangle\) branches unless an additional NV rotation mixes them (as in a full Ramsey sequence, where a second \(\pi/2\) pulse maps phase back to population before \(|0\rangle\) readout). citeturn0search22turn0search6

### The bath starts in a single \(I_z\)-eigenconfiguration

Even if you *did* include a Ramsey readout rotation (so that the NV measurement effectively projects onto a superposition in the \(|0\rangle/|-1\rangle\) subspace), the bath operator induced by Ising coupling is diagonal in the \(\{|\uparrow\uparrow\rangle,|\uparrow\downarrow\rangle,|\downarrow\uparrow\rangle,|\downarrow\downarrow\rangle\}\) basis. Acting on a single basis state \(|\uparrow\downarrow\rangle\) cannot create a superposition of bath configurations and therefore cannot create entanglement between the bath spins.

### Minimal change that *does* produce entanglement (still within Ising-only physics)

To see the intended phenomenon while keeping the Ising Hamiltonian, one needs at least:

1. **Bath coherence in the \(I_z\) basis** (e.g. each bath spin prepared in \(|+\rangle_x=(|\uparrow\rangle+|\downarrow\rangle)/\sqrt2\), which is still a product state with no initial entanglement and with zero \(\langle I_z\rangle\) per spin), and
2. An NV **measurement that interferes** different \(S_z\) branches (e.g. Kraus operator of the form \(K \propto \alpha\,\mathbb I + \beta\,e^{\pm i(\theta_1 I_z^{(1)}+\theta_2 I_z^{(2)})}\)), implemented physically by a Ramsey readout \(\pi/2\) pulse followed by \(|0\rangle\) fluorescence readout. citeturn0search22turn0search6

In that regime, post-selection can apply a **nonlocal** (non-factorisable) operator to the two-spin bath, generating entanglement, whereas tracing out the NV produces a convex mixture of **local** unitaries on the bath (random local \(z\)-rotations), which cannot create entanglement from separable inputs. citeturn0search9turn1search0

---

**Summary of the exact derivation under your stated assumptions**:
\[
\boxed{
\rho_{\rm bath}^{(\mathrm{cond})}
=
\rho_{\rm bath}^{(\mathrm{uncond})}
=
|\uparrow\downarrow\rangle\langle\uparrow\downarrow|,
\qquad
\mathcal N^{(\mathrm{cond})}(\theta_1,\theta_2)=\mathcal N^{(\mathrm{uncond})}(\theta_1,\theta_2)=0.
}
\]
Under the strictly diagonal (pure-dephasing) Ising coupling and the specific bath input \(|\uparrow\downarrow\rangle\), the conditioned-measurement entanglement mechanism is **refuted**: there are no bath coherences to select, and \(|0\rangle\) post-selection does not mix NV branches.