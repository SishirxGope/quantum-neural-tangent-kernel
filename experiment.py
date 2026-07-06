"""
experiment.py — main experiment for Project 17 (Quantum Neural Tangent Kernel)
===============================================================================

Compute the NTK of a quantum neural network and use it to predict and diagnose
training.

Figures:
  fig1_ntk_matrix.png   — the Q-NTK Gram matrix at initialization
  fig2_predicts.png     — real QNN training vs frozen-NTK linearized prediction
  fig3_ntk_drift.png    — how much the NTK moves during training (lazy regime)
  fig4_barren_ntk.png   — NTK magnitude vs qubit count (barren-plateau onset)

Run:  python experiment.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from qntk import (make_qnn, init_theta, ntk, outputs, linearized_prediction,
                  train_qnn, barren_plateau_ntk)

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 1

N_QUBITS = 4
N_LAYERS = 6
LR = 0.1
EPOCHS = 150

# training data: fit a smooth target within the range of <Z> in [-1, 1]
X = np.linspace(-2.0, 2.0, 12)
y = 0.7 * np.sin(1.5 * X)


def main():
    f, shape = make_qnn(N_QUBITS, N_LAYERS)
    theta0 = init_theta(shape, seed=SEED)

    # ---- Q-NTK at initialization ----
    K0, J0 = ntk(f, theta0, X)
    print(f"NTK is {K0.shape[0]}x{K0.shape[0]} (from {J0.shape[1]} parameters).")

    fig1, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(K0, cmap="viridis")
    ax.set_title("Figure 1 — Quantum NTK  K(x_i, x_j) = <grad f(x_i), grad f(x_j)>")
    ax.set_xlabel("data index j"); ax.set_ylabel("data index i")
    fig1.colorbar(im, ax=ax, fraction=0.046)
    fig1.tight_layout()
    fig1.savefig(os.path.join(HERE, "fig1_ntk_matrix.png"), dpi=120)

    # ---- NTK predicts training ----
    f0 = outputs(f, theta0, X)
    ntk_losses = linearized_prediction(f0, y, K0, LR, EPOCHS)
    print("Training the real QNN (gradient descent)...")
    _, real_losses, drift = train_qnn(f, theta0, X, y, LR, EPOCHS, snapshot_ntk=True)
    print(f"  final loss: real {real_losses[-1]:.4f}  NTK-predicted {ntk_losses[-1]:.4f}")

    fig2, ax = plt.subplots(figsize=(9, 6))
    ax.plot(real_losses, color="#d62728", lw=2, label="real QNN training")
    ax.plot(ntk_losses, "--", color="#1f77b4", lw=2, label="frozen-NTK prediction")
    ax.set_yscale("log")
    ax.set_xlabel("epoch"); ax.set_ylabel("training MSE (log)")
    ax.set_title("Figure 2 — The frozen NTK predicts the QNN's training dynamics")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_predicts.png"), dpi=120)

    # ---- NTK drift during training ----
    fig3, ax = plt.subplots(figsize=(9, 6))
    ax.plot(drift, color="#2ca02c", lw=2)
    ax.set_xlabel("epoch"); ax.set_ylabel("relative NTK change  ||K_t - K_0|| / ||K_0||")
    ax.set_title(f"Figure 3 — The NTK drifts during training (final {drift[-1]:.2f})\n"
                 "this finite QNN does partial feature learning, beyond the exact lazy limit")
    ax.grid(alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_ntk_drift.png"), dpi=120)

    # ---- Barren plateau via the NTK scale ----
    print("\nNTK-magnitude vs qubit count (barren-plateau scan)...")
    Xbp = np.linspace(-2, 2, 6)
    qubits, scale = barren_plateau_ntk(range(2, 9), N_LAYERS, Xbp, seeds=[0, 1, 2])
    for q, s in zip(qubits, scale):
        print(f"  {q} qubits: mean ||grad f||^2 = {s:.4e}")

    fig4, ax = plt.subplots(figsize=(9, 6))
    ax.semilogy(qubits, scale, "o-", color="#9467bd", lw=2)
    ax.set_xlabel("number of qubits"); ax.set_ylabel("NTK scale  mean(diag K) ~ E||grad f||^2 (log)")
    ax.set_title("Figure 4 — The NTK magnitude decays exponentially with qubits\n"
                 "vanishing gradients = barren plateau, predicted before any training")
    ax.grid(alpha=0.3, which="both")
    fig4.tight_layout()
    fig4.savefig(os.path.join(HERE, "fig4_barren_ntk.png"), dpi=120)

    with open(os.path.join(HERE, "results_summary.txt"), "w") as fp:
        fp.write(f"final_real_loss={real_losses[-1]:.4f}\n")
        fp.write(f"final_ntk_pred_loss={ntk_losses[-1]:.4f}\n")
        fp.write(f"final_ntk_drift={drift[-1]:.4f}\n")
        fp.write(f"barren_qubits={qubits}\n")
        fp.write(f"barren_scale={[float(f'{s:.3e}') for s in scale]}\n")
    print(f"Saved 4 figures + results_summary.txt to {HERE}")


if __name__ == "__main__":
    main()
