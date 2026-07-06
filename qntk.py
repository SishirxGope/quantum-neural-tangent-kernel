"""
qntk.py — Quantum Neural Tangent Kernel
========================================

The Neural Tangent Kernel (NTK) of a model f(x; theta) is the Gram matrix of its
parameter-gradients:

        K(x, x') = < grad_theta f(x) , grad_theta f(x') >.

For wide classical networks the NTK is (approximately) constant during training,
and gradient descent reduces to *kernel regression* with this fixed kernel — the
"lazy training" regime. This module computes the NTK of a quantum neural network
and uses it to:

  1. predict the training loss curve from the frozen initial NTK (linearized
     dynamics f_{t+1} = f_t - eta K (f_t - y)), and compare to real training;
  2. measure how much the NTK drifts during training (lazy vs feature-learning);
  3. connect the NTK's magnitude to barren plateaus — its scale (mean gradient
     norm) decays exponentially with qubit number, predicting untrainability.
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


def make_qnn(n_qubits, n_layers):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="backprop")
    def f(theta, x):
        for i in range(n_qubits):
            qml.RX(x, wires=i)                       # encode scalar input
        qml.StronglyEntanglingLayers(theta, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    shape = (n_layers, n_qubits, 3)
    return f, shape


def init_theta(shape, seed=0):
    rng = pnp.random.default_rng(seed)
    return pnp.array(rng.uniform(0, 2 * np.pi, size=shape), requires_grad=True)


def jacobian(f, theta, X):
    """Rows = data points, cols = flattened parameters:  J[i] = grad_theta f(x_i)."""
    grad = qml.grad(f, argnums=0)
    return np.array([np.asarray(grad(theta, x)).flatten() for x in X])


def ntk(f, theta, X):
    J = jacobian(f, theta, X)
    return J @ J.T, J


def outputs(f, theta, X):
    return np.array([float(f(theta, x)) for x in X])


def linearized_prediction(f0, y, K, lr, epochs):
    """Frozen-NTK gradient-descent dynamics on the training points (MSE loss).

    For L = mean((f-y)^2), grad_theta L = (2/n) J^T (f-y), so the linearized
    output update is  Δf = J Δθ = -lr (2/n) K (f-y).
    """
    n = len(y)
    f = f0.copy()
    losses = []
    for _ in range(epochs):
        losses.append(float(np.mean((f - y) ** 2)))
        f = f - lr * (2.0 / n) * K @ (f - y)
    return losses


def train_qnn(f, theta, X, y, lr, epochs, snapshot_ntk=False):
    """Real gradient-descent training on MSE; optionally record NTK drift."""
    Xa = pnp.array(X, requires_grad=False)
    ya = pnp.array(y, requires_grad=False)

    def cost(t):
        preds = pnp.stack([f(t, x) for x in Xa])
        return pnp.mean((preds - ya) ** 2)

    opt = qml.GradientDescentOptimizer(stepsize=lr)
    losses, ntk_drift = [], []
    K0 = ntk(f, theta, X)[0] if snapshot_ntk else None
    for _ in range(epochs):
        losses.append(float(cost(theta)))
        if snapshot_ntk:
            Kt = ntk(f, theta, X)[0]
            ntk_drift.append(np.linalg.norm(Kt - K0) / (np.linalg.norm(K0) + 1e-12))
        theta = opt.step(cost, theta)
    return theta, losses, ntk_drift


def barren_plateau_ntk(qubit_range, n_layers, X, seeds):
    """Mean gradient-norm^2 (NTK diagonal) vs qubit count, averaged over inits."""
    scale = []
    for n in qubit_range:
        f, shape = make_qnn(n, n_layers)
        vals = []
        for s in seeds:
            theta = init_theta(shape, seed=s)
            K, _ = ntk(f, theta, X)
            vals.append(np.mean(np.diag(K)))          # ~ mean ||grad f||^2
        scale.append(np.mean(vals))
    return list(qubit_range), scale
