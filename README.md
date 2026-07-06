# The Quantum Neural Tangent Kernel: Predicting Trainability Before Training

## Abstract
This project computes the **Neural Tangent Kernel (NTK)** of a quantum neural network — the Gram matrix of its parameter-gradients, $K(x,x') = \langle\nabla_\theta f(x), \nabla_\theta f(x')\rangle$ — and uses it as an analytical lens on training. Three results: (1) the **frozen NTK predicts the training loss curve**, with linearized kernel dynamics tracking real gradient descent (final MSE $1.9\times10^{-3}$ real vs $2.6\times10^{-3}$ predicted); (2) the NTK **drifts by ~44%** during training, showing this finite QNN does genuine *feature learning* rather than sitting in the idealized "lazy" limit — which quantitatively explains the small gap in (1); and (3) the **NTK magnitude decays exponentially with qubit count** ($2.96 \to 0.23$ from 2 to 8 qubits), so the barren-plateau untrainability of Project 02 can be read off analytically, before writing a single training loop.

---

## 1. Introduction
Whether a neural network will train well is usually discovered by trying. The **Neural Tangent Kernel** offers a shortcut: it linearizes the model around its initialization and captures, in a single matrix, how the output responds to parameter changes,

$$K(x,x') = \sum_k \frac{\partial f(x)}{\partial\theta_k}\frac{\partial f(x')}{\partial\theta_k} = \langle\nabla_\theta f(x),\nabla_\theta f(x')\rangle.$$

In the infinite-width limit of a classical network, $K$ is constant throughout training ("lazy training") and gradient descent becomes **kernel regression** with $K$. Under this linearization, the model's outputs on the training set evolve by a simple linear rule,

$$f_{t+1} = f_t - \eta\,\tfrac{2}{n}\,K\,(f_t - y),$$

whose convergence rates are the eigenvalues of $K$. The **quantum** NTK connects the same object to the central trainability question of variational quantum circuits — barren plateaus — because the NTK's scale is set by the gradient magnitude, which is exactly what vanishes on a plateau.

---

## 2. Methodology
- **Model:** a quantum neural network $f(x;\theta) = \langle Z_0\rangle$ — scalar input $x$ angle-encoded on every qubit, followed by `StronglyEntanglingLayers`.
- **NTK:** the parameter-Jacobian $J_{ik} = \partial f(x_i)/\partial\theta_k$ (from PennyLane autograd) gives $K = JJ^\top$.
- **Prediction:** the linearized kernel dynamics above, using the *frozen* initial NTK, compared to real gradient-descent training.
- **Drift:** $\|K_t - K_0\|/\|K_0\|$ recorded each epoch during real training.
- **Barren-plateau scan:** mean $\langle\|\nabla_\theta f\|^2\rangle = \mathrm{mean}\,\mathrm{diag}(K)$ vs. qubit number, averaged over random initializations.

---

## 3. Results

### 3.1 The Q-NTK
![NTK matrix](fig1_ntk_matrix.png)
*Figure 1: The $12\times12$ quantum NTK for a 4-qubit, 72-parameter model. Each entry is the inner product of two data points' parameter-gradients — the object that governs the linearized training dynamics.*

### 3.2 The Frozen NTK Predicts Training
![Predicts](fig2_predicts.png)
*Figure 2: Real QNN gradient descent (solid) vs. the frozen-NTK linearized prediction (dashed). The kernel-regression dynamics of the fixed initial NTK closely reproduce the actual training loss over two orders of magnitude, with only a small gap opening late.*

### 3.3 …But the QNN Is Not Perfectly Lazy
![Drift](fig3_ntk_drift.png)
*Figure 3: The NTK is not constant — it drifts to ~44% of its initial norm over training. This finite-width QNN does partial **feature learning** (the kernel adapts to the data), which is precisely why the real loss (Figure 2) eventually beats the frozen-NTK prediction. The NTK theory is a good but not exact description here.*

### 3.4 Barren Plateaus, Read Off Analytically
*Table 1: NTK scale (mean gradient-norm$^2$) vs. qubit count.*
| Qubits | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathrm{mean\,diag}(K)$ | 2.96 | 2.78 | 1.93 | 1.18 | 0.67 | 0.40 | 0.23 |

![Barren plateau](fig4_barren_ntk.png)
*Figure 4: The NTK's magnitude decays exponentially with qubit number. Since this scale is the typical squared gradient, it is the barren plateau of Project 02 seen through the NTK — and it is computable at initialization, diagnosing untrainability without running any optimization.*

---

## 4. Discussion
The NTK turns "will it train?" into linear algebra. Figure 2 shows the payoff most directly: knowing only the model's gradients *at initialization*, the linearized kernel dynamics forecast the entire training trajectory. One never had to run the optimizer to know roughly how fast the loss would fall — the eigenvalues of a single matrix already encode it.

The honest subtlety is Figure 3. The classical NTK theory is exact only in the infinite-width limit, where the kernel is frozen. This 72-parameter quantum model is far from that limit, and its NTK moves by ~44% during training — the circuit is doing genuine feature learning, reshaping its own kernel to fit the data. That is *why* the real loss slightly outpaces the frozen prediction late in training: an adapting kernel can do better than a fixed one. Rather than a failure of the theory, this is the theory correctly locating its own boundary — and it flags that quantum models, at practical sizes, are typically in a feature-learning rather than a lazy regime, an active research question in the QNTK literature.

Figure 4 is where the analysis earns its keep. The barren plateau — demonstrated empirically in Project 02 by watching gradient variance shrink — is here the *diagonal* of the NTK, and its exponential decay with qubit count is visible directly from initialization. The NTK thus unifies two things this series treated separately: it is simultaneously the object that predicts training speed (via its eigenvalues) and the object that predicts trainability collapse (via its scale). Computing it before optimizing is the closest thing quantum ML has to proving, rather than discovering, whether an architecture will learn.

---

## 5. How to Run
```bash
pip install pennylane matplotlib numpy
python experiment.py
```
Computes the NTK, the prediction-vs-training comparison, the drift, and the barren-plateau scan (a few minutes), writing all four figures + `results_summary.txt`.

### File layout
| File | Contents |
| :--- | :--- |
| `qntk.py` | QNN, parameter-Jacobian, NTK, linearized dynamics, barren-plateau scan |
| `experiment.py` | NTK matrix, prediction vs. training, drift, barren-plateau figures |

---

## References
* Jacot, A., Gabriel, F., & Hongler, C. (2018). Neural tangent kernel: Convergence and generalization in neural networks. *NeurIPS*.
* Liu, J., Najafi, K., Sharma, K., Tacchino, F., Jiang, L., & Mezzacapo, A. (2022). Analytic theory for the dynamics of wide quantum neural networks. *Physical Review Letters*, 130, 150601.
* Shirai, N., Kubo, K., Mitarai, K., & Fujii, K. (2024). Quantum tangent kernel. *Physical Review Research*. 
* McClean, J. R., et al. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9, 4812.
