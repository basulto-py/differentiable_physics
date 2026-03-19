
# 🌌 Differentiable Physics & SciML Workspace

Welcome to my repository dedicated to **Scientific Machine Learning (SciML)** and **Differentiable Physics**.

As a researcher in Mathematical and Computational Engineering, I explore the intersection of continuum mechanics, partial differential equations (PDEs), and modern machine learning frameworks. The overarching goal of the projects in this workspace is to embed physical laws into computational models and leverage automatic differentiation to solve complex inverse problems in engineering and biomechanics.

## 🛠️ Tech Stack & Focus Areas

* **Automatic Differentiation & Optimization:** `JAX`, `Optax`
* **Numerical Methods & PDEs:** Finite Element Method (FEM), `Firedrake`, `FEniCSx`
* **Domain Expertise:** Solid Mechanics, Hyperelasticity (e.g., Lung Mechanics), Inverse Problems.

---

## 📂 Projects Portfolio

### 1. [Hyperelastic Material Calibration via JAX](./01_hyperelastic_calibration/)

* **Tags:** `JAX`, `Optax`, `Inverse Problems`, `Biomechanics`
* **Description:** Treats a physical simulation as a differentiable program. Uses `jax.grad` to automatically discover the hidden material parameters ($C_{10}$, $C_{01}$) of an incompressible Mooney-Rivlin hyperelastic material directly from noisy stretch-stress experimental data.
* **Key takeaway:** Replaces traditional non-linear curve fitting with gradient-based optimization through physical equations.

### 2. [Physics-Informed Neural Networks (PINNs) / Continuous Mechanics](./02_coming_soon/) *[WIP]*

* **Tags:** `SciML`, `PDEs`, `Deep Learning`
* **Description:** Future projects will focus on embedding PDE residuals into the loss functions of neural networks to solve forward and inverse problems in solid and fluid mechanics.

---

*Maintained by Elias Basulto - MSc. Student in Mathematical and Computational Engineering.*
