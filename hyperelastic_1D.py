"""
Description: Solves an inverse problem to discover the material parameters 
(C10, C01) of an incompressible Mooney-Rivlin hyperelastic material 
given noisy experimental stretch-stress data, using JAX autodiff and Optax.
"""

import jax
import jax.numpy as jnp
import optax
import matplotlib.pyplot as plt

# 1. FORWARD PHYSICS MODEL: Mooney-Rivlin Uniaxial Tension
# Engineering stress formula for incompressible Mooney-Rivlin
def mooney_rivlin_stress(params, stretch):
    C10 = params['C10']
    C01 = params['C01']
    # Formula: sigma = 2 * (lambda - 1/lambda^2) * (C10 + C01/lambda)
    return 2.0 * (stretch - 1.0 / stretch**2) * (C10 + C01 / stretch)

# 2. LOSS FUNCTION: Mean Squared Error (The Inverse Problem objective)
@jax.jit
def loss_fn(params, stretch_data, stress_data):
    stress_pred = mooney_rivlin_stress(params, stretch_data)
    return jnp.mean((stress_pred - stress_data)**2)

# 3. GENERATE SYNTHETIC "EXPERIMENTAL" DATA
# These are the hidden "ground truth" parameters we want our AI to discover
true_params = {'C10': 1.5, 'C01': 0.5}
stretch_data = jnp.linspace(1.0, 2.5, 100) # Stretching from 100% to 250%

# Add Gaussian noise to simulate real biological tissue measurements
key = jax.random.PRNGKey(42)
noise = 0.15 * jax.random.normal(key, stretch_data.shape)
stress_data_noisy = mooney_rivlin_stress(true_params, stretch_data) + noise

# 4. INITIALIZE OPTIMIZATION (JAX + Optax)
# We start with a completely wrong guess for the material parameters
init_params = {'C10': 0.1, 'C01': 0.1} 
optimizer = optax.adam(learning_rate=0.05)
opt_state = optimizer.init(init_params)

# Create a function that computes both the loss and the exact gradients
loss_and_grad = jax.value_and_grad(loss_fn)

# 5. DIFFERENTIABLE OPTIMIZATION STEP (Compiled for GPU/TPU speed)
@jax.jit
def step(params, opt_state, stretch, stress):
    loss, grads = loss_and_grad(params, stretch, stress)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

# 6. RUN THE TRAINING LOOP
print("Starting Physics-Informed Optimization...")
params = init_params

loss_history = []
for i in range(500):
    params, opt_state, loss = step(params, opt_state, stretch_data, stress_data_noisy)
    loss_history.append(loss)
    if i % 100 == 0:
        print(f"Iteration {i:03d} | Loss: {loss:.4f} | C10: {params['C10']:.3f} | C01: {params['C01']:.3f}")

print("\nOptimization Complete!")
print(f"Target Params:   C10: {true_params['C10']:.3f}, C01: {true_params['C01']:.3f}")
print(f"Discovered:      C10: {params['C10']:.3f}, C01: {params['C01']:.3f}")

# 7. VISUALIZATION
stress_learned = mooney_rivlin_stress(params, stretch_data)
stress_true_clean = mooney_rivlin_stress(true_params, stretch_data)

plt.figure(figsize=(8, 5))
plt.scatter(stretch_data, stress_data_noisy, label='Noisy Experimental Data', color='gray', alpha=0.5)
plt.plot(stretch_data, stress_true_clean, label='True Physics', color='black', linestyle='--')
plt.plot(stretch_data, stress_learned, label='JAX Learned Physics', color='red', linewidth=2)
plt.xlabel('Stretch ($\lambda$)')
plt.ylabel('Engineering Stress ($\sigma$)')
plt.title('Hyperelastic Material Calibration via JAX Differentiable Physics')
plt.legend()
plt.grid(True)
plt.show()