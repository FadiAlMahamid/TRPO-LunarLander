# TRPO for LunarLanderContinuous-v3

A complete implementation of **Trust Region Policy Optimization** (Schulman et al., 2015) with conjugate gradient, line search, and Generalized Advantage Estimation (GAE), applied to the continuous LunarLander environment.

## Overview

TRPO provides stronger monotonic improvement guarantees than PPO by explicitly constraining the KL divergence between old and new policies. Instead of clipping the probability ratio, TRPO solves a constrained optimization problem using second-order methods.

| Component | Addresses | Implementation |
|---|---|---|
| **Trust Region Constraint** | Destructive policy updates | `KL(π_old ∥ π_new) ≤ δ` |
| **Conjugate Gradient** | Natural gradient without inverting Fisher matrix | `x = H⁻¹g` via `cg_iters=10` iterations |
| **Line Search** | KL constraint satisfaction + improvement | Backtracking with decay=0.8 |
| **GAE** | Bias-variance tradeoff in advantages | `Aₜ = Σₗ (γ · λ)ˡ · δₜ₊ₗ` |

## Project Structure

```
TRPO-LunarLander/
├── config.yaml          # All hyperparameters and settings
├── training_script.py   # Main training loop and entry point
├── pg_agent.py          # TRPO agent (CG, line search, Fisher-vector products)
├── policy_network.py    # Gaussian policy: outputs μ and σ
├── value_network.py     # State-value network V(s) for GAE
├── episode_buffer.py    # On-policy episode storage with GAE computation
├── environment.py       # Gymnasium LunarLanderContinuous-v3 wrapper
├── utils.py             # Config loading, plotting, deployment
└── README.md
```

## How TRPO Works

### 1. Network Architecture

Same architecture as PPO and REINFORCE-LunarLander:

- **Policy network** (`policy_network.py`): `Input(8) → FC(128) → ReLU → FC(128) → ReLU → [μ_head, σ_head]`
  - Squashed Gaussian: `a = tanh(N(μ, σ))` with Jacobian correction
  - Same σ processing and conservative initialization

- **Value network** (`value_network.py`): `Input(8) → FC(128) → ReLU → FC(128) → ReLU → FC(1)`
  - Trained separately from the policy (not combined loss like PPO)

### 2. Episode-Based Collection with GAE

TRPO collects complete episodes until the buffer has ≥ `batch_size=512` timesteps (`episode_buffer.py`):

- Stores: `(sₜ, a_unbounded, log π_old(aₜ|sₜ), rₜ, done, V(sₜ))`
- After collection, computes GAE advantages and returns (same formulas as PPO)
- Returns full batch via `get_all()` — TRPO uses full-batch updates, not mini-batches

### 3. Trust Region Objective

The constrained optimization problem (`pg_agent.py`):

```
maximize  E[π_new(aₜ|sₜ) / π_old(aₜ|sₜ) · Aₜ]
subject to  KL(π_old ∥ π_new) ≤ δ
```

The KL divergence for diagonal Gaussians:
```
KL(π_old ∥ π_new) = Σ_d [ log(σ_new_d / σ_old_d) + (σ_old_d² + (μ_old_d − μ_new_d)²) / (2 · σ_new_d²) − 1/2 ]
```

### 4. Conjugate Gradient (Natural Gradient)

To compute the policy update direction, TRPO needs the natural gradient `x = H⁻¹g`, where `H` is the Fisher Information Matrix (Hessian of KL). Directly inverting `H` is infeasible for large networks, so conjugate gradient (`pg_agent.py`) iteratively approximates `x` using only matrix-vector products `Hv`:

```
Initialize: x₀ = 0, r₀ = g, p₀ = g
For i = 0 to cg_iters−1:
    Hp = fisher_vector_product(p)
    α = rᵀr / (pᵀHp + 1e-8)
    x ← x + α · p
    r ← r − α · Hp
    if rᵀr < 1e-10: break  (converged)
    β = rᵀ_new r_new / (rᵀr + 1e-8)
    p ← r + β · p
```

### 5. Fisher-Vector Product (Two-Backward-Pass Trick)

The Fisher-vector product `Hv` is computed without forming `H` explicitly (`pg_agent.py`):

1. Forward pass: compute `KL(π_old ∥ π_new)` under current parameters
2. First backward: `g_KL = ∇_θ KL` (gradient of KL w.r.t. policy parameters, `create_graph=True`)
3. Dot product: `scalar = g_KL · v` (flatten and dot with the vector)
4. Second backward: `Hv = ∇_θ (g_KL · v)` (gradient of the scalar)
5. Add damping: `Hv ← Hv + cg_damping · v` (regularize ill-conditioned Fisher)

### 6. Step Size and Line Search

After conjugate gradient produces the step direction `s = H⁻¹g`:

- **Step size from trust region**: `α = √(2 · δ / (sᵀHs + 1e-8))`
- **Backtracking line search** (`pg_agent.py`): tries decreasing step sizes until both conditions are met:
  1. Surrogate loss improves: `L_new < L_old`
  2. KL constraint satisfied: `KL(π_old ∥ π_new) ≤ δ`
  - Decay factor: `step_size ← step_size × 0.8` (up to 10 attempts)
  - If no valid step found: reverts to old parameters (safe fallback)

### 7. Value Network Training

Unlike PPO's combined loss, TRPO trains the value network separately with a single full-batch MSE step:

```
L_VF = mean((V(sₜ) − Rₜ)²)
```

Gradient clipping (norm ≤ 0.5) applied to value network only — the policy has no gradient clipping (computed via CG).

### Key Formulas

```
Surrogate objective:    L = E[π_new(aₜ|sₜ) / π_old(aₜ|sₜ) · Aₜ]
KL constraint:          KL(π_old ∥ π_new) ≤ δ
KL (diagonal Gaussian): KL = Σ_d [log(σ_new/σ_old) + (σ_old² + (μ_old − μ_new)²) / (2·σ_new²) − 1/2]
Natural gradient:       x = H⁻¹g  (via conjugate gradient)
Fisher-vector product:  Hv = ∇_θ(∇_θ KL · v) + cg_damping · v
Step size:              α = √(2 · δ / (xᵀHx))
GAE advantage:          Aₜ = δₜ + γ · λ · (1 − doneₜ) · Aₜ₊₁
TD residual:            δₜ = rₜ + γ · V(sₜ₊₁) · (1 − doneₜ) − V(sₜ)
Value loss:             L_VF = mean((V(sₜ) − Rₜ)²)
```

## Key Differences from PPO

| Aspect | PPO | TRPO |
|---|---|---|
| **Constraint mechanism** | Ratio clipping (ε = 0.2) | KL divergence constraint (δ = 0.01) |
| **Policy optimizer** | Adam (fixed lr=0.0003) | Conjugate gradient + line search (no lr) |
| **Second-order info** | None (first-order only) | Fisher-vector products (approximate second-order) |
| **Updates per collection** | 320 mini-batch steps | 1 full-batch step |
| **Data collection** | Fixed rollout (2048 steps) | Episodes until ≥ 512 steps |
| **Value network training** | Combined loss (c₁ · L_VF) | Separate MSE step |
| **Computational cost** | Lower (simple clipping) | Higher (CG iterations + line search) |
| **Theoretical guarantee** | Approximate (clipping is a heuristic) | Monotonic improvement (trust region) |
| **Gradient clipping** | Both networks (norm ≤ 0.5) | Value network only |

## Requirements

- Python 3.10+
- PyTorch
- Gymnasium with Box2D support
- NumPy, PyYAML, Matplotlib

## Installation

```bash
pip install torch gymnasium[box2d] numpy pyyaml matplotlib
```

## Running

```bash
# Set mode in config.yaml, then:
python training_script.py
```

Execution modes (set `mode` in `config.yaml`):
- `"new"` — train from scratch
- `"resume"` — load checkpoint and continue training
- `"deploy"` — visualize trained agent

## Configuration

All hyperparameters are in `config.yaml`. Key settings:

- **Trust region**: `max_kl: 0.01` (δ constraint)
- **Conjugate gradient**: `cg_iters: 10`, `cg_damping: 0.01`
- **Line search**: `line_search_steps: 10`, `line_search_decay: 0.8`
- **GAE**: `gae_lambda: 0.95`, `gamma: 0.99`
- **Collection**: `batch_size: 512` (min timesteps per update)
- **Value network**: `lr_value: 0.005`, `hidden_size: 128`
- **Stability**: `grad_clip_norm: 0.5`, `sigma_min: 0.05`, `sigma_max: 5.0`
- **Schedule**: `num_episodes: 3000`, `target_reward: 200`

## References

- Schulman, J., et al. (2015). "Trust Region Policy Optimization." *ICML*.
- Schulman, J., et al. (2016). "High-Dimensional Continuous Control Using Generalized Advantage Estimation." *ICLR*.
