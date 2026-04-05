import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal
from policy_network import PolicyNetwork
from value_network import ValueNetwork
from episode_buffer import EpisodeBuffer


# ===================================================================
# --- The TRPO Agent (Continuous Actions, Trust Region) ---
# ===================================================================
class TRPOAgent:
    """
    TRPO agent for continuous action spaces (e.g., LunarLanderContinuous).

    Implements Trust Region Policy Optimization (Schulman et al., 2015) with
    Generalized Advantage Estimation (GAE):

        maximize  E[π_new(a|s)/π_old(a|s) · Aₜ]
        subject to  KL(π_old ∥ π_new) ≤ δ

    The KL constraint is enforced via:
        1. Conjugate gradient to compute the natural gradient: x = H⁻¹g
        2. Step size: α = sqrt(2·δ / (xᵀHx))
        3. Backtracking line search to satisfy both KL constraint and improvement

    Uses a squashed Gaussian policy (same as REINFORCE):
        1. Network outputs raw (unbounded) μ and σ.
        2. Sample action_unbounded ~ N(μ, σ), then squash: action = tanh(action_unbounded).
        3. Log prob includes Jacobian correction for the tanh transformation.

    Key difference from PPO: instead of clipping the probability ratio,
    TRPO explicitly constrains the KL divergence between old and new policies
    using conjugate gradient and line search. This provides stronger theoretical
    guarantees of monotonic improvement but is more computationally expensive.

    Key difference from REINFORCE: TRPO uses GAE for advantage estimation
    (lower variance than Monte Carlo returns) and computes the policy step
    size from the trust region constraint rather than using a fixed learning rate.
    """
    def __init__(self, state_size, action_size, lr_value, gamma,
                 device, hidden_size=128, grad_clip_norm=0.5, eps=1e-6,
                 sigma_eps=1e-5, sigma_min=0.05, sigma_max=5.0,
                 max_kl=0.01, gae_lambda=0.95,
                 cg_iters=10, cg_damping=0.1,
                 line_search_steps=10, line_search_decay=0.8):
        """
        Initializes the TRPO agent for continuous control.

        Note: TRPO does NOT have a policy learning rate. The policy step size
        is computed from the trust region constraint (max_kl) via conjugate
        gradient and line search.

        Args:
            state_size (int): Dimension of the observation space.
            action_size (int): Dimension of the continuous action space.
            lr_value (float): Learning rate for the value network only (α_V).
            gamma (float): Discount factor γ for future rewards.
            device (torch.device): Device to run computations on.
            hidden_size (int): Hidden layer size for both networks.
            grad_clip_norm (float): Maximum gradient norm for value network clipping.
            eps (float): Small constant ε for numerical stability. Used in the Jacobian
                         correction (log(1 − tanh²  + ε)) and advantage normalization
                         (std + ε) to prevent log(0) and division by zero.
            sigma_eps (float): Numerical stability floor added to softplus output.
            sigma_min (float): Lower clamp bound for the policy's σ output.
            sigma_max (float): Upper clamp bound for the policy's σ output.
            max_kl (float): Trust region constraint δ — maximum allowed KL
                            divergence between old and new policies per update.
            gae_lambda (float): GAE smoothing parameter λ (0 = TD(0), 1 = Monte Carlo).
            cg_iters (int): Maximum iterations for the conjugate gradient solver.
            cg_damping (float): Damping coefficient added to the Fisher-vector product
                                for numerical stability (regularization of H).
            line_search_steps (int): Maximum backtracking steps in the line search.
            line_search_decay (float): Multiplicative decay factor for the step size
                                       at each backtracking iteration.
        """
        self.gamma = gamma
        self.device = device
        self.grad_clip_norm = grad_clip_norm
        self.eps = eps
        self.max_kl = max_kl
        self.gae_lambda = gae_lambda
        self.cg_iters = cg_iters
        self.cg_damping = cg_damping
        self.line_search_steps = line_search_steps
        self.line_search_decay = line_search_decay

        # --- Policy Network (Actor) ---
        # Outputs (mu, σ) for the squashed Gaussian policy.
        # No optimizer — TRPO computes the step directly via conjugate gradient.
        self.policy_net = PolicyNetwork(
            state_size, action_size, hidden_size,
            sigma_eps=sigma_eps, sigma_min=sigma_min, sigma_max=sigma_max
        ).to(device)

        # --- Value Network (Critic) ---
        # Updated separately via standard gradient descent with its own optimizer.
        self.value_net = ValueNetwork(state_size, hidden_size).to(device)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=lr_value)

        # --- On-Policy Episode Buffer ---
        self.buffer = EpisodeBuffer()

    def choose_action(self, state, deterministic=False):
        """
        Samples a continuous action from the squashed Gaussian policy.

        The network outputs raw (unbounded) μ and σ. An action is sampled
        from N(μ, σ) and squashed through tanh to bound it to (−1, 1).
        The log probability includes the Jacobian correction for the tanh transformation:

            log π(a|s) = log N(action_unbounded; μ, σ) − Σ log(1 − tanh²(action_unbounded))

        For TRPO, this method also returns the value estimate V(s) and the
        raw pre-tanh action, which are needed for advantage computation and
        surrogate loss computation respectively.

        Args:
            state (np.ndarray): The current observation vector.
            deterministic (bool): If True, return the mean action (no sampling).

        Returns:
            tuple: (action_np, log_prob, value, action_unbounded_np)
                - action_np (np.ndarray): The squashed action vector, shape (action_size,).
                - log_prob (float): Scalar log probability (detached). None when deterministic.
                - value (float): V(s) estimate from the critic. None when deterministic.
                - action_unbounded_np (np.ndarray): Raw pre-tanh action. None when deterministic.
        """
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

        if deterministic:
            # Deployment: use the mean action, squashed to [−1, 1] via tanh.
            # No exploration noise — we take the mode of the policy.
            with torch.no_grad():
                mu, _ = self.policy_net(state_t)
                action = torch.tanh(mu)
                return action.cpu().numpy()[0], None, None, None

        # The policy network outputs raw (unbounded) μ and σ.
        # We construct the Gaussian distribution π(a|s) = N(μ(s), σ(s)).
        with torch.no_grad():
            mu, sigma = self.policy_net(state_t)

            # Sample from the Gaussian: action_unbounded = μ + σ·ε
            action_unbounded = Normal(mu, sigma).sample()  # (1, action_size)

            # Apply tanh to strictly bound the action to (−1, 1).
            # This guarantees the action sent to the environment matches the action
            # the log_prob is computed for — no silent clipping mismatch.
            action = torch.tanh(action_unbounded)

            # Compute log π(aₜ|sₜ) with Jacobian correction for tanh squashing:
            #   log π(a|s) = log N(a_unbounded; μ, σ) − Σ log(1 − tanh²(a_unbounded))
            log_prob = self.compute_log_probs(mu, sigma, action_unbounded)

            # Get value estimate V(s) from the critic
            value = self.value_net(state_t)

        action_np = action.cpu().numpy()[0]
        action_unbounded_np = action_unbounded.cpu().numpy()[0]
        log_prob_scalar = log_prob.item()
        value_scalar = value.item()

        return action_np, log_prob_scalar, value_scalar, action_unbounded_np

    def store_step(self, state, action_unbounded, log_prob, reward, done, value):
        """
        Stores one time step's data in the episode buffer.

        TRPO stores more data than REINFORCE because it needs to:
        - Re-evaluate actions under the updated policy (needs action_unbounded)
        - Compute importance sampling ratios (needs old log π)
        - Bootstrap GAE computation (needs done flags and values)

        Args:
            state (np.ndarray): The observation at this time step.
            action_unbounded (np.ndarray): The raw pre-tanh action from N(μ, σ).
            log_prob (float): log π_old(aₜ | sₜ), detached from the graph.
            reward (float): The immediate reward from the environment.
            done (bool): Whether the episode ended at this step.
            value (float): V(sₜ) predicted by the critic at this step.
        """
        self.buffer.store(state, action_unbounded, log_prob, reward, done, value)

    def compute_log_probs(self, mu, sigma, actions_unbounded):
        """
        Computes log probabilities of actions under a Gaussian policy with
        Jacobian correction for the tanh squashing transformation.

            log π(a|s) = log N(a_unbounded; μ, σ) − Σ_d log(1 − tanh²(a_unbounded_d))

        This is the shared computation used by both choose_action (during
        collection) and the surrogate loss (during the policy update).

        Args:
            μ (torch.Tensor): Policy means, shape (batch, action_size).
            σ (torch.Tensor): Policy stds, shape (batch, action_size).
            actions_unbounded (torch.Tensor): Raw pre-tanh actions,
                shape (batch, action_size).

        Returns:
            torch.Tensor: Log probabilities, shape (batch,).
        """
        dist = Normal(mu, sigma)
        action_squashed = torch.tanh(actions_unbounded)
        log_prob = dist.log_prob(actions_unbounded)                                # (batch, action_size)
        log_prob = log_prob - torch.log(1 - action_squashed.pow(2) + self.eps)     # Jacobian correction
        return log_prob.sum(dim=1)                                                 # (batch,)

    def compute_surrogate_loss(self, new_log_probs, old_log_probs, advantages):
        """
        Computes the surrogate objective for the TRPO policy update.

            L(θ) = −E[r(θ) · Aₜ]   where r(θ) = π_new(a|s) / π_old(a|s)

        Returns the negative (for minimization conventions). TRPO's line search
        checks for a decrease in this value, which corresponds to an improvement
        in the original objective.

        Args:
            new_log_probs (torch.Tensor): Log probs under current policy, shape (batch,).
            old_log_probs (torch.Tensor): Log probs under old policy, shape (batch,).
            advantages (torch.Tensor): GAE advantages, shape (batch,).

        Returns:
            torch.Tensor: Scalar surrogate loss (negated objective).
        """
        # r(θ) = π_new(aₜ|sₜ) / π_old(aₜ|sₜ) = exp(log π_new − log π_old)
        ratio = torch.exp(new_log_probs - old_log_probs)

        # L = −E[r(θ) · Aₜ]
        return -(ratio * advantages).mean()

    def compute_kl(self, old_mu, old_sigma, new_mu, new_sigma):
        """
        Computes the mean KL divergence between the old and new policies.

        Uses the analytical KL divergence for diagonal Gaussian distributions:
            KL(p ∥ q) = Σ_d [ log(σ_q_d / σ_p_d)
                              + (σ_p_d² + (μ_p_d − μ_q_d)²) / (2·σ_q_d²)
                              − 1/2 ]

        where p = old policy (π_old) and q = new policy (π_new).
        The sum is over action dimensions d, and the mean is over the batch.

        Args:
            old_mu (torch.Tensor): Old policy means, shape (batch, action_size).
            old_sigma (torch.Tensor): Old policy stds, shape (batch, action_size).
            new_mu (torch.Tensor): New policy means, shape (batch, action_size).
            new_sigma (torch.Tensor): New policy stds, shape (batch, action_size).

        Returns:
            torch.Tensor: Scalar mean KL divergence across the batch.
        """
        # KL(π_old ∥ π_new) for diagonal Gaussians
        # = Σ_d [ log(σ_new / σ_old) + (σ_old² + (μ_old − μ_new)²) / (2·σ_new²) − 0.5 ]
        kl = (
            torch.log(new_sigma / old_sigma)
            + (old_sigma.pow(2) + (old_mu - new_mu).pow(2)) / (2.0 * new_sigma.pow(2))
            - 0.5
        )

        # Sum over action dimensions, mean over batch
        kl = kl.sum(dim=1).mean()

        return kl

    def fisher_vector_product(self, states, vector, old_mu, old_sigma):
        """
        Computes the Fisher-vector product Hv using the KL Hessian trick.

        Instead of explicitly forming the Fisher information matrix H (which
        would be enormous for neural networks), we compute the product Hv
        using two backward passes through the KL divergence:

            1. Compute KL divergence between old and current policy.
            2. First backward: get gradient of KL w.r.t. policy params.
            3. Dot product: (∇KL)ᵀ · v — a scalar.
            4. Second backward: get gradient of this scalar w.r.t. policy params.
            5. Result = H·v + damping·v

        The damping term (cg_damping·v) regularizes the Fisher matrix,
        preventing ill-conditioning when some eigenvalues are near zero.

        Args:
            states (torch.Tensor): Batch of state vectors, shape (batch, state_size).
            vector (torch.Tensor): The vector v to multiply with H, shape (n_params,).
            old_mu (torch.Tensor): Old policy means (detached), shape (batch, action_size).
            old_sigma (torch.Tensor): Old policy stds (detached), shape (batch, action_size).

        Returns:
            torch.Tensor: The Fisher-vector product Hv + damping·v, shape (n_params,).
        """
        # --- Step 1: Get new distribution and compute KL divergence ---
        # π_new(a|s) = N(new_mu(s), new_sigma(s)) from the current policy network
        new_mu, new_sigma = self.policy_net(states)

        # KL(π_old ∥ π_new) — measures how much the policy has changed
        kl = self.compute_kl(old_mu, old_sigma, new_mu, new_sigma)

        # --- Step 2: First backward pass — gradient of KL w.r.t. policy parameters ---
        # create_graph=True is essential: we need to differentiate through these
        # gradients again in step 4 (second-order derivative).
        policy_params = list(self.policy_net.parameters())
        grads = torch.autograd.grad(kl, policy_params, create_graph=True)
        flat_grads = torch.cat([g.contiguous().view(-1) for g in grads])

        # --- Step 3: Dot product of ∇KL with the input vector ---
        # This gives a scalar whose gradient w.r.t. params is the Fisher-vector product.
        kl_v = (flat_grads * vector).sum()

        # --- Step 4: Second backward pass — gradient of the dot product ---
        # This effectively computes H·v where H is the Hessian of KL.
        grads2 = torch.autograd.grad(kl_v, policy_params)
        flat_grads2 = torch.cat([g.contiguous().view(-1) for g in grads2])

        # --- Step 5: Add damping for numerical stability ---
        return flat_grads2 + self.cg_damping * vector

    def conjugate_gradient(self, states, b, old_mu, old_sigma):
        """
        Solves Hx = b for x using the conjugate gradient algorithm.

        Instead of inverting the Fisher information matrix H (which is
        infeasible for neural networks), CG iteratively approximates x = H⁻¹b
        using only matrix-vector products (fisher_vector_product).

        This is the key computational trick that makes TRPO practical:
        CG requires O(k·n) work for k iterations over n parameters,
        versus O(n³) for direct matrix inversion.

        Args:
            states (torch.Tensor): Batch of state vectors for Fisher-vector products.
            b (torch.Tensor): The target vector (policy gradient g), shape (n_params,).
            old_mu (torch.Tensor): Old policy means (detached).
            old_sigma (torch.Tensor): Old policy stds (detached).

        Returns:
            torch.Tensor: Approximate solution x = H⁻¹b, shape (n_params,).
        """
        # Initialize: x₀ = 0, r₀ = b − H·x₀ = b, p₀ = r₀
        x = torch.zeros_like(b)
        r = b.clone()
        p = b.clone()
        rdotr = r.dot(r)

        for i in range(self.cg_iters):
            # Compute H·p using the Fisher-vector product trick
            Hp = self.fisher_vector_product(states, p, old_mu, old_sigma)

            # Step size: α = rᵀr / (pᵀHp)
            pHp = p.dot(Hp)
            alpha = rdotr / (pHp + 1e-8)

            # Update: x ← x + α·p, r ← r − α·Hp
            x = x + alpha * p
            r = r - alpha * Hp

            # Check convergence
            new_rdotr = r.dot(r)
            if new_rdotr < 1e-10:
                break

            # Update search direction: p ← r + β·p
            beta = new_rdotr / (rdotr + 1e-8)
            p = r + beta * p
            rdotr = new_rdotr

        return x

    def line_search(self, step_dir, max_step_size, states, actions_unbounded,
                    old_log_probs, advantages, old_mu, old_sigma):
        """
        Backtracking line search to enforce the trust region constraint.

        Tries progressively smaller steps along the natural gradient direction
        until both conditions are satisfied:
            (a) L(θ_new) < L(θ_old)            — surrogate objective improved
            (b) KL(π_old ∥ π_new) ≤ δ          — policy stayed within trust region

        If no step is accepted after all attempts, reverts to old parameters.

        Args:
            step_dir (torch.Tensor): Natural gradient direction x = H⁻¹g, shape (n_params,).
            max_step_size (torch.Tensor): Initial step size from trust region formula.
            states (torch.Tensor): Batch of state vectors, shape (batch, state_size).
            actions_unbounded (torch.Tensor): Raw pre-tanh actions, shape (batch, action_size).
            old_log_probs (torch.Tensor): Log probs under old policy, shape (batch,).
            advantages (torch.Tensor): GAE advantages, shape (batch,).
            old_mu (torch.Tensor): Old policy means (detached), shape (batch, action_size).
            old_sigma (torch.Tensor): Old policy stds (detached), shape (batch, action_size).

        Returns:
            float: The surrogate loss after the update (or old loss if no step accepted).
        """
        old_params = self.flat_params(self.policy_net)
        # When evaluating the surrogate under the old policy, the ratio
        # exp(log π_old − log π_old) = 1 for every sample, so the
        # surrogate loss simplifies to −mean(advantages).
        old_loss = -advantages.mean().item()

        step_size = max_step_size

        for i in range(self.line_search_steps):
            # θ_new ← θ_old + α·x
            new_params = old_params + step_size * step_dir
            self.set_flat_params(self.policy_net, new_params)

            with torch.no_grad():
                # π_new(a|s) = N(new_μ(s), new_σ(s)) from updated network
                new_mu, new_sigma = self.policy_net(states)
                new_log_probs = self.compute_log_probs(new_mu, new_sigma, actions_unbounded)

                # (a) L(θ_new) < L(θ_old)?
                new_loss = self.compute_surrogate_loss(
                    new_log_probs, old_log_probs, advantages
                ).item()

                # (b) KL(π_old ∥ π_new) ≤ δ?
                kl = self.compute_kl(old_mu, old_sigma, new_mu, new_sigma).item()

            if new_loss < old_loss and kl <= self.max_kl:
                return new_loss

            step_size = step_size * self.line_search_decay

        # No step accepted — revert to old parameters
        self.set_flat_params(self.policy_net, old_params)
        return old_loss

    def flat_params(self, model):
        """
        Flattens all model parameters into a single 1D tensor.

        Used to save/restore the policy parameters during line search,
        where we need to try different parameter vectors and potentially
        revert to the old parameters if the KL constraint is violated.

        Args:
            model (nn.Module): The neural network whose parameters to flatten.

        Returns:
            torch.Tensor: All parameters concatenated into a 1D tensor.
        """
        return torch.cat([p.data.contiguous().view(-1) for p in model.parameters()])

    def set_flat_params(self, model, flat_params):
        """
        Sets model parameters from a flat 1D tensor.

        The inverse of flat_params(): takes a concatenated parameter vector
        and distributes it back into the model's parameter tensors.

        Args:
            model (nn.Module): The neural network whose parameters to set.
            flat_params (torch.Tensor): The flat parameter vector to load.
        """
        offset = 0
        for p in model.parameters():
            numel = p.numel()
            p.data.copy_(flat_params[offset:offset + numel].view_as(p))
            offset += numel

    def learn(self, next_state):
        """
        Performs the TRPO update after collecting a batch of trajectories.

        Following the original TRPO algorithm, the update operates on a batch
        of multiple complete episodes to get lower-variance gradient estimates
        for the conjugate gradient solver.

        TRPO is fundamentally different from PPO and REINFORCE in how it
        updates the policy. Instead of gradient descent with a learning rate,
        TRPO:
            1. Computes the policy gradient g (gradient of the surrogate objective).
            2. Solves for the natural gradient direction: x = H⁻¹g using CG.
            3. Computes the step size from the trust region: α = sqrt(2·δ / xᵀHx).
            4. Uses backtracking line search to find the largest step that:
               - Improves the surrogate objective
               - Keeps KL(π_old ∥ π_new) ≤ δ
            5. Updates the value network separately via standard gradient descent.

        Args:
            next_state (np.ndarray): The state after the last stored step,
                used for bootstrapping the GAE computation. For complete
                episodes (done=True), the done flag zeros out this bootstrap.

        Returns:
            float: The surrogate loss value for this update.
        """
        if len(self.buffer) == 0:
            return 0.0

        # --- 1. Compute next state value for GAE bootstrap ---
        # If the episode ended, the environment already returned done=True and
        # next_state is the terminal observation. We still compute V(next_state)
        # here, but the done flag in compute_gae will zero it out for terminal steps.
        next_state_t = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            next_value = self.value_net(next_state_t).item()

        # --- 2. Compute GAE advantages and returns ---
        # δₜ = rₜ + γ·V(sₜ₊₁)·(1 − doneₜ) − V(sₜ)
        # Aₜ = Σ_{l=0}^{T−t} (γ·λ)ˡ · δₜ₊ₗ
        # Rₜ = Aₜ + V(sₜ)
        self.buffer.compute_gae(next_value, self.gamma, self.gae_lambda)

        # --- 3. Get all data from buffer ---
        data = self.buffer.get_all(self.device)
        states = data['states']
        actions_unbounded = data['actions_unbounded']
        old_log_probs = data['old_log_probs']
        advantages = data['advantages']
        returns = data['returns']

        # --- 4–5. Snapshot old distribution and compute policy gradient ---
        # Single forward pass: π(a|s) = N(μ(s), σ(s))
        # - old_mu, old_sigma: detached snapshots for KL computation in the line search
        # - mu, sigma: gradient-tracked for computing the policy gradient g
        mu, sigma = self.policy_net(states)
        old_mu = mu.detach()
        old_sigma = sigma.detach()

        # L(θ) = −E[r(θ) · Aₜ]   where r(θ) = π_new(a|s) / π_old(a|s)
        new_log_probs = self.compute_log_probs(mu, sigma, actions_unbounded)
        surrogate_loss = self.compute_surrogate_loss(
            new_log_probs, old_log_probs, advantages
        )

        # g = −∇_θ L(θ) = ∇_θ E[r(θ) · Aₜ]
        policy_params = list(self.policy_net.parameters())
        grads = torch.autograd.grad(surrogate_loss, policy_params)
        # Negate because we computed the loss (negative objective) but CG needs
        # the gradient of the objective (not the loss).
        g = torch.cat([grad.contiguous().view(-1) for grad in grads])
        g = -g  # gradient of objective = -gradient of loss

        # --- 6. Conjugate gradient: solve x = H⁻¹g ---
        # Instead of computing the natural gradient directly (which requires
        # inverting the Fisher matrix H), CG iteratively approximates x = H⁻¹g
        # using only Fisher-vector products Hv.
        step_dir = self.conjugate_gradient(states, g, old_mu, old_sigma)

        # --- 7. Compute step size from trust region constraint ---
        # α = sqrt(2·δ / (xᵀHx))
        # This is the maximum step that satisfies KL(π_old ∥ π_new) ≤ δ
        # under the quadratic approximation of KL.
        Hs = self.fisher_vector_product(states, step_dir, old_mu, old_sigma)
        sHs = step_dir.dot(Hs)

        # Safeguard against negative or zero sHs (numerical issues)
        if sHs <= 0:
            sHs = torch.tensor(1e-8, device=self.device)

        max_step_size = torch.sqrt(2.0 * self.max_kl / (sHs + 1e-8))

        # --- 8. Backtracking line search ---
        # Try θ_new ← θ_old + α·decayⁱ·x until both:
        #   (a) L(θ_new) < L(θ_old)     and     (b) KL(π_old ∥ π_new) ≤ δ
        final_loss = self.line_search(
            step_dir, max_step_size, states, actions_unbounded,
            old_log_probs, advantages, old_mu, old_sigma
        )

        # --- 9. Update value network ---
        # The value network is updated separately using standard gradient descent.
        # Single MSE gradient step: L_V = E[(V(s) − Rₜ)²]
        values = self.value_net(states).squeeze(-1)
        value_loss = F.mse_loss(values, returns)

        self.value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.grad_clip_norm)
        self.value_optimizer.step()

        # --- 10. Clear buffer (on-policy requirement) ---
        self.buffer.clear()

        return final_loss

    def save_model(self, filepath):
        """
        Saves a training checkpoint to file.

        Stores both networks and the value optimizer so training can
        be resumed with the exact same state. Note: TRPO has no policy
        optimizer to save since it computes steps via conjugate gradient.
        """
        checkpoint = {
            'policy_network': self.policy_net.state_dict(),
            'value_network': self.value_net.state_dict(),
            'value_optimizer': self.value_optimizer.state_dict(),
        }
        torch.save(checkpoint, filepath)

    def load_model(self, filepath):
        """
        Loads a training checkpoint from file.

        Args:
            filepath (str): Path to the saved checkpoint file.
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        self.policy_net.load_state_dict(checkpoint['policy_network'])
        self.value_net.load_state_dict(checkpoint['value_network'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])

        self.policy_net.train()
        self.value_net.train()
