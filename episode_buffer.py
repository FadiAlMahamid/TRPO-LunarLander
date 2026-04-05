import torch
import numpy as np


# ===================================================================
# --- The Episode Buffer (On-Policy Trajectory Storage for TRPO) ---
# ===================================================================
class EpisodeBuffer:
    """
    Temporary storage for one or more episodes of trajectory data,
    used by TRPO to compute GAE advantages and retrieve full-batch data.

    Unlike REINFORCE's EpisodeBuffer (which stores only states, log_probs,
    and rewards), TRPO needs additional data for its trust region update:
        - actions_unbounded: raw pre-tanh actions, needed to recompute
          log_probs under the *updated* policy (the probability ratio rₜ).
        - log_probs: log π_old(aₜ | sₜ), the "old" policy probabilities
          used as the denominator of the importance sampling ratio.
        - values: V(sₜ) predictions from the critic at collection time.
        - dones: terminal flags for GAE bootstrapping.

    After collection, compute_gae() fills in advantages and returns.
    Then get_all() returns the full batch as tensors (TRPO uses full-batch
    updates, not mini-batches, since the conjugate gradient and line search
    operate on the entire dataset at once).

    The buffer is cleared after every learning update to satisfy the
    on-policy requirement: stale data cannot be reused once the policy
    has been updated.
    """
    def __init__(self):
        """Initializes empty trajectory storage."""
        self.states = []
        self.actions_unbounded = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

        # Filled by compute_gae()
        self.advantages = None
        self.returns = None

    def store(self, state, action_unbounded, log_prob, reward, done, value):
        """
        Stores data from a single time step.

        Args:
            state (np.ndarray): The observation vector at time t.
            action_unbounded (np.ndarray): The raw pre-tanh action sampled from
                N(μ, σ). Stored so TRPO can re-evaluate log_prob under the
                updated policy during the surrogate loss computation.
            log_prob (float): log π_old(aₜ | sₜ), detached from the graph.
                This is the "old" log probability used in the importance ratio.
            reward (float): The immediate reward received after taking action aₜ.
            done (bool): Whether the episode terminated or was truncated at this step.
            value (float): V(sₜ) predicted by the critic at collection time.
        """
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions_unbounded.append(np.asarray(action_unbounded, dtype=np.float32))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.values.append(float(value))

    def compute_gae(self, next_value, gamma, gae_lambda):
        """
        Computes Generalized Advantage Estimation (GAE) for all stored steps.

        GAE smoothly interpolates between high-bias/low-variance (λ=0,
        equivalent to TD(0) advantage) and low-bias/high-variance (λ=1,
        equivalent to Monte Carlo advantage):

            Aₜ = Σ_{l=0}^{T−t} (γ·λ)ˡ · δₜ₊ₗ

        where δₜ = rₜ + γ·V(sₜ₊₁)·(1 − doneₜ) − V(sₜ)
        is the TD residual at step t.

        Also computes returns: Rₜ = Aₜ + V(sₜ), used as the target for
        the value function loss.

        Args:
            next_value (float): V(s_T₊₁) — the value of the state after the
                last stored step, used for bootstrapping. Does not need to be
                zeroed for terminal states — the done flag in the GAE loop
                already handles that.
            gamma (float): Discount factor γ for future rewards.
            gae_lambda (float): GAE smoothing parameter λ (0 = TD(0), 1 = MC).

        Side Effects:
            Sets self.advantages and self.returns as numpy arrays of shape (T,).
        """
        T = len(self.rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0

        # Walk backwards from the last step to the first.
        # At each step, accumulate the discounted TD residual.
        for t in reversed(range(T)):
            # If this step is terminal, the next state has no future value.
            if t == T - 1:
                next_val = next_value
            else:
                next_val = self.values[t + 1]

            # TD residual: δₜ = rₜ + γ·V(sₜ₊₁)·(1 − doneₜ) − V(sₜ)
            # The (1 − done) mask zeroes out the bootstrap when the episode ended.
            delta = self.rewards[t] + gamma * next_val * (1.0 - self.dones[t]) - self.values[t]

            # GAE accumulation: Aₜ = δₜ + γ·λ·(1 − doneₜ)·Aₜ₊₁
            gae = delta + gamma * gae_lambda * (1.0 - self.dones[t]) * gae
            advantages[t] = gae

        # Returns = advantages + values (used as value function target)
        values_arr = np.array(self.values, dtype=np.float32)
        self.advantages = advantages
        self.returns = advantages + values_arr

    def get_all(self, device):
        """
        Returns all stored trajectory data as tensors on the specified device.

        TRPO uses full-batch updates (not mini-batches) because the conjugate
        gradient algorithm and line search operate on the entire collected
        dataset. This method converts all stored data into tensors and
        normalizes advantages for training stability.

        Args:
            device (torch.device): Device to place tensors on.

        Returns:
            dict: A dictionary with keys:
                - 'states':             (T, state_size) float tensor
                - 'actions_unbounded':  (T, action_size) float tensor
                - 'old_log_probs':      (T,) float tensor
                - 'advantages':         (T,) float tensor (normalized)
                - 'returns':            (T,) float tensor
        """
        # Convert all stored data to tensors
        states_t = torch.tensor(np.stack(self.states), dtype=torch.float32).to(device)
        actions_t = torch.tensor(np.stack(self.actions_unbounded), dtype=torch.float32).to(device)
        old_log_probs_t = torch.tensor(self.log_probs, dtype=torch.float32).to(device)
        advantages_t = torch.tensor(self.advantages, dtype=torch.float32).to(device)
        returns_t = torch.tensor(self.returns, dtype=torch.float32).to(device)

        # Normalize advantages across the entire buffer for training stability.
        # This is NOT part of the TRPO algorithm — it's a practical trick that
        # keeps gradient magnitudes consistent.
        adv_std = advantages_t.std()
        if adv_std > 0:
            advantages_t = (advantages_t - advantages_t.mean()) / (adv_std + 1e-8)

        return {
            'states': states_t,
            'actions_unbounded': actions_t,
            'old_log_probs': old_log_probs_t,
            'advantages': advantages_t,
            'returns': returns_t,
        }

    def clear(self):
        """
        Discards all stored data. Must be called after each learning update
        to satisfy the on-policy requirement: stale data cannot be reused.
        """
        self.states.clear()
        self.actions_unbounded.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()
        self.advantages = None
        self.returns = None

    def __len__(self):
        """Returns the number of transitions stored in the buffer."""
        return len(self.rewards)
