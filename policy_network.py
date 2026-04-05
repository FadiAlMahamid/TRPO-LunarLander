import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ===================================================================
# --- The Policy Network (Continuous Action) ---
# ===================================================================
class PolicyNetwork(nn.Module):
    """
    Policy network for continuous action spaces using a Gaussian distribution.

    Maps a state vector to the parameters (mean μ, std σ) of a Gaussian
    distribution over actions. The agent samples actions from this distribution
    during training and uses the mean directly during deployment.

    For bounded action spaces like LunarLanderContinuous [−1, 1], the mean
    is squashed through tanh in choose_action after sampling. The standard
    deviation is kept positive via softplus.

    Architecture:
        Input (state_size) → FC → ReLU → FC → ReLU → [μ_head, σ_head]

    The μ and σ heads share the same hidden layers but have separate
    output layers, allowing them to specialize.
    """
    def __init__(self, state_size, action_size, hidden_size=128,
                 sigma_eps=1e-5, sigma_min=0.001, sigma_max=5.0):
        """
        Initializes the policy network.

        Args:
            state_size (int): Dimension of the input state vector.
            action_size (int): Dimension of the continuous action vector.
            hidden_size (int): Number of neurons in hidden layers.
            sigma_eps (float): Numerical stability floor added to softplus output (ε).
            sigma_min (float): Lower clamp bound for σ output.
            sigma_max (float): Upper clamp bound for σ output.
        """
        super(PolicyNetwork, self).__init__()
        self.sigma_eps = sigma_eps
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        # Shared hidden layers (torso)
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

        # Separate output heads for μ (mean) and σ (standard deviation)
        self.mu_head = nn.Linear(hidden_size, action_size)
        self.sigma_head = nn.Linear(hidden_size, action_size)

        self._init_weights()

    def _init_weights(self):
        """
        Applies careful weight initialization for RL stability.

        - Hidden layers: orthogonal init with gain sqrt(2) (standard for ReLU).
        - μ head: small gain (0.01) so initial actions are near zero torque,
          preventing wild random swings at the start of training.
        - σ head: bias set to 0.5, so softplus(0.5) ~ 0.97, giving
          roughly unit initial exploration noise.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.constant_(m.bias, 0.0)

        # Small initial mean outputs (start near zero torque)
        nn.init.orthogonal_(self.mu_head.weight, gain=0.01)
        nn.init.constant_(self.mu_head.bias, 0.0)

        # Initial σ ~ 1.0 for broad exploration
        nn.init.constant_(self.sigma_head.weight, 0.0)
        nn.init.constant_(self.sigma_head.bias, 0.5)  # softplus(0.5) ~ 0.97

    def forward(self, x):
        """
        Forward pass: state → (μ, σ) for the Gaussian policy.

        Args:
            x (torch.Tensor): Batch of state vectors, shape (batch, state_size).

        Returns:
            tuple: (mu, sigma)
                - μ (torch.Tensor): Raw unbounded mean actions, shape (batch, action_size).
                  Tanh squashing and action_bound scaling are applied in choose_action
                  after sampling, as part of the change-of-variables transformation.
                - σ (torch.Tensor): Standard deviations, shape (batch, action_size),
                  strictly positive via softplus + clamping.
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        # Raw (unbounded) mean — tanh squashing is applied in choose_action after sampling,
        # as part of the change-of-variables transformation.
        mu = self.mu_head(x)

        # Standard deviation must be strictly positive.
        # softplus is a smooth approximation of ReLU that never reaches zero.
        # Clamping prevents numerical issues (too small) and absurd exploration (too large).
        sigma = F.softplus(self.sigma_head(x)) + self.sigma_eps
        sigma = torch.clamp(sigma, self.sigma_min, self.sigma_max)

        return mu, sigma
