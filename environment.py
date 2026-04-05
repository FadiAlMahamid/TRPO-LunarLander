import gymnasium as gym


# ===================================================================
# --- Helper Function: create_env ---
# ===================================================================
def create_env(env_name, render_mode=None):
    """
    Creates a Gymnasium environment and returns its dimensions.

    Args:
        env_name (str): The Gymnasium environment ID (e.g., "LunarLanderContinuous-v3").
        render_mode (str, optional): Rendering mode ("human", "rgb_array", etc.).

    Returns:
        tuple: (env, state_size, action_size)
            - env: The Gymnasium environment.
            - state_size (int): Dimension of the observation space.
            - action_size (int): Dimension of the action space.
    """
    env = gym.make(env_name, render_mode=render_mode)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.shape[0]
    return env, state_size, action_size
