import yaml
import numpy as np
import matplotlib.pyplot as plt

from environment import create_env


# ===================================================================
# --- Helper Function: log_progress ---
# ===================================================================
def log_progress(episode, num_episodes, all_rewards, moving_avg_window, target_reward):
    """
    Logs training progress and checks for early stopping.

    Args:
        episode (int): Current episode index (0-based).
        num_episodes (int): Total number of episodes.
        all_rewards (list): Accumulated episode rewards.
        moving_avg_window (int): Window size for reward averaging.
        target_reward (float): Average reward threshold for early stopping.

    Returns:
        bool: True if the target reward has been reached (early stop).
    """
    avg_reward = np.mean(all_rewards[-moving_avg_window:]) if len(all_rewards) >= moving_avg_window \
        else np.mean(all_rewards)
    print(
        f"Episode {episode + 1:4d}/{num_episodes} | "
        f"Mode: TRPO | "
        f"Avg Reward (Last {moving_avg_window}): {avg_reward:.2f}"
    )

    if len(all_rewards) >= moving_avg_window and avg_reward >= target_reward:
        print(f"\nTarget reward of {target_reward} reached! Stopping training early.")
        return True

    return False


# ===================================================================
# --- Helper Function: save_checkpoint ---
# ===================================================================
def save_checkpoint(episode, agent, all_rewards, all_losses,
                    model_filepath, history_filepath, plot_filepath,
                    moving_avg_window, target_reward=200):
    """
    Saves model weights, training history, and a plot to disk.

    Args:
        episode (int): Current episode index (0-based).
        agent (TRPOAgent): The agent to save.
        all_rewards (list): Accumulated episode rewards.
        all_losses (list): Accumulated episode losses.
        model_filepath (str): Path to save model weights.
        history_filepath (str): Path to save training history.
        plot_filepath (str): Path to save the training plot.
        moving_avg_window (int): Window size for the plot moving average.
        target_reward (float): The solved threshold to display on the reward plot.
    """
    print(f"  [Checkpoint] Saving model at episode {episode + 1}...")
    agent.save_model(model_filepath)
    np.savez(history_filepath,
             rewards=np.array(all_rewards, dtype=np.float32),
             losses=np.array(all_losses, dtype=np.float32))
    plot_results(all_rewards, all_losses, save_path=plot_filepath,
                 moving_avg_window=moving_avg_window, target_reward=target_reward)


# ===================================================================
# --- Helper Function: load_config ---
# ===================================================================
def load_config(config_path="config.yaml"):
    """
    Loads configuration from a YAML file.

    Args:
        config_path (str): Path to the YAML configuration file.

    Returns:
        dict: The parsed configuration dictionary.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# ===================================================================
# --- Helper Function: plot_results ---
# ===================================================================
def plot_results(episode_rewards, episode_losses, save_path, moving_avg_window=50, target_reward=200):
    """
    Generates and saves a training progress plot showing rewards and losses.

    Args:
        episode_rewards (list): List of total rewards per episode.
        episode_losses (list): List of surrogate losses per episode.
        save_path (str): The full path where the plot will be saved.
        moving_avg_window (int): The window size for calculating moving averages.
        target_reward (float): The solved threshold to display on the reward plot.
    """
    print(f"\nPlotting results to {save_path}...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # --- Plot 1: Rewards ---
    rewards = np.array(episode_rewards, dtype=np.float32)
    ax1.scatter(np.arange(len(rewards)), rewards, s=1, alpha=0.15,
                color='steelblue', label='Per-Episode Reward')
    if len(rewards) >= moving_avg_window:
        moving_avg = np.convolve(rewards, np.ones(moving_avg_window) / moving_avg_window, mode='valid')
        ax1.plot(np.arange(moving_avg_window - 1, len(rewards)), moving_avg,
                 color='darkorange', linewidth=2, label=f'Moving Avg ({moving_avg_window})')

    ax1.axhline(y=target_reward, color='green', linestyle='--', linewidth=1, label=f'Solved threshold ({target_reward})')
    ax1.set_title("TRPO: Training Rewards (LunarLanderContinuous-v3)")
    ax1.set_ylabel("Total Reward")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')

    # --- Plot 2: Surrogate Loss ---
    losses = np.array(episode_losses, dtype=np.float32)
    if len(losses) > 0:
        ax2.scatter(np.arange(len(losses)), losses, s=1, alpha=0.15,
                    color='steelblue', label='Per-Episode Loss')
        if len(losses) >= moving_avg_window:
            loss_avg = np.convolve(losses, np.ones(moving_avg_window) / moving_avg_window, mode='valid')
            ax2.plot(np.arange(moving_avg_window - 1, len(losses)), loss_avg,
                     color='darkorange', linewidth=2, label=f'Moving Avg ({moving_avg_window})')

    ax2.set_title("TRPO: Surrogate Loss (LunarLanderContinuous-v3)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Surrogate Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    print("Plot saved successfully.")


# ===================================================================
# --- The Deployment / Visualization Function ---
# ===================================================================
def deploy(env_name, agent, num_trials=5):
    """
    Visualizes a trained agent controlling the lunar lander using
    Gymnasium's built-in renderer (render_mode="human").

    The agent uses a deterministic policy (mean of the Gaussian) for
    consistent, reliable behavior during evaluation.

    Args:
        env_name (str): The Gymnasium environment ID.
        agent: The trained TRPO agent.
        num_trials (int): Number of episodes to play for visualization.
    """
    print("\nDeploying TRPO Agent...")
    env, _, _ = create_env(env_name, render_mode="human")

    for trial in range(num_trials):
        state, _ = env.reset()
        terminal = False
        total_reward = 0.0
        step = 0

        print(f"--- Trial {trial + 1} ---")

        while not terminal:
            action, _, _, _ = agent.choose_action(state, deterministic=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            terminal = terminated or truncated
            state = next_state
            total_reward += reward
            step += 1

        print(f"Trial {trial + 1} finished | Steps: {step} | Return: {total_reward:.2f}")

    env.close()
    print("Deployment finished.")
