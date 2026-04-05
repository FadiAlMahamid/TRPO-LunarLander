import torch
import numpy as np
import os

from pg_agent import TRPOAgent
from environment import create_env
from utils import load_config, plot_results, deploy, log_progress, save_checkpoint


# ===================================================================
# --- The Training Function ---
# ===================================================================
def train(env, agent, num_episodes, batch_size, start_episode,
          all_rewards, all_losses,
          print_every, moving_avg_window, target_reward,
          checkpoint_every, model_filepath, history_filepath, plot_filepath):
    """
    Executes the main training loop for TRPO with batched updates.

    Following the original TRPO algorithm, multiple complete episodes are
    collected until a minimum number of timesteps (batch_size) is reached.
    A single trust region policy update is then performed on the full batch.
    This gives lower-variance gradient estimates for the conjugate gradient
    solver compared to updating after every episode.

    Args:
        env (gym.Env): The training environment.
        agent (TRPOAgent): The TRPO agent.
        num_episodes (int): Total number of episodes to train for.
        batch_size (int): Minimum number of timesteps to collect before
            each policy update. Complete episodes are collected until this
            threshold is reached.
        start_episode (int): Episode to start from (for resuming).
        all_rewards (list): List to accumulate reward history.
        all_losses (list): List to accumulate loss history.
        print_every (int): Frequency (in episodes) to log progress.
        moving_avg_window (int): Window size for reward averaging.
        target_reward (float): Average reward threshold for early stopping.
        checkpoint_every (int): Frequency (in episodes) to save a checkpoint. 0 to disable.
        model_filepath (str): Path to save model weights.
        history_filepath (str): Path to save training history.
        plot_filepath (str): Path to save the training plot.

    Returns:
        tuple: (all_rewards, all_losses)
    """
    print(f"Starting training from episode {start_episode}...")

    last_print_episode = start_episode
    last_checkpoint_episode = start_episode
    episode = start_episode
    should_stop = False

    while episode < num_episodes and not should_stop:
        # --- Collection Phase ---
        # Collect complete episodes until we have at least batch_size timesteps.
        # This gives the CG solver a lower-variance gradient estimate than
        # a single episode would provide.
        while len(agent.buffer) < batch_size and episode < num_episodes:
            state, _ = env.reset()
            episode_reward = 0.0
            done = False

            # Run one complete episode
            while not done:
                action, log_prob, value, action_unbounded = agent.choose_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                # Store `terminated` (not `done`) so GAE bootstraps through truncations.
                # Truncation means the time limit was hit, not a true terminal state,
                # so V(sₜ₊₁) should still contribute to the advantage estimate.
                agent.store_step(state, action_unbounded, log_prob, reward, terminated, value)
                state = next_state
                episode_reward += reward

            all_rewards.append(episode_reward)
            episode += 1

            # --- Periodic Logging ---
            if episode - last_print_episode >= print_every:
                last_print_episode = episode
                should_stop = log_progress(episode - 1, num_episodes, all_rewards,
                                           moving_avg_window, target_reward)
                if should_stop:
                    break

        # --- Learning Phase ---
        # Perform one trust region update on the full batch.
        # next_state is passed for GAE bootstrapping of the final episode,
        # though its value is zeroed out by the done flag for terminal episodes.
        loss = agent.learn(next_state)

        # Record the same loss for each episode in this batch (for plotting)
        episodes_in_batch = len(all_rewards) - len(all_losses)
        for _ in range(episodes_in_batch):
            all_losses.append(loss)

        # --- Periodic Checkpoint ---
        if checkpoint_every > 0 and episode - last_checkpoint_episode >= checkpoint_every:
            last_checkpoint_episode = episode
            save_checkpoint(episode - 1, agent, all_rewards, all_losses,
                            model_filepath, history_filepath, plot_filepath,
                            moving_avg_window, target_reward)

    print("Training finished.")
    return all_rewards, all_losses


# ===================================================================
# --- Main Execution ---
# ===================================================================
def main():
    """
    Entry point for the TRPO LunarLanderContinuous-v3 training script.

    Supports three execution modes (set in config.yaml):
        - "new":    Train from scratch.
        - "resume": Load a checkpoint and continue training.
        - "deploy": Load a trained model and visualize the agent.
    """
    print("--- Starting TRPO on LunarLanderContinuous-v3 ---")

    # --- 1. Load Configuration ---
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(os.path.join(SCRIPT_DIR, "config.yaml"))

    # Environment
    env_name = cfg["environment"]["name"]
    seed = cfg["seed"]

    # Training
    train_cfg = cfg["training"]
    mode = train_cfg["mode"]
    num_episodes = train_cfg["num_episodes"]
    target_reward = train_cfg["target_reward"]
    print_every = train_cfg["print_every"]
    checkpoint_every = train_cfg.get("checkpoint_every", 0)
    moving_avg_window = train_cfg["plot_window"]
    deploy_trials = train_cfg.get("deploy_trials", 5)

    # Agent
    batch_size = cfg["agent"]["batch_size"]
    agent_cfg = cfg["agent"]
    lr_value = agent_cfg["lr_value"]
    gamma = agent_cfg["gamma"]
    gae_lambda = agent_cfg["gae_lambda"]
    max_kl = agent_cfg["max_kl"]
    cg_iters = agent_cfg["cg_iters"]
    cg_damping = agent_cfg["cg_damping"]
    line_search_steps = agent_cfg["line_search_steps"]
    line_search_decay = agent_cfg["line_search_decay"]
    hidden_size = agent_cfg["hidden_size"]
    grad_clip_norm = agent_cfg["grad_clip_norm"]
    eps = agent_cfg["eps"]
    sigma_eps = agent_cfg["sigma_eps"]
    sigma_min = agent_cfg["sigma_min"]
    sigma_max = agent_cfg["sigma_max"]

    # Paths
    paths_cfg = cfg["paths"]
    folder_name = paths_cfg["folder_name"]
    results_dir = os.path.join(SCRIPT_DIR, paths_cfg["results_dir"], folder_name)
    model_filepath = os.path.join(results_dir, paths_cfg["model_filename"])
    history_filepath = os.path.join(results_dir, paths_cfg["history_filename"])
    plot_filepath = os.path.join(results_dir, paths_cfg["plot_filename"])

    # --- 2. Set Seed for Reproducibility ---
    np.random.seed(seed)
    torch.manual_seed(seed)

    # --- 3. Set Device ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # --- 4. Save Location Setup ---
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    # --- 5. Initialization ---
    env, state_size, action_size = create_env(env_name)

    agent = TRPOAgent(
        state_size=state_size,
        action_size=action_size,
        lr_value=lr_value,
        gamma=gamma,
        device=device,
        hidden_size=hidden_size,
        grad_clip_norm=grad_clip_norm,
        eps=eps,
        sigma_eps=sigma_eps,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        max_kl=max_kl,
        gae_lambda=gae_lambda,
        cg_iters=cg_iters,
        cg_damping=cg_damping,
        line_search_steps=line_search_steps,
        line_search_decay=line_search_decay,
    )

    # --- 6. Run ---
    episode_rewards = []
    episode_losses = []

    if mode == 'new':
        try:
            episode_rewards, episode_losses = train(
                env=env,
                agent=agent,
                num_episodes=num_episodes,
                batch_size=batch_size,
                start_episode=0,
                all_rewards=episode_rewards,
                all_losses=episode_losses,
                print_every=print_every,
                moving_avg_window=moving_avg_window,
                target_reward=target_reward,
                checkpoint_every=checkpoint_every,
                model_filepath=model_filepath,
                history_filepath=history_filepath,
                plot_filepath=plot_filepath,
            )
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            print(f"Saving model and history to {results_dir}...")
            agent.save_model(model_filepath)
            np.savez(
                history_filepath,
                rewards=np.array(episode_rewards, dtype=np.float32),
                losses=np.array(episode_losses, dtype=np.float32),
            )
            plot_results(episode_rewards, episode_losses, save_path=plot_filepath,
                         moving_avg_window=moving_avg_window, target_reward=target_reward)

    elif mode == 'resume':
        start_episode = 0
        if os.path.exists(model_filepath):
            print(f"Loading model from {model_filepath}...")
            agent.load_model(model_filepath)
            if os.path.exists(history_filepath):
                print(f"Loading history from {history_filepath}...")
                with np.load(history_filepath) as data:
                    episode_rewards = data['rewards'].tolist()
                    episode_losses = data['losses'].tolist()
                start_episode = len(episode_rewards)
                print(f"Resuming from Episode {start_episode}")
            else:
                print("Warning: Model found but no history file.")
        else:
            print(f"No model found at {model_filepath}. Starting from scratch.")

        try:
            episode_rewards, episode_losses = train(
                env=env,
                agent=agent,
                num_episodes=num_episodes,
                batch_size=batch_size,
                start_episode=start_episode,
                all_rewards=episode_rewards,
                all_losses=episode_losses,
                print_every=print_every,
                moving_avg_window=moving_avg_window,
                target_reward=target_reward,
                checkpoint_every=checkpoint_every,
                model_filepath=model_filepath,
                history_filepath=history_filepath,
                plot_filepath=plot_filepath,
            )
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            print(f"Saving model and history to {results_dir}...")
            agent.save_model(model_filepath)
            np.savez(
                history_filepath,
                rewards=np.array(episode_rewards, dtype=np.float32),
                losses=np.array(episode_losses, dtype=np.float32),
            )
            plot_results(episode_rewards, episode_losses, save_path=plot_filepath,
                         moving_avg_window=moving_avg_window, target_reward=target_reward)

    else:  # deploy
        if os.path.exists(model_filepath):
            print(f"Loading model from {model_filepath}...")
            agent.load_model(model_filepath)
            deploy(env_name, agent, num_trials=deploy_trials)
        else:
            print(f"No model found at {model_filepath}. Cannot deploy.")

    env.close()
    print("\n--- Program Finished ---")

if __name__ == "__main__":
    main()
