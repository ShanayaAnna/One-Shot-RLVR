"""
RLVR Training for Congestion Control

Implements meta-training and few-shot adaptation for congestion control
using the RLVR (Reinforcement Learning with Value Refinement) approach.

Key components:
1. Meta-training across diverse network scenarios
2. Value function refinement for few-shot adaptation
3. Policy adaptation to new network conditions
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional
from collections import deque
import copy

from .network_env import CongestionControlEnv, CongestionControlMetaEnv
from .network_simulator import NetworkConfig, create_network_task_distribution


class PolicyNetwork(nn.Module):
    """
    Policy network for congestion control.

    Maps state observations to action probabilities.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass returns action logits"""
        return self.network(state)

    def get_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """Sample action from policy"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            logits = self.forward(state_tensor)
            probs = torch.softmax(logits, dim=-1)

            if deterministic:
                action = torch.argmax(probs, dim=-1).item()
            else:
                action = torch.multinomial(probs, 1).item()

            return action


class ValueNetwork(nn.Module):
    """
    Value network for state-value estimation.

    This is the key component for RLVR's value refinement.
    """

    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass returns state value"""
        return self.network(state).squeeze(-1)


class ReplayBuffer:
    """Experience replay buffer for storing trajectories"""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Add transition to buffer"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        """Sample random batch"""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        states = np.array([x[0] for x in batch])
        actions = np.array([x[1] for x in batch])
        rewards = np.array([x[2] for x in batch])
        next_states = np.array([x[3] for x in batch])
        dones = np.array([x[4] for x in batch])

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class RLVRTrainer:
    """
    RLVR Trainer for Few-Shot Congestion Control.

    Implements:
    1. Meta-training with PPO across diverse network scenarios
    2. Value refinement for few-shot adaptation
    3. Evaluation on held-out tasks
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        lr_policy: float = 3e-4,
        lr_value: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        device: str = 'cpu',
    ):
        """
        Initialize RLVR trainer.

        Args:
            state_dim: State space dimension
            action_dim: Action space dimension
            hidden_dim: Hidden layer size
            lr_policy: Policy learning rate
            lr_value: Value function learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_epsilon: PPO clipping parameter
            device: torch device
        """
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon

        # Networks
        self.policy = PolicyNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.value = ValueNetwork(state_dim, hidden_dim).to(device)

        # Optimizers
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr_policy)
        self.value_optimizer = optim.Adam(self.value.parameters(), lr=lr_value)

        # For few-shot adaptation
        self.meta_value = None  # Will store copy for value refinement

    def collect_trajectory(
        self,
        env,
        num_steps: int = 1000,
        deterministic: bool = False
    ) -> Dict:
        """
        Collect trajectory from environment.

        Args:
            env: Environment to collect from
            num_steps: Number of steps to collect
            deterministic: Use deterministic policy

        Returns:
            Dictionary with trajectory data
        """
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        log_probs = []
        values = []

        state = env.reset()
        episode_reward = 0
        episode_rewards = []

        for step in range(num_steps):
            # Get action
            action = self.policy.get_action(state, deterministic=deterministic)

            # Get value estimate
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                value = self.value(state_tensor).item()

                # Also get log prob
                logits = self.policy(state_tensor)
                probs = torch.softmax(logits, dim=-1)
                log_prob = torch.log(probs[0, action] + 1e-8).item()

            # Step environment
            next_state, reward, done, info = env.step(action)

            # Store transition
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)
            log_probs.append(log_prob)
            values.append(value)

            episode_reward += reward
            state = next_state

            if done:
                episode_rewards.append(episode_reward)
                episode_reward = 0
                state = env.reset()

        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards),
            'next_states': np.array(next_states),
            'dones': np.array(dones),
            'log_probs': np.array(log_probs),
            'values': np.array(values),
            'episode_rewards': episode_rewards,
        }

    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_values: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE).

        Args:
            rewards: Array of rewards
            values: Array of value estimates
            dones: Array of done flags
            next_values: Array of next state values

        Returns:
            advantages: GAE advantages
            returns: Target returns for value function
        """
        advantages = np.zeros_like(rewards)
        gae = 0

        for t in reversed(range(len(rewards))):
            if dones[t]:
                delta = rewards[t] - values[t]
                gae = delta
            else:
                delta = rewards[t] + self.gamma * next_values[t] - values[t]
                gae = delta + self.gamma * self.gae_lambda * gae

            advantages[t] = gae

        returns = advantages + values
        return advantages, returns

    def update_ppo(
        self,
        trajectory: Dict,
        num_epochs: int = 10,
        batch_size: int = 64
    ) -> Dict:
        """
        Update policy and value function using PPO.

        Args:
            trajectory: Collected trajectory data
            num_epochs: Number of update epochs
            batch_size: Batch size for updates

        Returns:
            Dictionary with training metrics
        """
        states = torch.FloatTensor(trajectory['states']).to(self.device)
        actions = torch.LongTensor(trajectory['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(trajectory['log_probs']).to(self.device)

        # Compute advantages
        with torch.no_grad():
            next_states = torch.FloatTensor(trajectory['next_states']).to(self.device)
            next_values = self.value(next_states).cpu().numpy()

        advantages, returns = self.compute_gae(
            trajectory['rewards'],
            trajectory['values'],
            trajectory['dones'],
            next_values
        )

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        # PPO update
        policy_losses = []
        value_losses = []

        for epoch in range(num_epochs):
            # Shuffle data
            indices = np.random.permutation(len(states))

            for start in range(0, len(states), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # Policy loss
                logits = self.policy(batch_states)
                probs = torch.softmax(logits, dim=-1)
                log_probs = torch.log(probs.gather(1, batch_actions.unsqueeze(1)).squeeze(1) + 1e-8)

                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                values = self.value(batch_states)
                value_loss = nn.MSELoss()(values, batch_returns)

                # Update policy
                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.policy_optimizer.step()

                # Update value
                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value.parameters(), 0.5)
                self.value_optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())

        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
        }

    def meta_train(
        self,
        meta_env: CongestionControlMetaEnv,
        num_iterations: int = 1000,
        steps_per_iter: int = 2048,
        num_ppo_epochs: int = 10,
        eval_interval: int = 10,
    ) -> List[Dict]:
        """
        Meta-train policy across diverse network scenarios.

        Args:
            meta_env: Meta-environment with multiple tasks
            num_iterations: Number of meta-training iterations
            steps_per_iter: Steps per iteration
            num_ppo_epochs: PPO epochs per update
            eval_interval: Evaluate every N iterations

        Returns:
            List of training logs
        """
        logs = []

        for iteration in range(num_iterations):
            # Sample random task
            task_idx = meta_env.sample_task()
            meta_env.set_task(task_idx)

            # Collect trajectory
            trajectory = self.collect_trajectory(meta_env, num_steps=steps_per_iter)

            # Update policy
            update_info = self.update_ppo(trajectory, num_epochs=num_ppo_epochs)

            # Log results
            log = {
                'iteration': iteration,
                'task_idx': task_idx,
                'avg_episode_reward': np.mean(trajectory['episode_rewards']) if trajectory['episode_rewards'] else 0,
                'num_episodes': len(trajectory['episode_rewards']),
                **update_info,
            }
            logs.append(log)

            if iteration % 10 == 0:
                print(f"Iteration {iteration}/{num_iterations}: "
                      f"Task {task_idx}, "
                      f"Avg Reward: {log['avg_episode_reward']:.2f}, "
                      f"Policy Loss: {log['policy_loss']:.4f}, "
                      f"Value Loss: {log['value_loss']:.4f}")

        return logs

    def refine_value_function(
        self,
        trajectory: Dict,
        num_refinement_steps: int = 100,
        lr: float = 1e-3
    ) -> None:
        """
        Refine value function using few-shot trajectories (RLVR core).

        This is the key step for few-shot adaptation:
        - Keep policy fixed
        - Update value function on few trajectories from new task
        - This allows quick adaptation to new network conditions

        Args:
            trajectory: Few-shot trajectories from new task
            num_refinement_steps: Number of gradient steps
            lr: Learning rate for refinement
        """
        # Create temporary optimizer for refinement
        refinement_optimizer = optim.Adam(self.value.parameters(), lr=lr)

        # Prepare data
        states = torch.FloatTensor(trajectory['states']).to(self.device)
        next_states = torch.FloatTensor(trajectory['next_states']).to(self.device)

        with torch.no_grad():
            next_values = self.value(next_states).cpu().numpy()

        _, returns = self.compute_gae(
            trajectory['rewards'],
            trajectory['values'],
            trajectory['dones'],
            next_values
        )

        returns = torch.FloatTensor(returns).to(self.device)

        # Refinement loop
        for step in range(num_refinement_steps):
            values = self.value(states)
            loss = nn.MSELoss()(values, returns)

            refinement_optimizer.zero_grad()
            loss.backward()
            refinement_optimizer.step()

            if step % 20 == 0:
                print(f"  Refinement step {step}: Value loss = {loss.item():.4f}")

    def few_shot_adapt(
        self,
        env,
        num_episodes: int = 10,
        num_refinement_steps: int = 100
    ) -> None:
        """
        Perform few-shot adaptation to new network environment.

        This implements the RLVR few-shot adaptation protocol:
        1. Collect K episodes from new environment (exploration)
        2. Refine value function on these trajectories
        3. Policy is kept fixed (generalization from meta-training)

        Args:
            env: New environment to adapt to
            num_episodes: Number of exploration episodes (K-shot)
            num_refinement_steps: Value refinement steps
        """
        print(f"\nFew-shot adaptation with {num_episodes} episodes...")

        # Collect few-shot trajectories
        steps_per_episode = env.episode_length
        trajectory = self.collect_trajectory(
            env,
            num_steps=num_episodes * steps_per_episode,
            deterministic=False
        )

        print(f"Collected {len(trajectory['episode_rewards'])} episodes")
        print(f"Average reward: {np.mean(trajectory['episode_rewards']):.2f}")

        # Refine value function
        print("Refining value function...")
        self.refine_value_function(trajectory, num_refinement_steps=num_refinement_steps)

        print("Few-shot adaptation complete!")

    def evaluate(
        self,
        env,
        num_episodes: int = 10,
        deterministic: bool = True
    ) -> Dict:
        """
        Evaluate policy on environment.

        Args:
            env: Environment to evaluate on
            num_episodes: Number of evaluation episodes
            deterministic: Use deterministic policy

        Returns:
            Dictionary with evaluation metrics
        """
        episode_rewards = []
        episode_throughputs = []
        episode_rtts = []
        episode_losses = []

        for episode in range(num_episodes):
            state = env.reset()
            episode_reward = 0
            throughputs = []
            rtts = []
            losses = []

            done = False
            while not done:
                action = self.policy.get_action(state, deterministic=deterministic)
                state, reward, done, info = env.step(action)

                episode_reward += reward
                metrics = info['metrics']
                throughputs.append(metrics['throughput'])
                rtts.append(metrics['rtt'])
                losses.append(metrics['loss_rate'])

            episode_rewards.append(episode_reward)
            episode_throughputs.append(np.mean(throughputs))
            episode_rtts.append(np.mean(rtts))
            episode_losses.append(np.mean(losses))

        return {
            'avg_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'avg_throughput': np.mean(episode_throughputs),
            'avg_rtt': np.mean(episode_rtts),
            'avg_loss': np.mean(episode_losses),
        }

    def save(self, path: str) -> None:
        """Save model checkpoint"""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'value_state_dict': self.value.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'value_optimizer_state_dict': self.value_optimizer.state_dict(),
        }, path)
        print(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.value.load_state_dict(checkpoint['value_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer_state_dict'])
        print(f"Model loaded from {path}")


if __name__ == '__main__':
    print("Testing RLVR Trainer...")

    # Create task distribution
    train_tasks = create_network_task_distribution(num_tasks=10, seed=42)
    test_tasks = create_network_task_distribution(num_tasks=3, seed=100)

    # Create meta-environment
    meta_env = CongestionControlMetaEnv(
        task_configs=train_tasks,
        episode_length=100,
    )

    # Initialize trainer
    state_dim = meta_env.observation_space.shape[0]
    action_dim = meta_env.action_space.n

    trainer = RLVRTrainer(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=64,
    )

    # Meta-train (short test)
    print("\nMeta-training...")
    logs = trainer.meta_train(
        meta_env,
        num_iterations=50,
        steps_per_iter=512,
        num_ppo_epochs=5,
    )

    # Test few-shot adaptation
    print("\n" + "="*60)
    print("Testing few-shot adaptation on new task...")
    test_env = CongestionControlEnv(
        network_config=test_tasks[0],
        episode_length=100,
    )

    # Evaluate before adaptation
    print("\nBefore adaptation:")
    results_before = trainer.evaluate(test_env, num_episodes=5)
    print(f"  Avg Reward: {results_before['avg_reward']:.2f}")
    print(f"  Avg Throughput: {results_before['avg_throughput']:.2f} Mbps")
    print(f"  Avg RTT: {results_before['avg_rtt']:.2f} ms")

    # Few-shot adaptation
    trainer.few_shot_adapt(test_env, num_episodes=5, num_refinement_steps=50)

    # Evaluate after adaptation
    print("\nAfter adaptation:")
    results_after = trainer.evaluate(test_env, num_episodes=5)
    print(f"  Avg Reward: {results_after['avg_reward']:.2f}")
    print(f"  Avg Throughput: {results_after['avg_throughput']:.2f} Mbps")
    print(f"  Avg RTT: {results_after['avg_rtt']:.2f} ms")

    print(f"\nImprovement: {results_after['avg_reward'] - results_before['avg_reward']:.2f}")
