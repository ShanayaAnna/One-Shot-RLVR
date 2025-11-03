"""
Congestion Control Gym Environment

A gym-like RL environment for training congestion control agents
with support for few-shot adaptation via RLVR.
"""

import numpy as np
from typing import Dict, Tuple, Optional, Any
from collections import deque
import gym
from gym import spaces

from .network_simulator import NetworkSimulator, NetworkConfig


class CongestionControlEnv(gym.Env):
    """
    Gym-style environment for congestion control.

    State Space:
        - Current sending rate (cwnd)
        - RTT (Round-Trip Time)
        - Packet loss rate (recent window)
        - Throughput (achieved data rate)
        - RTT gradient (rate of change)
        - Queue occupancy estimate
        - Recent action history (last N actions)

    Action Space:
        Discrete actions representing multiplicative changes to sending rate:
        {0.5x, 0.75x, 0.9x, 1.0x (no change), 1.1x, 1.25x, 1.5x, 2.0x}

    Reward Function:
        Multi-objective reward balancing:
        reward = α * throughput - β * latency - γ * loss_rate - δ * variance_penalty

    The environment is designed to support meta-learning across diverse
    network conditions for few-shot RLVR adaptation.
    """

    # Action multipliers for discrete action space
    ACTION_MULTIPLIERS = np.array([0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0])

    def __init__(
        self,
        network_config: NetworkConfig,
        episode_length: int = 1000,
        dt: float = 0.01,
        action_history_len: int = 5,
        reward_weights: Optional[Dict[str, float]] = None,
        num_competing_flows: int = 0,
        seed: Optional[int] = None,
    ):
        """
        Initialize congestion control environment.

        Args:
            network_config: Network configuration (bandwidth, RTT, loss, etc.)
            episode_length: Number of steps per episode
            dt: Time step duration (seconds)
            action_history_len: Number of recent actions to include in state
            reward_weights: Weights for reward function components
                {throughput, latency, loss, variance}
            num_competing_flows: Number of competing flows
            seed: Random seed
        """
        super().__init__()

        self.network_config = network_config
        self.episode_length = episode_length
        self.dt = dt
        self.action_history_len = action_history_len
        self.num_competing_flows = num_competing_flows

        # Reward function weights (default from Aurora paper insights)
        self.reward_weights = reward_weights or {
            'throughput': 1.0,      # Maximize throughput
            'latency': 0.1,         # Minimize latency
            'loss': 10.0,           # Heavily penalize loss
            'variance': 0.05,       # Encourage stability
        }

        # Initialize simulator
        self.simulator = NetworkSimulator(
            config=network_config,
            num_competing_flows=num_competing_flows,
            seed=seed or 42
        )

        # State tracking
        self.cwnd = 10.0  # Initial congestion window
        self.action_history = deque(maxlen=action_history_len)
        self.cwnd_history = deque(maxlen=10)  # For variance calculation
        self.step_count = 0

        # Action space: discrete actions (indices into ACTION_MULTIPLIERS)
        self.action_space = spaces.Discrete(len(self.ACTION_MULTIPLIERS))

        # Observation space
        # [cwnd, rtt, loss_rate, throughput, rtt_gradient, queue_occupancy,
        #  action_history (action_history_len values)]
        obs_dim = 6 + action_history_len
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        self.seed(seed)

    def seed(self, seed: Optional[int] = None) -> list:
        """Set random seed"""
        if seed is not None:
            np.random.seed(seed)
            self.simulator.rng = np.random.default_rng(seed)
        return [seed]

    def reset(self) -> np.ndarray:
        """
        Reset environment to initial state.

        Returns:
            Initial observation
        """
        self.simulator.reset()
        self.cwnd = 10.0
        self.action_history.clear()
        self.cwnd_history.clear()
        self.step_count = 0

        # Initialize action history with neutral actions (index 3 = 1.0x)
        for _ in range(self.action_history_len):
            self.action_history.append(3)

        self.cwnd_history.append(self.cwnd)

        return self._get_observation()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one step in the environment.

        Args:
            action: Index into ACTION_MULTIPLIERS array

        Returns:
            observation: Current state
            reward: Reward for this step
            done: Whether episode is finished
            info: Additional information
        """
        # Apply action to cwnd
        action = int(action)
        multiplier = self.ACTION_MULTIPLIERS[action]
        new_cwnd = self.cwnd * multiplier

        # Clamp to valid range
        new_cwnd = np.clip(
            new_cwnd,
            self.network_config.min_cwnd,
            self.network_config.max_cwnd
        )

        # Simulate network with new cwnd
        metrics = self.simulator.step(new_cwnd, dt=self.dt)

        # Update state
        self.cwnd = new_cwnd
        self.action_history.append(action)
        self.cwnd_history.append(self.cwnd)
        self.step_count += 1

        # Calculate reward
        reward = self._calculate_reward(metrics)

        # Check if episode is done
        done = self.step_count >= self.episode_length

        # Prepare info
        info = {
            'metrics': metrics,
            'cwnd': self.cwnd,
            'action_multiplier': multiplier,
            'rtt_gradient': self.simulator.get_rtt_gradient(),
        }

        return self._get_observation(), reward, done, info

    def _get_observation(self) -> np.ndarray:
        """
        Construct state observation.

        State includes:
        - Current cwnd (normalized)
        - RTT (normalized)
        - Recent loss rate
        - Throughput (normalized)
        - RTT gradient
        - Queue occupancy
        - Action history
        """
        # Get latest metrics
        metrics = self.simulator.step(self.cwnd, dt=0.0)  # Zero-time query

        # Normalize values for neural network input
        norm_cwnd = self.cwnd / self.network_config.max_cwnd
        norm_rtt = metrics['rtt'] / (self.network_config.base_rtt_ms * 5)  # Assume max 5x inflation
        norm_throughput = metrics['throughput'] / self.network_config.bandwidth_mbps
        rtt_gradient = self.simulator.get_rtt_gradient() / 100.0  # Normalize gradient

        # Construct observation vector
        obs = [
            norm_cwnd,
            norm_rtt,
            metrics['loss_rate'],
            norm_throughput,
            rtt_gradient,
            metrics['queue_occupancy'],
        ]

        # Add action history (normalized to [-1, 1])
        for action_idx in self.action_history:
            # Map action index to normalized value
            # 0 (0.5x) -> -1, 3 (1.0x) -> 0, 7 (2.0x) -> 1
            norm_action = (action_idx - 3) / 4.0
            obs.append(norm_action)

        return np.array(obs, dtype=np.float32)

    def _calculate_reward(self, metrics: Dict[str, float]) -> float:
        """
        Calculate multi-objective reward.

        Reward = α * throughput - β * latency - γ * loss - δ * variance

        This balances:
        - High throughput (utilization)
        - Low latency (user experience)
        - Low packet loss (reliability)
        - Stability (avoid oscillations)

        Args:
            metrics: Network metrics from simulator

        Returns:
            Scalar reward value
        """
        # Extract components
        throughput = metrics['throughput']
        rtt = metrics['rtt']
        loss_rate = metrics['loss_rate']

        # Normalize throughput (0-1 range, where 1 = full link utilization)
        norm_throughput = throughput / self.network_config.bandwidth_mbps

        # Normalize latency penalty (penalize RTT inflation)
        base_rtt = self.network_config.base_rtt_ms
        rtt_inflation = max(0, (rtt - base_rtt) / base_rtt)

        # Calculate variance penalty (penalize oscillations in cwnd)
        variance_penalty = 0.0
        if len(self.cwnd_history) >= 3:
            cwnd_array = np.array(list(self.cwnd_history))
            variance_penalty = np.std(cwnd_array) / np.mean(cwnd_array)

        # Compute reward
        reward = (
            self.reward_weights['throughput'] * norm_throughput
            - self.reward_weights['latency'] * rtt_inflation
            - self.reward_weights['loss'] * loss_rate
            - self.reward_weights['variance'] * variance_penalty
        )

        return reward

    def render(self, mode: str = 'human') -> None:
        """Render environment state"""
        if mode == 'human':
            metrics = self.simulator.step(self.cwnd, dt=0.0)
            print(f"Step {self.step_count}/{self.episode_length}")
            print(f"  cwnd: {self.cwnd:.2f}")
            print(f"  RTT: {metrics['rtt']:.2f} ms")
            print(f"  Throughput: {metrics['throughput']:.2f} Mbps")
            print(f"  Loss: {metrics['loss_rate']:.4f}")
            print(f"  Queue: {metrics['queue_occupancy']:.3f}")

    def close(self) -> None:
        """Clean up environment"""
        pass

    def get_network_config(self) -> NetworkConfig:
        """Get current network configuration"""
        return self.network_config

    def set_network_config(self, config: NetworkConfig) -> None:
        """
        Change network configuration (for meta-learning).

        This allows switching between different network scenarios
        during training for meta-learning.
        """
        self.network_config = config
        self.simulator = NetworkSimulator(
            config=config,
            num_competing_flows=self.num_competing_flows,
            seed=self.simulator.rng.bit_generator.state['state']['state']
        )


class CongestionControlMetaEnv:
    """
    Meta-environment wrapper for training across multiple network scenarios.

    This wrapper samples different network configurations (tasks) from
    a distribution, enabling meta-learning for few-shot adaptation.
    """

    def __init__(
        self,
        task_configs: list,
        episode_length: int = 1000,
        dt: float = 0.01,
        action_history_len: int = 5,
        reward_weights: Optional[Dict[str, float]] = None,
        num_competing_flows: int = 0,
        seed: Optional[int] = None,
    ):
        """
        Initialize meta-environment.

        Args:
            task_configs: List of NetworkConfig objects representing
                         different network scenarios
            episode_length: Steps per episode
            dt: Time step duration
            action_history_len: Length of action history in state
            reward_weights: Reward function weights
            num_competing_flows: Number of competing flows
            seed: Random seed
        """
        self.task_configs = task_configs
        self.episode_length = episode_length
        self.dt = dt
        self.action_history_len = action_history_len
        self.reward_weights = reward_weights
        self.num_competing_flows = num_competing_flows
        self.seed_val = seed

        self.rng = np.random.default_rng(seed)

        # Current task
        self.current_task_idx = 0
        self.current_env = self._create_env(self.task_configs[0])

        # Spaces (same across all tasks)
        self.action_space = self.current_env.action_space
        self.observation_space = self.current_env.observation_space

    def _create_env(self, config: NetworkConfig) -> CongestionControlEnv:
        """Create environment with given config"""
        return CongestionControlEnv(
            network_config=config,
            episode_length=self.episode_length,
            dt=self.dt,
            action_history_len=self.action_history_len,
            reward_weights=self.reward_weights,
            num_competing_flows=self.num_competing_flows,
            seed=self.seed_val,
        )

    def sample_task(self) -> int:
        """Sample a random task (network scenario)"""
        self.current_task_idx = self.rng.integers(len(self.task_configs))
        return self.current_task_idx

    def set_task(self, task_idx: int) -> None:
        """Set specific task by index"""
        assert 0 <= task_idx < len(self.task_configs)
        self.current_task_idx = task_idx
        config = self.task_configs[task_idx]
        self.current_env.set_network_config(config)

    def reset(self) -> np.ndarray:
        """Reset environment"""
        return self.current_env.reset()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute step"""
        return self.current_env.step(action)

    def render(self, mode: str = 'human') -> None:
        """Render environment"""
        self.current_env.render(mode)

    def close(self) -> None:
        """Close environment"""
        self.current_env.close()

    def get_task_config(self) -> NetworkConfig:
        """Get current task configuration"""
        return self.task_configs[self.current_task_idx]


if __name__ == '__main__':
    # Test the environment
    print("Testing Congestion Control Environment...")

    config = NetworkConfig(
        bandwidth_mbps=100,
        base_rtt_ms=50,
        buffer_size_packets=100,
        loss_rate=0.01
    )

    env = CongestionControlEnv(
        network_config=config,
        episode_length=100,
        num_competing_flows=2
    )

    obs = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    print(f"Initial observation: {obs}")

    total_reward = 0
    for step in range(20):
        # Random action
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)

        total_reward += reward

        if step % 5 == 0:
            print(f"\nStep {step}:")
            print(f"  Action: {action} (multiplier: {env.ACTION_MULTIPLIERS[action]})")
            print(f"  Reward: {reward:.4f}")
            print(f"  cwnd: {info['cwnd']:.2f}")
            print(f"  RTT: {info['metrics']['rtt']:.2f} ms")
            print(f"  Throughput: {info['metrics']['throughput']:.2f} Mbps")

        if done:
            break

    print(f"\nTotal reward: {total_reward:.2f}")

    # Test meta-environment
    print("\n\nTesting Meta-Environment...")
    from .network_simulator import create_network_task_distribution

    tasks = create_network_task_distribution(num_tasks=5)
    meta_env = CongestionControlMetaEnv(task_configs=tasks, episode_length=50)

    for task_idx in range(3):
        meta_env.set_task(task_idx)
        task_config = meta_env.get_task_config()
        print(f"\nTask {task_idx}: BW={task_config.bandwidth_mbps:.1f}Mbps, "
              f"RTT={task_config.base_rtt_ms:.1f}ms")

        obs = meta_env.reset()
        total_reward = 0
        for _ in range(10):
            action = meta_env.action_space.sample()
            obs, reward, done, info = meta_env.step(action)
            total_reward += reward

        print(f"  Total reward: {total_reward:.2f}")
