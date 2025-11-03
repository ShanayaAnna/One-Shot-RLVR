"""
Evaluation Metrics for Congestion Control

Comprehensive evaluation suite for comparing congestion control algorithms
including:
- Throughput
- Latency (RTT)
- Packet loss
- Fairness (when competing with other flows)
- Convergence speed
- Stability (variance metrics)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from collections import defaultdict

from .network_env import CongestionControlEnv
from .network_simulator import NetworkConfig


class CongestionControlEvaluator:
    """
    Comprehensive evaluator for congestion control algorithms.

    Tracks detailed metrics over episodes and provides analysis tools.
    """

    def __init__(self):
        self.metrics_history = defaultdict(list)

    def evaluate_algorithm(
        self,
        algorithm_fn,  # Function that takes state and returns action
        env: CongestionControlEnv,
        num_episodes: int = 10,
        track_detailed: bool = True,
        algorithm_name: str = "Unknown"
    ) -> Dict[str, float]:
        """
        Evaluate a congestion control algorithm.

        Args:
            algorithm_fn: Function(state) -> action
            env: Environment to evaluate on
            num_episodes: Number of episodes
            track_detailed: Track detailed timestep metrics
            algorithm_name: Name for logging

        Returns:
            Dictionary with aggregate metrics
        """
        episode_metrics = []

        for episode in range(num_episodes):
            state = env.reset()
            episode_data = {
                'rewards': [],
                'throughputs': [],
                'rtts': [],
                'losses': [],
                'queue_occupancies': [],
                'cwnds': [],
                'rtt_gradients': [],
            }

            done = False
            step_count = 0

            while not done:
                action = algorithm_fn(state)
                state, reward, done, info = env.step(action)

                metrics = info['metrics']
                episode_data['rewards'].append(reward)
                episode_data['throughputs'].append(metrics['throughput'])
                episode_data['rtts'].append(metrics['rtt'])
                episode_data['losses'].append(metrics['loss_rate'])
                episode_data['queue_occupancies'].append(metrics['queue_occupancy'])
                episode_data['cwnds'].append(info['cwnd'])
                episode_data['rtt_gradients'].append(info['rtt_gradient'])

                step_count += 1

            # Compute episode statistics
            episode_stats = self._compute_episode_stats(episode_data)
            episode_metrics.append(episode_stats)

            if track_detailed:
                self.metrics_history[algorithm_name].append(episode_data)

        # Aggregate across episodes
        aggregate_metrics = self._aggregate_metrics(episode_metrics)
        return aggregate_metrics

    def _compute_episode_stats(self, episode_data: Dict) -> Dict:
        """Compute statistics for a single episode"""
        return {
            'total_reward': np.sum(episode_data['rewards']),
            'avg_throughput': np.mean(episode_data['throughputs']),
            'avg_rtt': np.mean(episode_data['rtts']),
            'avg_loss': np.mean(episode_data['losses']),
            'avg_queue_occupancy': np.mean(episode_data['queue_occupancies']),
            'avg_cwnd': np.mean(episode_data['cwnds']),
            # Stability metrics
            'cwnd_variance': np.var(episode_data['cwnds']),
            'cwnd_std': np.std(episode_data['cwnds']),
            'throughput_variance': np.var(episode_data['throughputs']),
            'rtt_variance': np.var(episode_data['rtts']),
            # Convergence metrics
            'time_to_stable': self._compute_convergence_time(episode_data['cwnds']),
            'max_rtt_gradient': np.max(np.abs(episode_data['rtt_gradients'])),
        }

    def _compute_convergence_time(self, cwnd_history: List[float]) -> int:
        """
        Compute time steps to convergence.

        Convergence is defined as when cwnd stays within 10% of its
        mean for at least 20 consecutive steps.
        """
        if len(cwnd_history) < 30:
            return len(cwnd_history)

        # Use last 50% of episode to compute "stable" mean
        stable_mean = np.mean(cwnd_history[len(cwnd_history)//2:])
        threshold = 0.1 * stable_mean

        consecutive_stable = 0
        for t, cwnd in enumerate(cwnd_history):
            if abs(cwnd - stable_mean) < threshold:
                consecutive_stable += 1
                if consecutive_stable >= 20:
                    return t - 19  # Return when stability started
            else:
                consecutive_stable = 0

        return len(cwnd_history)  # Never converged

    def _aggregate_metrics(self, episode_metrics: List[Dict]) -> Dict:
        """Aggregate metrics across episodes"""
        aggregate = {}

        for key in episode_metrics[0].keys():
            values = [m[key] for m in episode_metrics]
            aggregate[f'{key}_mean'] = np.mean(values)
            aggregate[f'{key}_std'] = np.std(values)
            aggregate[f'{key}_min'] = np.min(values)
            aggregate[f'{key}_max'] = np.max(values)

        return aggregate

    def compute_fairness(
        self,
        throughputs: List[float],
        method: str = 'jains'
    ) -> float:
        """
        Compute fairness index.

        Args:
            throughputs: List of throughputs for different flows
            method: 'jains' for Jain's fairness index

        Returns:
            Fairness score (0-1, where 1 is perfectly fair)
        """
        throughputs = np.array(throughputs)

        if method == 'jains':
            # Jain's fairness index: (sum xi)^2 / (n * sum xi^2)
            n = len(throughputs)
            if n == 0:
                return 1.0
            numerator = np.sum(throughputs) ** 2
            denominator = n * np.sum(throughputs ** 2)
            if denominator == 0:
                return 1.0
            return numerator / denominator
        else:
            raise ValueError(f"Unknown fairness method: {method}")

    def compare_algorithms(
        self,
        algorithm_fns: Dict[str, callable],
        env: CongestionControlEnv,
        num_episodes: int = 10,
        metrics_to_compare: Optional[List[str]] = None
    ) -> Dict[str, Dict]:
        """
        Compare multiple algorithms on the same environment.

        Args:
            algorithm_fns: Dict mapping algorithm names to functions
            env: Environment for evaluation
            num_episodes: Number of episodes per algorithm
            metrics_to_compare: List of metrics to include

        Returns:
            Dict mapping algorithm names to their metrics
        """
        if metrics_to_compare is None:
            metrics_to_compare = [
                'total_reward_mean',
                'avg_throughput_mean',
                'avg_rtt_mean',
                'avg_loss_mean',
                'time_to_stable_mean',
                'cwnd_std_mean',
            ]

        results = {}

        for name, algo_fn in algorithm_fns.items():
            print(f"\nEvaluating {name}...")
            metrics = self.evaluate_algorithm(
                algo_fn,
                env,
                num_episodes=num_episodes,
                track_detailed=True,
                algorithm_name=name
            )
            results[name] = metrics

        # Print comparison table
        self._print_comparison_table(results, metrics_to_compare)

        return results

    def _print_comparison_table(
        self,
        results: Dict[str, Dict],
        metrics: List[str]
    ) -> None:
        """Print formatted comparison table"""
        print("\n" + "="*80)
        print("Algorithm Comparison")
        print("="*80)

        # Header
        print(f"{'Metric':<30}", end="")
        for name in results.keys():
            print(f"{name:>15}", end="")
        print()
        print("-"*80)

        # Metrics
        for metric in metrics:
            print(f"{metric:<30}", end="")
            for name in results.keys():
                value = results[name].get(metric, 0)
                print(f"{value:>15.4f}", end="")
            print()

        print("="*80)

    def plot_episode_comparison(
        self,
        algorithm_names: List[str],
        episode_idx: int = 0,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot detailed comparison for a single episode.

        Args:
            algorithm_names: Names of algorithms to compare
            episode_idx: Episode index to plot
            save_path: Path to save figure (optional)
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        metrics_to_plot = [
            ('cwnds', 'Congestion Window (cwnd)', 'packets'),
            ('throughputs', 'Throughput', 'Mbps'),
            ('rtts', 'RTT', 'ms'),
            ('losses', 'Loss Rate', 'fraction'),
            ('queue_occupancies', 'Queue Occupancy', 'fraction'),
            ('rtt_gradients', 'RTT Gradient', 'ms/step'),
        ]

        for idx, (metric, title, ylabel) in enumerate(metrics_to_plot):
            ax = axes[idx]

            for name in algorithm_names:
                if name in self.metrics_history:
                    episodes = self.metrics_history[name]
                    if episode_idx < len(episodes):
                        data = episodes[episode_idx][metric]
                        ax.plot(data, label=name, alpha=0.7)

            ax.set_xlabel('Time Step')
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()

    def plot_aggregate_comparison(
        self,
        results: Dict[str, Dict],
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot aggregate comparison across algorithms.

        Args:
            results: Results from compare_algorithms
            save_path: Path to save figure (optional)
        """
        metrics = [
            ('total_reward_mean', 'Average Total Reward'),
            ('avg_throughput_mean', 'Average Throughput (Mbps)'),
            ('avg_rtt_mean', 'Average RTT (ms)'),
            ('avg_loss_mean', 'Average Loss Rate'),
            ('time_to_stable_mean', 'Convergence Time (steps)'),
            ('cwnd_std_mean', 'cwnd Stability (std)'),
        ]

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        algorithms = list(results.keys())
        colors = plt.cm.tab10(np.linspace(0, 1, len(algorithms)))

        for idx, (metric, title) in enumerate(metrics):
            ax = axes[idx]

            values = [results[name][metric] for name in algorithms]
            stds = [results[name].get(f"{metric.replace('_mean', '_std')}", 0)
                   for name in algorithms]

            x = np.arange(len(algorithms))
            ax.bar(x, values, yerr=stds, capsize=5, color=colors, alpha=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels(algorithms, rotation=45, ha='right')
            ax.set_title(title)
            ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()


def evaluate_few_shot_adaptation(
    trainer,
    test_envs: List[CongestionControlEnv],
    k_shots: List[int] = [1, 5, 10],
    num_eval_episodes: int = 10,
) -> Dict:
    """
    Evaluate few-shot adaptation performance.

    Tests how well the agent adapts to new network conditions
    with different numbers of adaptation episodes (K-shot).

    Args:
        trainer: RLVR trainer
        test_envs: List of test environments (different network scenarios)
        k_shots: List of K values to test
        num_eval_episodes: Episodes for evaluation

    Returns:
        Results dictionary
    """
    results = defaultdict(list)

    for env_idx, env in enumerate(test_envs):
        print(f"\n{'='*60}")
        print(f"Test Environment {env_idx + 1}")
        config = env.get_network_config()
        print(f"  BW: {config.bandwidth_mbps:.1f} Mbps")
        print(f"  RTT: {config.base_rtt_ms:.1f} ms")
        print(f"  Loss: {config.loss_rate:.3f}")
        print(f"{'='*60}")

        # Baseline: no adaptation
        print("\nEvaluating without adaptation (0-shot)...")
        metrics_0shot = trainer.evaluate(env, num_episodes=num_eval_episodes)
        print(f"  Reward: {metrics_0shot['avg_reward']:.2f}")
        print(f"  Throughput: {metrics_0shot['avg_throughput']:.2f} Mbps")
        print(f"  RTT: {metrics_0shot['avg_rtt']:.2f} ms")

        results['k_shots'].append(0)
        results['env_idx'].append(env_idx)
        results['reward'].append(metrics_0shot['avg_reward'])
        results['throughput'].append(metrics_0shot['avg_throughput'])
        results['rtt'].append(metrics_0shot['avg_rtt'])
        results['loss'].append(metrics_0shot['avg_loss'])

        # Test different K-shot adaptations
        for k in k_shots:
            print(f"\nEvaluating with {k}-shot adaptation...")

            # Reset environment and adapt
            trainer.few_shot_adapt(env, num_episodes=k, num_refinement_steps=100)

            # Evaluate after adaptation
            metrics_kshot = trainer.evaluate(env, num_episodes=num_eval_episodes)
            print(f"  Reward: {metrics_kshot['avg_reward']:.2f}")
            print(f"  Throughput: {metrics_kshot['avg_throughput']:.2f} Mbps")
            print(f"  RTT: {metrics_kshot['avg_rtt']:.2f} ms")

            improvement = metrics_kshot['avg_reward'] - metrics_0shot['avg_reward']
            print(f"  Improvement: {improvement:.2f}")

            results['k_shots'].append(k)
            results['env_idx'].append(env_idx)
            results['reward'].append(metrics_kshot['avg_reward'])
            results['throughput'].append(metrics_kshot['avg_throughput'])
            results['rtt'].append(metrics_kshot['avg_rtt'])
            results['loss'].append(metrics_kshot['avg_loss'])

    return dict(results)


if __name__ == '__main__':
    # Test evaluation
    from .network_simulator import NetworkConfig, create_network_task_distribution
    from .network_env import CongestionControlEnv
    from .baselines import RenoCC, CubicCC, BBRCC

    print("Testing Evaluation Module...")

    config = NetworkConfig(
        bandwidth_mbps=100,
        base_rtt_ms=50,
        buffer_size_packets=100,
        loss_rate=0.01
    )

    env = CongestionControlEnv(
        network_config=config,
        episode_length=200,
    )

    # Create evaluator
    evaluator = CongestionControlEvaluator()

    # Wrap baseline algorithms
    reno = RenoCC()
    cubic = CubicCC()

    def reno_fn(state):
        # Simple mapping for testing
        return env.action_space.sample()

    def cubic_fn(state):
        return env.action_space.sample()

    # Compare algorithms
    results = evaluator.compare_algorithms(
        {
            'Reno': reno_fn,
            'Cubic': cubic_fn,
        },
        env,
        num_episodes=5,
    )

    # Plot comparison
    print("\nGenerating plots...")
    evaluator.plot_aggregate_comparison(results)
