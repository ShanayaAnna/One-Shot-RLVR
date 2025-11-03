#!/usr/bin/env python3
"""
Evaluation Script for Few-Shot RLVR Congestion Control

This script evaluates trained models on various network scenarios
and compares against baseline algorithms.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import torch
import numpy as np
from pathlib import Path
import json

from envs.congestion_control import (
    CongestionControlEnv,
    create_network_task_distribution,
)
from envs.congestion_control.rlvr_trainer import RLVRTrainer
from envs.congestion_control.evaluation import (
    CongestionControlEvaluator,
    evaluate_few_shot_adaptation
)
from envs.congestion_control.baselines import RenoCC, CubicCC, BBRCC


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate Few-Shot RLVR Congestion Control'
    )

    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--num_test_tasks', type=int, default=20,
                       help='Number of test scenarios')
    parser.add_argument('--num_eval_episodes', type=int, default=10,
                       help='Episodes per evaluation')
    parser.add_argument('--episode_length', type=int, default=1000,
                       help='Steps per episode')
    parser.add_argument('--k_shots', type=int, nargs='+', default=[0, 1, 5, 10],
                       help='K-shot values to test')
    parser.add_argument('--compare_baselines', action='store_true',
                       help='Compare against baseline algorithms')
    parser.add_argument('--output_dir', type=str, default='./results/congestion_control',
                       help='Output directory for results')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device (cuda/cpu)')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization plots')

    return parser.parse_args()


def main():
    args = parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("Few-Shot RLVR Congestion Control Evaluation")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {args.device}")
    print(f"Output: {output_dir}")

    # ==================================================================
    # Create Test Scenarios
    # ==================================================================
    print("\n" + "="*70)
    print("Creating Test Scenarios")
    print("="*70)

    test_tasks = create_network_task_distribution(
        num_tasks=args.num_test_tasks,
        seed=args.seed + 1000
    )

    print(f"Created {len(test_tasks)} test scenarios")
    print("\nTest scenarios:")
    for i in range(min(5, len(test_tasks))):
        task = test_tasks[i]
        print(f"  {i}: BW={task.bandwidth_mbps:.1f}Mbps, "
              f"RTT={task.base_rtt_ms:.1f}ms, "
              f"Loss={task.loss_rate:.3f}")

    # Create test environments
    test_envs = [
        CongestionControlEnv(
            network_config=task,
            episode_length=args.episode_length,
        )
        for task in test_tasks
    ]

    # ==================================================================
    # Load Model
    # ==================================================================
    print("\n" + "="*70)
    print("Loading Model")
    print("="*70)

    # Get dimensions from first env
    state_dim = test_envs[0].observation_space.shape[0]
    action_dim = test_envs[0].action_space.n

    trainer = RLVRTrainer(
        state_dim=state_dim,
        action_dim=action_dim,
        device=args.device,
    )

    trainer.load(args.checkpoint)
    print(f"Model loaded successfully")

    # ==================================================================
    # Evaluate Few-Shot Adaptation
    # ==================================================================
    print("\n" + "="*70)
    print("Evaluating Few-Shot Adaptation")
    print("="*70)

    adaptation_results = evaluate_few_shot_adaptation(
        trainer,
        test_envs,
        k_shots=args.k_shots,
        num_eval_episodes=args.num_eval_episodes,
    )

    # Compute summary statistics
    print("\n" + "="*70)
    print("Few-Shot Adaptation Summary")
    print("="*70)

    for k in args.k_shots:
        k_indices = [i for i, ks in enumerate(adaptation_results['k_shots']) if ks == k]
        if k_indices:
            rewards = [adaptation_results['reward'][i] for i in k_indices]
            throughputs = [adaptation_results['throughput'][i] for i in k_indices]
            rtts = [adaptation_results['rtt'][i] for i in k_indices]

            print(f"\n{k}-shot:")
            print(f"  Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
            print(f"  Throughput: {np.mean(throughputs):.2f} ± {np.std(throughputs):.2f} Mbps")
            print(f"  RTT: {np.mean(rtts):.2f} ± {np.std(rtts):.2f} ms")

    # Save results
    results_path = output_dir / 'adaptation_results.json'
    with open(results_path, 'w') as f:
        results_serializable = {
            k: [float(v) if isinstance(v, (np.floating, np.integer)) else v
                for v in vals]
            for k, vals in adaptation_results.items()
        }
        json.dump(results_serializable, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # ==================================================================
    # Compare with Baselines (Optional)
    # ==================================================================
    if args.compare_baselines:
        print("\n" + "="*70)
        print("Baseline Comparison")
        print("="*70)

        evaluator = CongestionControlEvaluator()

        # Create wrapped algorithm functions
        def rlvr_fn(state):
            return trainer.policy.get_action(state, deterministic=True)

        reno = RenoCC()
        cubic = CubicCC()
        bbr = BBRCC()

        # Simple wrapper for baselines (needs environment context)
        # This is simplified - in practice you'd need proper state mapping
        def baseline_wrapper(algo, env):
            def fn(state):
                # Map to action
                current_cwnd = algo.get_cwnd()
                env_cwnd = env.cwnd
                if env_cwnd > 0:
                    target_multiplier = current_cwnd / env_cwnd
                    action = np.argmin(np.abs(env.ACTION_MULTIPLIERS - target_multiplier))
                else:
                    action = 3
                return action
            return fn

        # Test on a subset of environments
        num_comparison_envs = min(5, len(test_envs))
        print(f"\nComparing on {num_comparison_envs} test environments...")

        comparison_results = {}

        for env_idx in range(num_comparison_envs):
            env = test_envs[env_idx]
            task = test_tasks[env_idx]
            print(f"\nEnvironment {env_idx}: BW={task.bandwidth_mbps:.1f}Mbps, "
                  f"RTT={task.base_rtt_ms:.1f}ms")

            results = evaluator.compare_algorithms(
                {
                    'RLVR': rlvr_fn,
                    'Reno': baseline_wrapper(reno, env),
                    'Cubic': baseline_wrapper(cubic, env),
                    'BBR': baseline_wrapper(bbr, env),
                },
                env,
                num_episodes=args.num_eval_episodes,
            )

            comparison_results[f'env_{env_idx}'] = results

        # Save comparison
        comparison_path = output_dir / 'baseline_comparison.json'
        with open(comparison_path, 'w') as f:
            comparison_serializable = {
                env_name: {
                    algo_name: {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                               for k, v in metrics.items()}
                    for algo_name, metrics in algos.items()
                }
                for env_name, algos in comparison_results.items()
            }
            json.dump(comparison_serializable, f, indent=2)
        print(f"\nComparison saved to {comparison_path}")

        # Visualize if requested
        if args.visualize:
            print("\nGenerating visualizations...")
            try:
                # Plot first environment comparison
                evaluator.plot_episode_comparison(
                    ['RLVR', 'Reno', 'Cubic', 'BBR'],
                    episode_idx=0,
                    save_path=str(output_dir / 'episode_comparison.png')
                )

                evaluator.plot_aggregate_comparison(
                    results,
                    save_path=str(output_dir / 'aggregate_comparison.png')
                )
            except Exception as e:
                print(f"Visualization failed: {e}")

    print("\n" + "="*70)
    print("Evaluation Complete!")
    print("="*70)


if __name__ == '__main__':
    main()
