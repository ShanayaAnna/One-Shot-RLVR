#!/usr/bin/env python3
"""
Training Script for Few-Shot RLVR Congestion Control

This script implements Phase 1-3 of the implementation approach:
1. Meta-training across diverse network scenarios
2. RLVR value refinement integration
3. Evaluation on held-out tasks
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import torch
import numpy as np
from pathlib import Path
import json
from datetime import datetime

from envs.congestion_control import (
    CongestionControlMetaEnv,
    create_network_task_distribution,
)
from envs.congestion_control.rlvr_trainer import RLVRTrainer
from envs.congestion_control.evaluation import (
    CongestionControlEvaluator,
    evaluate_few_shot_adaptation
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train Few-Shot RLVR for Congestion Control'
    )

    # Training parameters
    parser.add_argument('--num_train_tasks', type=int, default=100,
                       help='Number of training network scenarios')
    parser.add_argument('--num_test_tasks', type=int, default=20,
                       help='Number of test network scenarios')
    parser.add_argument('--num_iterations', type=int, default=1000,
                       help='Number of meta-training iterations')
    parser.add_argument('--steps_per_iter', type=int, default=2048,
                       help='Steps per training iteration')
    parser.add_argument('--episode_length', type=int, default=1000,
                       help='Steps per episode')
    parser.add_argument('--num_ppo_epochs', type=int, default=10,
                       help='PPO epochs per update')

    # Network architecture
    parser.add_argument('--hidden_dim', type=int, default=128,
                       help='Hidden layer dimension')
    parser.add_argument('--lr_policy', type=float, default=3e-4,
                       help='Policy learning rate')
    parser.add_argument('--lr_value', type=float, default=1e-3,
                       help='Value learning rate')

    # RL parameters
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')
    parser.add_argument('--gae_lambda', type=float, default=0.95,
                       help='GAE lambda')
    parser.add_argument('--clip_epsilon', type=float, default=0.2,
                       help='PPO clip epsilon')

    # Environment parameters
    parser.add_argument('--num_competing_flows', type=int, default=0,
                       help='Number of competing flows')
    parser.add_argument('--dt', type=float, default=0.01,
                       help='Simulation time step (seconds)')

    # Evaluation
    parser.add_argument('--eval_interval', type=int, default=50,
                       help='Evaluation interval (iterations)')
    parser.add_argument('--num_eval_episodes', type=int, default=10,
                       help='Episodes per evaluation')

    # Few-shot adaptation
    parser.add_argument('--k_shots', type=int, nargs='+', default=[1, 5, 10],
                       help='K-shot values to test')
    parser.add_argument('--num_refinement_steps', type=int, default=100,
                       help='Value refinement steps for adaptation')

    # Checkpointing
    parser.add_argument('--output_dir', type=str, default='./checkpoints/congestion_control',
                       help='Output directory for checkpoints and logs')
    parser.add_argument('--save_interval', type=int, default=100,
                       help='Save checkpoint every N iterations')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')

    # Other
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device (cuda/cpu)')

    return parser.parse_args()


def main():
    args = parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    config_path = output_dir / f'config_{timestamp}.json'
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"Configuration saved to {config_path}")

    # ==================================================================
    # Phase 1: Create Task Distribution
    # ==================================================================
    print("\n" + "="*70)
    print("Phase 1: Creating Task Distribution")
    print("="*70)

    train_tasks = create_network_task_distribution(
        num_tasks=args.num_train_tasks,
        seed=args.seed
    )
    test_tasks = create_network_task_distribution(
        num_tasks=args.num_test_tasks,
        seed=args.seed + 1000  # Different seed for test tasks
    )

    print(f"Created {len(train_tasks)} training tasks")
    print(f"Created {len(test_tasks)} test tasks")

    # Print sample tasks
    print("\nSample training tasks:")
    for i in range(min(5, len(train_tasks))):
        task = train_tasks[i]
        print(f"  Task {i}: BW={task.bandwidth_mbps:.1f}Mbps, "
              f"RTT={task.base_rtt_ms:.1f}ms, "
              f"Loss={task.loss_rate:.3f}, "
              f"Buffer={task.buffer_size_packets}pkts")

    # ==================================================================
    # Phase 2: Initialize Meta-Environment and Trainer
    # ==================================================================
    print("\n" + "="*70)
    print("Phase 2: Initializing Meta-Environment and Trainer")
    print("="*70)

    meta_env = CongestionControlMetaEnv(
        task_configs=train_tasks,
        episode_length=args.episode_length,
        dt=args.dt,
        num_competing_flows=args.num_competing_flows,
        seed=args.seed,
    )

    state_dim = meta_env.observation_space.shape[0]
    action_dim = meta_env.action_space.n

    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Device: {args.device}")

    trainer = RLVRTrainer(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
        lr_policy=args.lr_policy,
        lr_value=args.lr_value,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        device=args.device,
    )

    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        trainer.load(args.resume)

    # ==================================================================
    # Phase 3: Meta-Training
    # ==================================================================
    print("\n" + "="*70)
    print("Phase 3: Meta-Training")
    print("="*70)

    training_logs = []

    for iteration in range(args.num_iterations):
        # Sample random task
        task_idx = meta_env.sample_task()
        meta_env.set_task(task_idx)

        # Collect trajectory
        trajectory = trainer.collect_trajectory(
            meta_env,
            num_steps=args.steps_per_iter
        )

        # Update policy
        update_info = trainer.update_ppo(
            trajectory,
            num_epochs=args.num_ppo_epochs
        )

        # Log results
        log = {
            'iteration': iteration,
            'task_idx': task_idx,
            'avg_episode_reward': np.mean(trajectory['episode_rewards']) if trajectory['episode_rewards'] else 0,
            'num_episodes': len(trajectory['episode_rewards']),
            **update_info,
        }
        training_logs.append(log)

        if iteration % 10 == 0:
            print(f"Iter {iteration}/{args.num_iterations}: "
                  f"Task {task_idx}, "
                  f"Reward: {log['avg_episode_reward']:.2f}, "
                  f"Policy Loss: {log['policy_loss']:.4f}, "
                  f"Value Loss: {log['value_loss']:.4f}")

        # Save checkpoint
        if iteration % args.save_interval == 0 and iteration > 0:
            checkpoint_path = output_dir / f'checkpoint_iter_{iteration}.pt'
            trainer.save(str(checkpoint_path))

        # Periodic evaluation
        if iteration % args.eval_interval == 0 and iteration > 0:
            print("\n" + "-"*70)
            print(f"Evaluation at iteration {iteration}")
            print("-"*70)

            # Evaluate on few test tasks
            eval_results = []
            for test_idx in range(min(3, len(test_tasks))):
                from envs.congestion_control import CongestionControlEnv
                test_env = CongestionControlEnv(
                    network_config=test_tasks[test_idx],
                    episode_length=args.episode_length,
                    dt=args.dt,
                    num_competing_flows=args.num_competing_flows,
                )

                results = trainer.evaluate(test_env, num_episodes=5)
                eval_results.append(results)
                print(f"  Test Task {test_idx}: Reward={results['avg_reward']:.2f}, "
                      f"Throughput={results['avg_throughput']:.2f}Mbps")

            print("-"*70 + "\n")

    # Save final model
    final_checkpoint = output_dir / 'final_model.pt'
    trainer.save(str(final_checkpoint))

    # Save training logs
    logs_path = output_dir / f'training_logs_{timestamp}.json'
    with open(logs_path, 'w') as f:
        json.dump(training_logs, f, indent=2)
    print(f"\nTraining logs saved to {logs_path}")

    # ==================================================================
    # Phase 4: Few-Shot Adaptation Evaluation
    # ==================================================================
    print("\n" + "="*70)
    print("Phase 4: Few-Shot Adaptation Evaluation")
    print("="*70)

    from envs.congestion_control import CongestionControlEnv

    # Create test environments
    test_envs = [
        CongestionControlEnv(
            network_config=task,
            episode_length=args.episode_length,
            dt=args.dt,
            num_competing_flows=args.num_competing_flows,
        )
        for task in test_tasks[:10]  # Test on 10 tasks
    ]

    # Evaluate few-shot adaptation
    adaptation_results = evaluate_few_shot_adaptation(
        trainer,
        test_envs,
        k_shots=args.k_shots,
        num_eval_episodes=args.num_eval_episodes,
    )

    # Save adaptation results
    adaptation_path = output_dir / f'adaptation_results_{timestamp}.json'
    with open(adaptation_path, 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        results_serializable = {
            k: [float(v) if isinstance(v, (np.floating, np.integer)) else v
                for v in vals]
            for k, vals in adaptation_results.items()
        }
        json.dump(results_serializable, f, indent=2)
    print(f"\nAdaptation results saved to {adaptation_path}")

    # ==================================================================
    # Phase 5: Baseline Comparison
    # ==================================================================
    print("\n" + "="*70)
    print("Phase 5: Baseline Comparison")
    print("="*70)

    from envs.congestion_control.baselines import RenoCC, CubicCC, BBRCC, evaluate_baseline

    # Test on a representative environment
    test_env = test_envs[0]
    print(f"Testing on: BW={test_tasks[0].bandwidth_mbps:.1f}Mbps, "
          f"RTT={test_tasks[0].base_rtt_ms:.1f}ms")

    # Evaluate baselines
    baselines = {
        'Reno': RenoCC(),
        'Cubic': CubicCC(),
        'BBR': BBRCC(),
    }

    baseline_results = {}
    for name, algo in baselines.items():
        print(f"\nEvaluating {name}...")
        results = evaluate_baseline(algo, test_env, num_episodes=args.num_eval_episodes)
        baseline_results[name] = results
        print(f"  Reward: {results['avg_reward']:.2f}")
        print(f"  Throughput: {results['avg_throughput']:.2f} Mbps")
        print(f"  RTT: {results['avg_rtt']:.2f} ms")

    # Evaluate RLVR (no adaptation)
    print(f"\nEvaluating RLVR (0-shot)...")
    rlvr_results = trainer.evaluate(test_env, num_episodes=args.num_eval_episodes)
    print(f"  Reward: {rlvr_results['avg_reward']:.2f}")
    print(f"  Throughput: {rlvr_results['avg_throughput']:.2f} Mbps")
    print(f"  RTT: {rlvr_results['avg_rtt']:.2f} ms")

    # Evaluate RLVR (few-shot adapted)
    print(f"\nEvaluating RLVR (10-shot)...")
    trainer.few_shot_adapt(test_env, num_episodes=10, num_refinement_steps=args.num_refinement_steps)
    rlvr_adapted_results = trainer.evaluate(test_env, num_episodes=args.num_eval_episodes)
    print(f"  Reward: {rlvr_adapted_results['avg_reward']:.2f}")
    print(f"  Throughput: {rlvr_adapted_results['avg_throughput']:.2f} Mbps")
    print(f"  RTT: {rlvr_adapted_results['avg_rtt']:.2f} ms")

    # Save comparison
    comparison = {
        'baselines': baseline_results,
        'rlvr_0shot': rlvr_results,
        'rlvr_10shot': rlvr_adapted_results,
    }
    comparison_path = output_dir / f'baseline_comparison_{timestamp}.json'
    with open(comparison_path, 'w') as f:
        # Convert numpy types
        comparison_serializable = {
            k: {k2: float(v2) if isinstance(v2, (np.floating, np.integer)) else v2
                for k2, v2 in v.items()}
            if isinstance(v, dict) else v
            for k, v in comparison.items()
        }
        json.dump(comparison_serializable, f, indent=2)
    print(f"\nComparison results saved to {comparison_path}")

    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print(f"\nAll results saved to: {output_dir}")


if __name__ == '__main__':
    main()
