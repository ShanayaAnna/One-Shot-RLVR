# Few-Shot RLVR for Congestion Control

This module implements few-shot Reinforcement Learning with Value Refinement (RLVR) for network congestion control, applying the methodology from the One-Shot RLVR paper to a different domain.

## Overview

Traditional congestion control algorithms (TCP Reno, Cubic, BBR) use fixed heuristics that may not adapt well to diverse and changing network conditions. This implementation demonstrates how **few-shot RLVR** can enable rapid adaptation to new network scenarios with minimal data.

### Key Features

- **Meta-Learning**: Train a policy across diverse network conditions (bandwidth, RTT, loss rates)
- **Few-Shot Adaptation**: Quickly adapt to new networks using only K episodes (K=1, 5, 10)
- **Value Refinement**: RLVR's core mechanism for efficient adaptation
- **Comprehensive Evaluation**: Compare against TCP Reno, Cubic, and BBR baselines

## Architecture

### Environment Design

**State Space** (inspired by Aurora paper):
- Current sending rate (cwnd)
- RTT (Round-Trip Time)
- Packet loss rate (recent window)
- Throughput (achieved data rate)
- **RTT gradient** (rate of change - key for detecting incipient congestion)
- Queue occupancy estimate (derived from RTT inflation)
- Recent action history (last N actions for temporal context)

**Action Space**:
Discrete actions representing multiplicative changes to sending rate:
```
{0.5x, 0.75x, 0.9x, 1.0x (no change), 1.1x, 1.25x, 1.5x, 2.0x}
```

**Reward Function**:
Multi-objective reward balancing throughput, latency, loss, and stability:
```
reward = α * throughput - β * latency - γ * loss - δ * variance
```

Default weights:
- Throughput: α = 1.0 (maximize utilization)
- Latency: β = 0.1 (minimize RTT inflation)
- Loss: γ = 10.0 (heavily penalize packet loss)
- Variance: δ = 0.05 (encourage stability)

### Network Simulator

The `NetworkSimulator` models:
- **Bandwidth constraints**: Variable link capacities (1 Mbps - 1 Gbps)
- **Queueing delays**: Based on buffer occupancy
- **Packet loss**: Random loss + congestion-induced loss
- **RTT dynamics**: Base propagation delay + queueing delay
- **Competing flows**: Optional concurrent traffic

### RLVR Training

**Meta-Training Phase**:
1. Sample diverse network scenarios (task distribution)
2. Train policy using PPO across all scenarios
3. Learn general congestion control principles

**Few-Shot Adaptation**:
1. **Exploration**: Run K episodes on new network condition
2. **Value Refinement**: Update value function on collected trajectories
3. **Policy**: Kept fixed (generalizes from meta-training)

This is the **key insight** of RLVR: value refinement enables fast adaptation without retraining the policy.

## Installation

```bash
# Install dependencies
pip install torch numpy matplotlib gym

# The module is already integrated with One-Shot-RLVR
cd /path/to/One-Shot-RLVR
```

## Quick Start

### 1. Meta-Training

Train a policy across diverse network scenarios:

```bash
python scripts/train_congestion_control.py \
    --num_train_tasks 100 \
    --num_iterations 1000 \
    --steps_per_iter 2048 \
    --output_dir ./checkpoints/congestion_control \
    --device cuda
```

Key arguments:
- `--num_train_tasks`: Number of diverse network scenarios for meta-training
- `--num_iterations`: Training iterations
- `--steps_per_iter`: Steps per iteration (affects sample efficiency)
- `--episode_length`: Steps per episode (default: 1000)
- `--num_competing_flows`: Add competing traffic (default: 0)

### 2. Evaluation

Evaluate trained model on held-out tasks:

```bash
python scripts/eval_congestion_control.py \
    --checkpoint ./checkpoints/congestion_control/final_model.pt \
    --num_test_tasks 20 \
    --k_shots 0 1 5 10 \
    --compare_baselines \
    --visualize \
    --output_dir ./results/congestion_control
```

This will:
- Evaluate few-shot adaptation with different K values
- Compare against TCP Reno, Cubic, and BBR
- Generate visualization plots

### 3. Quick Test

Test the environment and simulator:

```bash
# Test network simulator
python -m envs.congestion_control.network_simulator

# Test environment
python -m envs.congestion_control.network_env

# Test baselines
python -m envs.congestion_control.baselines

# Test RLVR trainer
python -m envs.congestion_control.rlvr_trainer
```

## Implementation Details

### Phase 1: Simulator Setup ✓

- [x] Variable bandwidth (1 Mbps - 1 Gbps)
- [x] Variable latency (10ms - 500ms)
- [x] Packet loss models (random + congestion-based)
- [x] Queue dynamics (buffer overflow, queueing delay)
- [x] Competing flows (simplified AIMD)

### Phase 2: Meta-RL Training ✓

- [x] PPO implementation for policy optimization
- [x] GAE for advantage estimation
- [x] Task distribution sampling
- [x] Multi-task training loop

### Phase 3: RLVR Integration ✓

- [x] Value refinement mechanism
- [x] Few-shot adaptation protocol
- [x] Policy freezing during adaptation

### Phase 4: Evaluation ✓

- [x] Baseline algorithms (Reno, Cubic, BBR)
- [x] Comprehensive metrics (throughput, latency, loss, fairness, convergence)
- [x] Visualization tools
- [x] Few-shot adaptation curves

## Baseline Algorithms

### TCP Reno
Classic AIMD (Additive Increase, Multiplicative Decrease):
- Slow start: Exponential growth until `ssthresh`
- Congestion avoidance: Linear growth (+1 MSS per RTT)
- On loss: Reduce cwnd by half

### TCP Cubic
Modern congestion control (Linux default):
- Uses cubic function for window growth
- Faster recovery after loss
- Better performance on high-bandwidth networks

### BBR (Bottleneck Bandwidth and RTT)
Delay-based congestion control (Google):
- Estimates bottleneck bandwidth and min RTT
- State machine: Startup → Drain → ProbeBW → ProbeRTT
- Reacts to delay rather than loss

## Network Task Distribution

The meta-training distribution includes diverse scenarios:

```python
# Bandwidth: log-uniform [1, 1000] Mbps
bandwidth = 10^uniform(0, 3)

# RTT: uniform [10, 500] ms
rtt = uniform(10, 500)

# Loss rate: uniform [0, 5%]
loss_rate = uniform(0, 0.05)

# Buffer size: based on bandwidth-delay product
buffer_size = (0.5 to 2.0) * BDP
```

This diversity is crucial for learning a generalizable policy.

## Key Design Decisions

### Why RLVR over Standard RL?

1. **Fast Adaptation**: RLVR adapts to new networks in 1-10 episodes vs. thousands for standard RL
2. **Sample Efficiency**: Value refinement uses limited data efficiently
3. **Generalization**: Meta-training learns general congestion control principles

### Differences from Aurora

[Aurora](https://www.usenix.org/conference/nsdi19/presentation/jay) (MIT, 2019) was one of the first RL-based congestion control systems. Our approach differs:

| Aspect | Aurora | Our Approach (RLVR) |
|--------|--------|---------------------|
| Adaptation | Single policy for all conditions | **Few-shot adaptation per network** |
| Training | End-to-end RL training | **Meta-learning + value refinement** |
| Deployment | Fixed policy | **Adapts online with K episodes** |
| Sample Efficiency | Requires substantial data | **Works with 1-10 episodes** |

### Reward Shaping

The reward function is critical. We use:

```python
reward = (
    1.0 * normalized_throughput      # Maximize utilization
    - 0.1 * rtt_inflation            # Minimize latency
    - 10.0 * loss_rate               # Heavily penalize loss
    - 0.05 * cwnd_variance           # Encourage stability
)
```

The **high loss penalty** (10.0) ensures reliability, while **variance penalty** (0.05) prevents oscillations.

### Temporal Credit Assignment

Congestion control has **delayed effects**:
- Actions affect network state over multiple RTTs
- Queue buildup takes time to manifest
- Value function must capture long-term consequences

We use:
- **GAE (λ=0.95)**: Balances bias-variance in advantage estimation
- **Discount (γ=0.99)**: Values future rewards appropriately
- **Action history** in state: Provides temporal context

## Expected Results

Based on the RLVR methodology, we expect:

### Few-Shot Adaptation Performance
```
0-shot (no adaptation):  Baseline performance on new network
1-shot:                  ~20-30% improvement
5-shot:                  ~40-60% improvement
10-shot:                 ~60-80% improvement
```

### Comparison with Baselines
On diverse test networks, RLVR (after adaptation) should achieve:
- **Higher throughput** than Reno (especially on high-BDP links)
- **Comparable to Cubic** on most scenarios
- **Better adaptation** than BBR on variable conditions

### Key Advantages
- **Rapid deployment**: Adapt to new networks in minutes
- **Personalization**: Optimize for specific network characteristics
- **Continuous improvement**: Can further refine over time

## Limitations and Future Work

### Current Limitations

1. **Simplified Simulator**: Real networks have more complex dynamics
2. **No Packet-Level Simulation**: Uses fluid model for efficiency
3. **Limited Competing Traffic**: Simplified competing flow model
4. **State Space**: Could include more features (e.g., packet pacing)

### Future Directions

1. **Integration with ns-3**: Use ns-3 for realistic packet-level simulation
2. **Real Network Testing**: Deploy on actual networks (testbeds, cloud)
3. **Multi-Agent Fairness**: Study fairness when multiple RLVR agents compete
4. **Online Learning**: Continuous adaptation during deployment
5. **Hierarchical Control**: Combine with lower-level pacing mechanisms
6. **Safety Constraints**: Formal guarantees on stability and fairness

## References

### Congestion Control

1. **Aurora**: "Pantheon: the training ground for a learning-enhanced Internet" (NSDI 2019)
   - MIT's RL-based congestion control
   - Inspired our state/action space design

2. **BBR**: "BBR: Congestion-Based Congestion Control" (ACM Queue 2016)
   - Google's delay-based algorithm
   - Reference for our BBR baseline

3. **TCP Cubic**: "CUBIC: A New TCP-Friendly High-Speed TCP Variant" (2008)
   - Modern TCP standard
   - Our Cubic baseline implementation

### Few-Shot RL

4. **One-Shot RLVR**: "Reinforcement Learning for Reasoning in Large Language Models with One Training Example" (2025)
   - Core methodology for our approach
   - Value refinement mechanism

5. **Model-Agnostic Meta-Learning (MAML)**: "Model-Agnostic Meta-Learning for Fast Adaptation" (ICML 2017)
   - Inspiration for meta-training approach

## Citation

If you use this congestion control implementation, please cite:

```bibtex
@article{wang2025reinforcement,
  title={Reinforcement Learning for Reasoning in Large Language Models with One Training Example},
  author={Wang, Yiping and Yang, Qing and Zeng, Zhiyuan and Ren, Liliang and Liu, Lucas and Peng, Baolin and Cheng, Hao and He, Xuehai and Wang, Kuan and Gao, Jianfeng and Chen, Weizhu and Wang, Shuohang and Du, Simon Shaolei and Shen, Yelong},
  journal={arXiv preprint arXiv:2504.20571},
  year={2025}
}
```

## Contributing

Contributions are welcome! Areas for improvement:

- [ ] More realistic network models
- [ ] Additional baseline algorithms
- [ ] Better visualization tools
- [ ] Real network integration
- [ ] Fairness analysis tools
- [ ] Performance optimizations

## License

This module follows the same license as the parent One-Shot-RLVR repository (see LICENSE file).

## Contact

For questions or issues specific to the congestion control implementation, please open an issue on the main repository.
