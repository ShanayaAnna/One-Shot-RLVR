"""
Baseline Congestion Control Algorithms

Implementations of classic congestion control algorithms for comparison:
- TCP Reno (AIMD)
- TCP Cubic
- BBR (Bottleneck Bandwidth and RTT)

These serve as baselines to evaluate the performance of RLVR-based agents.
"""

import numpy as np
from typing import Dict, Optional
from abc import ABC, abstractmethod


class CongestionControlAlgorithm(ABC):
    """Base class for congestion control algorithms"""

    def __init__(self, initial_cwnd: float = 10.0):
        self.cwnd = initial_cwnd
        self.initial_cwnd = initial_cwnd

    @abstractmethod
    def on_ack(self, rtt: float, **kwargs) -> float:
        """
        Called when ACK is received (no loss).

        Args:
            rtt: Current RTT measurement

        Returns:
            New cwnd value
        """
        pass

    @abstractmethod
    def on_loss(self, **kwargs) -> float:
        """
        Called when packet loss is detected.

        Returns:
            New cwnd value
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset algorithm state"""
        pass

    def get_cwnd(self) -> float:
        """Get current congestion window"""
        return self.cwnd


class RenoCC(CongestionControlAlgorithm):
    """
    TCP Reno: Classic AIMD (Additive Increase, Multiplicative Decrease)

    - Slow start: Exponential increase until ssthresh
    - Congestion avoidance: Linear increase (1 MSS per RTT)
    - On loss: Reduce cwnd by half
    """

    def __init__(self, initial_cwnd: float = 10.0, ssthresh: float = 64.0):
        super().__init__(initial_cwnd)
        self.ssthresh = ssthresh
        self.initial_ssthresh = ssthresh
        self.in_slow_start = True

    def on_ack(self, rtt: float, **kwargs) -> float:
        """
        Increase cwnd on successful ACK.

        Slow start: cwnd += 1 per ACK
        Congestion avoidance: cwnd += 1/cwnd per ACK (~ 1 MSS per RTT)
        """
        if self.cwnd < self.ssthresh:
            # Slow start: exponential growth
            self.cwnd += 1.0
            self.in_slow_start = True
        else:
            # Congestion avoidance: linear growth
            self.cwnd += 1.0 / self.cwnd
            self.in_slow_start = False

        return self.cwnd

    def on_loss(self, **kwargs) -> float:
        """
        Multiplicative decrease on loss.

        cwnd = cwnd / 2
        ssthresh = cwnd
        """
        self.ssthresh = max(2.0, self.cwnd / 2.0)
        self.cwnd = self.ssthresh
        self.in_slow_start = False
        return self.cwnd

    def reset(self) -> None:
        """Reset to initial state"""
        self.cwnd = self.initial_cwnd
        self.ssthresh = self.initial_ssthresh
        self.in_slow_start = True


class CubicCC(CongestionControlAlgorithm):
    """
    TCP Cubic: Modern congestion control (default in Linux)

    Uses a cubic function to scale cwnd growth, with:
    - Fast recovery after loss
    - Concave phase (catch up to Wmax)
    - Convex phase (probe for more bandwidth)
    - TCP-friendly region (compete fairly with Reno)

    Reference: CUBIC: A New TCP-Friendly High-Speed TCP Variant
    (Sangtae Ha, Injong Rhee, Lisong Xu)
    """

    def __init__(
        self,
        initial_cwnd: float = 10.0,
        C: float = 0.4,  # Cubic scaling constant
        beta: float = 0.7,  # Multiplicative decrease factor
    ):
        super().__init__(initial_cwnd)
        self.C = C
        self.beta = beta

        self.wmax = 0.0  # Window size before last reduction
        self.epoch_start = 0.0  # Time when current epoch started
        self.origin_point = 0.0  # Origin point of cubic function
        self.K = 0.0  # Time period for cubic function
        self.current_time = 0.0
        self.ack_count = 0

    def on_ack(self, rtt: float, **kwargs) -> float:
        """
        Cubic window increase.

        W_cubic(t) = C * (t - K)^3 + W_max

        where K = (W_max * beta / C)^(1/3)
        """
        self.current_time += rtt / 1000.0  # Convert to seconds
        self.ack_count += 1

        if self.epoch_start == 0:
            self.epoch_start = self.current_time
            if self.wmax <= self.cwnd:
                self.K = 0
                self.origin_point = self.cwnd
            else:
                self.K = ((self.wmax - self.cwnd) / self.C) ** (1.0 / 3.0)
                self.origin_point = self.wmax

        # Time since epoch start
        t = self.current_time - self.epoch_start

        # Cubic increase
        target = self.origin_point + self.C * ((t - self.K) ** 3)

        # Calculate increment
        if target > self.cwnd:
            # Convex region or concave region
            cnt = self.cwnd / (target - self.cwnd)
        else:
            # TCP-friendly region
            cnt = 100 * self.cwnd

        # Update cwnd
        if self.ack_count > cnt:
            self.cwnd += 1.0
            self.ack_count = 0

        return self.cwnd

    def on_loss(self, **kwargs) -> float:
        """
        Multiplicative decrease on loss.

        cwnd = cwnd * beta
        """
        self.wmax = self.cwnd
        self.cwnd = self.cwnd * self.beta
        self.epoch_start = 0.0
        self.ack_count = 0
        return self.cwnd

    def reset(self) -> None:
        """Reset to initial state"""
        self.cwnd = self.initial_cwnd
        self.wmax = 0.0
        self.epoch_start = 0.0
        self.origin_point = 0.0
        self.K = 0.0
        self.current_time = 0.0
        self.ack_count = 0


class BBRCC(CongestionControlAlgorithm):
    """
    BBR (Bottleneck Bandwidth and RTT): Delay-based congestion control

    BBR operates in different states:
    - Startup: Probe for bandwidth (exponential growth)
    - Drain: Drain queue built up during startup
    - ProbeBW: Cycle pacing gain to probe for more bandwidth
    - ProbeRTT: Periodically reduce cwnd to measure min RTT

    This is a simplified implementation focusing on core concepts.

    Reference: BBR: Congestion-Based Congestion Control
    (Neal Cardwell, Yuchung Cheng, et al.)
    """

    # States
    STARTUP = 0
    DRAIN = 1
    PROBE_BW = 2
    PROBE_RTT = 3

    # Pacing gains for different states
    HIGH_GAIN = 2.89  # For startup
    DRAIN_GAIN = 1.0 / HIGH_GAIN

    def __init__(self, initial_cwnd: float = 10.0, probe_rtt_interval: float = 10.0):
        super().__init__(initial_cwnd)
        self.probe_rtt_interval = probe_rtt_interval

        # Bandwidth and RTT estimates
        self.btlbw = 0.0  # Bottleneck bandwidth estimate
        self.rtprop = float('inf')  # Round-trip propagation time
        self.rtprop_stamp = 0.0  # Time when rtprop was last updated

        # State machine
        self.state = self.STARTUP
        self.pacing_gain = self.HIGH_GAIN
        self.cwnd_gain = self.HIGH_GAIN

        # Tracking
        self.current_time = 0.0
        self.round_count = 0
        self.round_start = True
        self.prior_cwnd = 0

        # Moving windows for max bw
        self.bw_samples = []

        # ProbeBW state
        self.cycle_index = 0
        self.cycle_stamp = 0.0
        self.pacing_gains_cycle = [1.25, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    def on_ack(self, rtt: float, throughput: float = 0.0, **kwargs) -> float:
        """
        Update BBR state and cwnd based on ACK.

        Args:
            rtt: Current RTT measurement
            throughput: Current throughput estimate (Mbps)
        """
        self.current_time += rtt / 1000.0

        # Update RTprop (minimum RTT)
        if rtt < self.rtprop:
            self.rtprop = rtt
            self.rtprop_stamp = self.current_time

        # Update bottleneck bandwidth estimate
        if throughput > 0:
            self.bw_samples.append(throughput)
            if len(self.bw_samples) > 10:
                self.bw_samples.pop(0)
            self.btlbw = max(self.bw_samples) if self.bw_samples else throughput

        # State machine
        if self.state == self.STARTUP:
            self._update_startup()
        elif self.state == self.DRAIN:
            self._update_drain()
        elif self.state == self.PROBE_BW:
            self._update_probe_bw()
        elif self.state == self.PROBE_RTT:
            self._update_probe_rtt()

        # Check for ProbeRTT
        if (self.state != self.PROBE_RTT and
            self.current_time - self.rtprop_stamp > self.probe_rtt_interval):
            self._enter_probe_rtt()

        # Calculate target cwnd
        # cwnd = BDP * gain = (btlbw * rtprop) * gain
        if self.btlbw > 0 and self.rtprop < float('inf'):
            # BDP in packets (assuming 1500 byte packets)
            bdp = (self.btlbw * 1e6 * self.rtprop / 1000.0) / (1500 * 8)
            target_cwnd = max(4.0, bdp * self.cwnd_gain)
            self.cwnd = target_cwnd
        else:
            # No estimate yet, use slow start
            self.cwnd += 1.0

        self.cwnd = max(4.0, self.cwnd)
        return self.cwnd

    def _update_startup(self) -> None:
        """Startup phase: probe for bandwidth"""
        # Check if we've reached full bandwidth
        if len(self.bw_samples) >= 3:
            # If bandwidth hasn't increased by 25% in 3 rounds, exit startup
            recent_growth = self.bw_samples[-1] / max(self.bw_samples[-3], 1e-6)
            if recent_growth < 1.25:
                self.state = self.DRAIN
                self.pacing_gain = self.DRAIN_GAIN
                self.cwnd_gain = self.DRAIN_GAIN

    def _update_drain(self) -> None:
        """Drain phase: drain queue built during startup"""
        # Check if queue is drained (in-flight <= BDP)
        if self.btlbw > 0 and self.rtprop < float('inf'):
            bdp = (self.btlbw * 1e6 * self.rtprop / 1000.0) / (1500 * 8)
            if self.cwnd <= bdp:
                self._enter_probe_bw()

    def _enter_probe_bw(self) -> None:
        """Enter ProbeBW phase"""
        self.state = self.PROBE_BW
        self.cycle_index = 0
        self.cycle_stamp = self.current_time
        self.pacing_gain = self.pacing_gains_cycle[0]
        self.cwnd_gain = 2.0  # Keep cwnd high

    def _update_probe_bw(self) -> None:
        """ProbeBW phase: cycle through pacing gains"""
        # Check if we should advance to next cycle
        rtprop_sec = self.rtprop / 1000.0 if self.rtprop < float('inf') else 0.1
        if self.current_time - self.cycle_stamp > rtprop_sec:
            self.cycle_index = (self.cycle_index + 1) % len(self.pacing_gains_cycle)
            self.cycle_stamp = self.current_time
            self.pacing_gain = self.pacing_gains_cycle[self.cycle_index]

    def _enter_probe_rtt(self) -> None:
        """Enter ProbeRTT phase"""
        self.state = self.PROBE_RTT
        self.prior_cwnd = self.cwnd
        self.cwnd = 4.0  # Reduce to minimum
        self.rtprop_stamp = self.current_time

    def _update_probe_rtt(self) -> None:
        """ProbeRTT phase: maintain low cwnd to get RTT measurement"""
        # Stay in ProbeRTT for at least one RTT
        rtprop_sec = self.rtprop / 1000.0 if self.rtprop < float('inf') else 0.1
        if self.current_time - self.rtprop_stamp > rtprop_sec:
            if self.prior_cwnd > 0:
                self._enter_probe_bw()

    def on_loss(self, **kwargs) -> float:
        """
        BBR doesn't react strongly to single losses.

        Persistent loss might trigger state changes, but we keep it simple.
        """
        # Reduce cwnd slightly
        self.cwnd = max(4.0, self.cwnd * 0.9)
        return self.cwnd

    def reset(self) -> None:
        """Reset to initial state"""
        self.cwnd = self.initial_cwnd
        self.btlbw = 0.0
        self.rtprop = float('inf')
        self.rtprop_stamp = 0.0
        self.state = self.STARTUP
        self.pacing_gain = self.HIGH_GAIN
        self.cwnd_gain = self.HIGH_GAIN
        self.current_time = 0.0
        self.bw_samples = []
        self.cycle_index = 0
        self.cycle_stamp = 0.0


def evaluate_baseline(
    algorithm: CongestionControlAlgorithm,
    env,
    num_episodes: int = 10,
) -> Dict[str, float]:
    """
    Evaluate a baseline algorithm on an environment.

    Args:
        algorithm: Congestion control algorithm to evaluate
        env: Gym environment
        num_episodes: Number of episodes to run

    Returns:
        Dictionary with average metrics
    """
    total_rewards = []
    total_throughputs = []
    total_rtts = []
    total_losses = []

    for episode in range(num_episodes):
        algorithm.reset()
        obs = env.reset()
        episode_reward = 0
        episode_throughput = []
        episode_rtt = []
        episode_loss = []

        done = False
        while not done:
            # Get current cwnd from algorithm
            current_cwnd = algorithm.get_cwnd()

            # Map to action (find closest multiplier to achieve target cwnd)
            # This is a simplified mapping
            current_env_cwnd = env.cwnd
            if current_env_cwnd > 0:
                target_multiplier = current_cwnd / current_env_cwnd
                # Find closest action
                action = np.argmin(
                    np.abs(env.ACTION_MULTIPLIERS - target_multiplier)
                )
            else:
                action = 3  # No change

            obs, reward, done, info = env.step(action)
            episode_reward += reward

            metrics = info['metrics']
            episode_throughput.append(metrics['throughput'])
            episode_rtt.append(metrics['rtt'])
            episode_loss.append(metrics['loss_rate'])

            # Update algorithm based on outcome
            if metrics['packets_lost'] > 0:
                algorithm.on_loss()
            else:
                algorithm.on_ack(
                    rtt=metrics['rtt'],
                    throughput=metrics['throughput']
                )

        total_rewards.append(episode_reward)
        total_throughputs.append(np.mean(episode_throughput))
        total_rtts.append(np.mean(episode_rtt))
        total_losses.append(np.mean(episode_loss))

    return {
        'avg_reward': np.mean(total_rewards),
        'std_reward': np.std(total_rewards),
        'avg_throughput': np.mean(total_throughputs),
        'avg_rtt': np.mean(total_rtts),
        'avg_loss': np.mean(total_losses),
    }


if __name__ == '__main__':
    # Test baseline algorithms
    from network_simulator import NetworkConfig
    from network_env import CongestionControlEnv

    print("Testing Baseline Algorithms...")

    config = NetworkConfig(
        bandwidth_mbps=100,
        base_rtt_ms=50,
        buffer_size_packets=100,
        loss_rate=0.01
    )

    env = CongestionControlEnv(
        network_config=config,
        episode_length=100,
        num_competing_flows=0
    )

    algorithms = {
        'Reno': RenoCC(),
        'Cubic': CubicCC(),
        'BBR': BBRCC(),
    }

    for name, algo in algorithms.items():
        print(f"\nEvaluating {name}...")
        results = evaluate_baseline(algo, env, num_episodes=5)
        print(f"  Avg Reward: {results['avg_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"  Avg Throughput: {results['avg_throughput']:.2f} Mbps")
        print(f"  Avg RTT: {results['avg_rtt']:.2f} ms")
        print(f"  Avg Loss: {results['avg_loss']:.4f}")
