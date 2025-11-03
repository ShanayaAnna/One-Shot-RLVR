"""
Network Simulator for Congestion Control

Simulates network conditions including bandwidth, RTT, packet loss,
and queue dynamics for training congestion control agents.
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from collections import deque


@dataclass
class NetworkConfig:
    """Configuration for network conditions"""
    bandwidth_mbps: float  # Link bandwidth in Mbps
    base_rtt_ms: float  # Base propagation RTT in milliseconds
    buffer_size_packets: int  # Router buffer size
    loss_rate: float  # Random packet loss rate (0-1)
    max_cwnd: float = 1000.0  # Maximum congestion window
    min_cwnd: float = 1.0  # Minimum congestion window
    packet_size_bytes: int = 1500  # MTU size

    def __post_init__(self):
        """Validate configuration"""
        assert self.bandwidth_mbps > 0, "Bandwidth must be positive"
        assert self.base_rtt_ms > 0, "RTT must be positive"
        assert 0 <= self.loss_rate <= 1, "Loss rate must be in [0, 1]"
        assert self.buffer_size_packets > 0, "Buffer size must be positive"


class NetworkSimulator:
    """
    Simulates network dynamics for congestion control.

    This simulator models:
    - Bandwidth constraints
    - Queueing delays (based on buffer occupancy)
    - Packet loss (random + congestion-based)
    - RTT dynamics (base RTT + queueing delay)
    - Competing flows (optional)
    """

    def __init__(
        self,
        config: NetworkConfig,
        num_competing_flows: int = 0,
        seed: int = 42
    ):
        self.config = config
        self.num_competing_flows = num_competing_flows
        self.rng = np.random.default_rng(seed)

        # State tracking
        self.queue_size = 0.0  # Current queue occupancy in packets
        self.total_packets_sent = 0
        self.total_packets_lost = 0
        self.total_bytes_delivered = 0
        self.current_time = 0.0  # Simulation time in seconds

        # RTT history for gradient calculation
        self.rtt_history = deque(maxlen=10)

        # Throughput tracking
        self.throughput_window = deque(maxlen=100)  # Last 100 measurements

        # Competing flows (simplified model)
        self.competing_cwnd = np.ones(num_competing_flows) * 10.0

    def reset(self) -> None:
        """Reset simulator state"""
        self.queue_size = 0.0
        self.total_packets_sent = 0
        self.total_packets_lost = 0
        self.total_bytes_delivered = 0
        self.current_time = 0.0
        self.rtt_history.clear()
        self.throughput_window.clear()
        self.competing_cwnd = np.ones(self.num_competing_flows) * 10.0

    def step(
        self,
        cwnd: float,
        dt: float = 0.01
    ) -> Dict[str, float]:
        """
        Simulate one time step.

        Args:
            cwnd: Current congestion window (in packets)
            dt: Time step duration (seconds)

        Returns:
            Dictionary with network measurements:
                - rtt: Current RTT (ms)
                - loss_rate: Packet loss rate in this step
                - throughput: Achieved throughput (Mbps)
                - queue_occupancy: Normalized queue occupancy (0-1)
                - packets_lost: Number of packets lost in this step
        """
        # Clamp cwnd to valid range
        cwnd = np.clip(cwnd, self.config.min_cwnd, self.config.max_cwnd)

        # Calculate total sending rate (our flow + competing flows)
        competing_rate = np.sum(self.competing_cwnd)
        total_cwnd = cwnd + competing_rate

        # Calculate arrival rate (packets/second)
        # Simplified: cwnd packets per RTT
        current_rtt = self._get_current_rtt()
        arrival_rate = total_cwnd / (current_rtt / 1000.0)  # Convert RTT to seconds

        # Calculate service rate based on bandwidth
        service_rate = (self.config.bandwidth_mbps * 1e6) / (self.config.packet_size_bytes * 8)

        # Update queue size (basic fluid model)
        # Queue grows if arrival > service, shrinks otherwise
        queue_change = (arrival_rate - service_rate) * dt
        self.queue_size = max(0, self.queue_size + queue_change)

        # Calculate packet loss
        # Loss occurs from: (1) random loss, (2) buffer overflow
        packets_in_flight = cwnd
        random_loss = self.rng.random() < self.config.loss_rate
        buffer_overflow = self.queue_size > self.config.buffer_size_packets

        packets_lost = 0
        if random_loss or buffer_overflow:
            # Lose a portion of packets in flight
            loss_fraction = 0.1 if random_loss else 0.3
            packets_lost = max(1, int(packets_in_flight * loss_fraction))
            self.total_packets_lost += packets_lost

        # Clamp queue to buffer size
        if self.queue_size > self.config.buffer_size_packets:
            self.queue_size = self.config.buffer_size_packets

        # Calculate actual throughput achieved
        packets_delivered = min(cwnd, service_rate * dt)
        bytes_delivered = packets_delivered * self.config.packet_size_bytes
        throughput_mbps = (bytes_delivered * 8) / (dt * 1e6)

        self.total_packets_sent += int(cwnd)
        self.total_bytes_delivered += bytes_delivered
        self.throughput_window.append(throughput_mbps)

        # Update RTT measurement
        rtt = self._get_current_rtt()
        self.rtt_history.append(rtt)

        # Update simulation time
        self.current_time += dt

        # Update competing flows (simple AIMD)
        self._update_competing_flows(dt)

        # Calculate metrics
        loss_rate = packets_lost / max(1, packets_in_flight)
        queue_occupancy = self.queue_size / self.config.buffer_size_packets
        avg_throughput = np.mean(self.throughput_window) if self.throughput_window else 0

        return {
            'rtt': rtt,
            'loss_rate': loss_rate,
            'throughput': avg_throughput,
            'queue_occupancy': queue_occupancy,
            'packets_lost': packets_lost,
            'queue_size': self.queue_size,
            'cwnd': cwnd,
        }

    def _get_current_rtt(self) -> float:
        """
        Calculate current RTT including queueing delay.

        RTT = base_rtt + queueing_delay
        """
        # Queueing delay depends on queue size and service rate
        service_rate = (self.config.bandwidth_mbps * 1e6) / (self.config.packet_size_bytes * 8)
        queueing_delay_ms = (self.queue_size / max(1, service_rate)) * 1000

        return self.config.base_rtt_ms + queueing_delay_ms

    def get_rtt_gradient(self) -> float:
        """
        Calculate RTT gradient (rate of change).

        This is a key signal for detecting incipient congestion
        as emphasized in the Aurora paper.
        """
        if len(self.rtt_history) < 2:
            return 0.0

        # Simple linear regression on recent RTT values
        rtts = np.array(list(self.rtt_history))
        times = np.arange(len(rtts))

        # Calculate slope
        if len(rtts) > 1:
            gradient = (rtts[-1] - rtts[0]) / max(1, len(rtts) - 1)
        else:
            gradient = 0.0

        return gradient

    def _update_competing_flows(self, dt: float) -> None:
        """Update competing flows using simple AIMD"""
        if self.num_competing_flows == 0:
            return

        for i in range(self.num_competing_flows):
            # Simple AIMD: increase by 1 per RTT, decrease by half on loss
            if self.rng.random() < 0.01:  # Small probability of loss
                self.competing_cwnd[i] *= 0.5
            else:
                rtt_seconds = self.config.base_rtt_ms / 1000.0
                self.competing_cwnd[i] += dt / rtt_seconds

            self.competing_cwnd[i] = np.clip(
                self.competing_cwnd[i],
                1.0,
                self.config.max_cwnd
            )

    def get_stats(self) -> Dict[str, float]:
        """Get cumulative statistics"""
        total_loss_rate = (
            self.total_packets_lost / max(1, self.total_packets_sent)
        )
        avg_throughput = (
            (self.total_bytes_delivered * 8) / (self.current_time * 1e6)
            if self.current_time > 0 else 0
        )

        return {
            'total_packets_sent': self.total_packets_sent,
            'total_packets_lost': self.total_packets_lost,
            'total_loss_rate': total_loss_rate,
            'avg_throughput_mbps': avg_throughput,
            'simulation_time': self.current_time,
        }


def create_network_task_distribution(
    num_tasks: int = 100,
    seed: int = 42
) -> List[NetworkConfig]:
    """
    Create a diverse distribution of network conditions for meta-training.

    This generates network scenarios with varying:
    - Bandwidths (1 Mbps to 1 Gbps)
    - RTTs (10ms to 500ms)
    - Loss rates (0% to 5%)
    - Buffer sizes (10 to 1000 packets)

    Args:
        num_tasks: Number of different network scenarios to generate
        seed: Random seed for reproducibility

    Returns:
        List of NetworkConfig objects representing different scenarios
    """
    rng = np.random.default_rng(seed)
    configs = []

    for _ in range(num_tasks):
        # Sample bandwidth from log-uniform distribution (1 Mbps to 1 Gbps)
        bandwidth = 10 ** rng.uniform(0, 3)  # 10^0 to 10^3 Mbps

        # Sample RTT from uniform distribution (10ms to 500ms)
        rtt = rng.uniform(10, 500)

        # Sample loss rate (0% to 5%)
        loss_rate = rng.uniform(0, 0.05)

        # Sample buffer size based on bandwidth-delay product
        bdp_packets = (bandwidth * 1e6 * rtt / 1000) / (1500 * 8)
        buffer_size = int(rng.uniform(0.5, 2.0) * bdp_packets)
        buffer_size = max(10, min(1000, buffer_size))

        config = NetworkConfig(
            bandwidth_mbps=bandwidth,
            base_rtt_ms=rtt,
            buffer_size_packets=buffer_size,
            loss_rate=loss_rate,
        )
        configs.append(config)

    return configs


if __name__ == '__main__':
    # Test the simulator
    print("Testing Network Simulator...")

    config = NetworkConfig(
        bandwidth_mbps=100,
        base_rtt_ms=50,
        buffer_size_packets=100,
        loss_rate=0.01
    )

    sim = NetworkSimulator(config, num_competing_flows=2)
    sim.reset()

    cwnd = 10.0
    print(f"\nSimulating with cwnd={cwnd}")

    for step in range(100):
        metrics = sim.step(cwnd, dt=0.01)

        if step % 10 == 0:
            print(f"Step {step}: RTT={metrics['rtt']:.2f}ms, "
                  f"Loss={metrics['loss_rate']:.3f}, "
                  f"Throughput={metrics['throughput']:.2f}Mbps, "
                  f"Queue={metrics['queue_occupancy']:.3f}")

        # Simple increase cwnd
        if metrics['packets_lost'] == 0:
            cwnd += 0.1
        else:
            cwnd *= 0.5

    stats = sim.get_stats()
    print(f"\nFinal stats: {stats}")

    # Test task distribution
    print("\n\nTesting task distribution...")
    tasks = create_network_task_distribution(num_tasks=10)
    for i, task in enumerate(tasks[:5]):
        print(f"Task {i}: BW={task.bandwidth_mbps:.1f}Mbps, "
              f"RTT={task.base_rtt_ms:.1f}ms, "
              f"Loss={task.loss_rate:.3f}, "
              f"Buffer={task.buffer_size_packets} pkts")
