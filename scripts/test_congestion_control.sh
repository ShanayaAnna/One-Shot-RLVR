#!/bin/bash
# Quick test script for congestion control implementation

echo "=========================================="
echo "Testing Congestion Control Implementation"
echo "=========================================="

# Test network simulator
echo ""
echo "1. Testing Network Simulator..."
python -m envs.congestion_control.network_simulator

# Test environment
echo ""
echo "2. Testing Environment..."
python -m envs.congestion_control.network_env

# Test baselines
echo ""
echo "3. Testing Baseline Algorithms..."
python -m envs.congestion_control.baselines

# Test RLVR trainer (short version)
echo ""
echo "4. Testing RLVR Trainer..."
python -m envs.congestion_control.rlvr_trainer

echo ""
echo "=========================================="
echo "All tests completed!"
echo "=========================================="
echo ""
echo "To run full training:"
echo "  python scripts/train_congestion_control.py --num_iterations 100 --output_dir ./test_output"
echo ""
echo "To run evaluation:"
echo "  python scripts/eval_congestion_control.py --checkpoint ./test_output/final_model.pt"
