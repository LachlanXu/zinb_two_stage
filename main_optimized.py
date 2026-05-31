#!/usr/bin/env python3
"""
Optimized Main Entry Point for ZINB Two-Stage Model Simulation

This version includes multiple performance optimizations:
1. Parallel processing using multiprocessing
2. Early stopping when estimates converge
3. Reduced model iterations
4. Configurable trade-offs between speed and accuracy

Usage:
    # Quick validation (< 5 minutes)
    python main_optimized.py --mode quick

    # Standard run with optimizations (~ 1-2 hours for all tables)
    python main_optimized.py --mode standard

    # Full reproduction (~ 10-20 hours)
    python main_optimized.py --mode full

    # Benchmark parallel speedup
    python main_optimized.py --mode benchmark

    # Custom settings
    python main_optimized.py --table 1 --n-replicates 100 --workers 8
"""

import argparse
import sys
import os
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.simulation.runner_optimized import (
    OptimizedSimulationRunner,
    run_table1_optimized,
    run_quick_validation,
    benchmark_speedup
)
from src.simulation.data_generator import SimulationConfig


def print_header():
    """Print program header."""
    print("=" * 70)
    print("  ZINB Two-Stage Mixed Effects Model - OPTIMIZED VERSION")
    print("  Reproducing Wang et al. (2021) Statistics in Biosciences")
    print("=" * 70)
    print()


def run_mode_quick():
    """Quick validation mode (< 5 minutes)."""
    print("🚀 Quick Validation Mode")
    print("-" * 50)
    print("Running minimal test to verify code correctness...")
    print()
    
    result = run_quick_validation(n_replicates=30, verbose=True)
    
    print()
    print("✅ Quick validation complete!")
    print()
    
    # Estimate full run time
    if result.get('replicates_per_second', 0) > 0:
        full_table1_scenarios = 15  # All Table 1 scenarios
        full_reps = 500
        est_hours = (full_table1_scenarios * full_reps / result['replicates_per_second']) / 3600
        print(f"📊 Estimated time for full Table 1 reproduction: {est_hours:.1f} hours")
        print(f"   (With early stopping, likely 50-70% of this)")


def run_mode_standard(args):
    """Standard optimized mode (1-2 hours total)."""
    print("📊 Standard Optimized Mode")
    print("-" * 50)
    print(f"Workers: {args.workers or 'auto'}")
    print(f"Early stopping: enabled")
    print(f"Target replicates: {args.n_replicates}")
    print()
    
    start_time = time.time()
    
    # Run Table 1 with optimizations
    print("\n" + "=" * 50)
    print("TABLE 1: Simplified ZINB, Continuous Outcome")
    print("=" * 50)
    
    df = run_table1_optimized(
        n_replicates=args.n_replicates,
        n_workers=args.workers,
        early_stopping=True,
        verbose=True
    )
    
    # Display results
    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print(df.to_string(index=False))
    
    # Save results
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"table1_optimized_{args.n_replicates}reps.csv"
    df.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")
    
    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed/60:.1f} minutes")


def run_mode_full(args):
    """Full reproduction mode."""
    print("🔬 Full Reproduction Mode")
    print("-" * 50)
    print(f"This will run {args.n_replicates} replicates for ALL scenarios")
    print("Expected time: 10-20 hours with parallelization")
    print()
    
    confirm = input("Continue? [y/N]: ")
    if confirm.lower() != 'y':
        print("Aborted.")
        return
    
    # Import original runner for full reproduction
    from src.simulation.runner import (
        run_table1_simulation,
        run_table3_simulation,
        run_table4_simulation,
        run_table5_simulation
    )
    
    start_time = time.time()
    
    tables = [
        ("Table 1", run_table1_simulation),
        ("Table 3", run_table3_simulation),
        ("Table 4", run_table4_simulation),
        ("Table 5", run_table5_simulation),
    ]
    
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    for name, func in tables:
        print(f"\n{'=' * 60}")
        print(f"Running {name}...")
        print(f"{'=' * 60}")
        
        df = func(n_replicates=args.n_replicates, verbose=True)
        
        output_file = output_dir / f"{name.lower().replace(' ', '_')}_full.csv"
        df.to_csv(output_file, index=False)
        print(f"Saved: {output_file}")
    
    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed/3600:.1f} hours")


def run_mode_benchmark():
    """Benchmark parallel speedup."""
    print("⏱️ Benchmarking Mode")
    print("-" * 50)
    print("Testing parallel vs sequential performance...")
    print()
    
    result = benchmark_speedup(n_replicates=20)
    
    print()
    print("=" * 50)
    print("Benchmark Complete")
    print("=" * 50)
    print(f"Your system achieves {result['speedup']:.1f}x speedup with parallelization")


def run_single_table(args):
    """Run a single table simulation."""
    table_num = args.table
    
    print(f"📊 Running Table {table_num}")
    print("-" * 50)
    
    runner = OptimizedSimulationRunner(
        n_replicates=args.n_replicates,
        n_workers=args.workers,
        use_parallel=True,
        early_stopping=not args.no_early_stop,
        verbose=True
    )
    
    # Define scenarios based on table
    if table_num == 1:
        scenarios = [
            (0.1, 0.0, 0.0, 'null'),
            (0.3, 0.0, 0.0, 'null'),
            (0.6, 0.0, 0.0, 'null'),
            (0.1, 0.3, 0.5, 'alt'),
            (0.3, 0.3, 0.5, 'alt'),
            (0.6, 0.3, 0.5, 'alt'),
            (0.6, 0.5, 0.5, 'alt'),
        ]
        model_type = 'simplified'
        outcome_type = 'continuous'
    elif table_num == 3:
        scenarios = [
            (0.6, 0.0, 0.0, 'null'),
            (0.6, 0.3, 0.5, 'alt'),
            (0.6, 0.5, 0.5, 'alt'),
        ]
        model_type = 'extended'
        outcome_type = 'continuous'
    elif table_num == 4:
        scenarios = [
            (0.3, 0.0, 0.0, 'null'),
            (0.6, 0.0, 0.0, 'null'),
            (0.6, 0.3, 0.5, 'alt'),
        ]
        model_type = 'simplified'
        outcome_type = 'time_to_event'
    elif table_num == 5:
        scenarios = [
            (0.6, 0.0, 0.0, 'null'),
            (0.6, 0.3, 0.5, 'alt'),
        ]
        model_type = 'extended'
        outcome_type = 'time_to_event'
    else:
        print(f"Error: Table {table_num} not implemented")
        return
    
    results = []
    start_time = time.time()
    
    for zero_prop, beta_1, beta_2, hypothesis in scenarios:
        config = SimulationConfig(
            n_patients=500 if table_num in [1, 3] else 600,
            n_visits=4,
            a0=0.3, a1=0.3,
            pi_structural=zero_prop,
            beta_0=0.0 if table_num in [1, 3] else 2.5,
            beta_1=beta_1,
            beta_2=beta_2
        )
        
        print(f"\nScenario: zero_prop={zero_prop}, β₁={beta_1}")
        summary = runner.run_simulation(config, model_type, outcome_type)
        summary['zero_prop'] = zero_prop
        summary['hypothesis'] = hypothesis
        results.append(summary)
    
    import pandas as pd
    df = pd.DataFrame(results)
    
    print("\n" + "=" * 60)
    print(f"TABLE {table_num} RESULTS")
    print("=" * 60)
    print(df.to_string(index=False))
    
    # Save
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"table{table_num}_optimized.csv"
    df.to_csv(output_file, index=False)
    print(f"\nSaved: {output_file}")
    
    elapsed = time.time() - start_time
    print(f"Time: {elapsed/60:.1f} minutes")


def main():
    parser = argparse.ArgumentParser(
        description="Optimized ZINB Two-Stage Model Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--mode', type=str, 
                       choices=['quick', 'standard', 'full', 'benchmark'],
                       help='Run mode: quick (validation), standard (optimized), '
                            'full (complete reproduction), benchmark (test speedup)')
    
    parser.add_argument('--table', type=int, choices=[1, 3, 4, 5],
                       help='Run specific table (1, 3, 4, or 5)')
    
    parser.add_argument('--n-replicates', type=int, default=100,
                       help='Number of simulation replicates (default: 100)')
    
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers (default: auto)')
    
    parser.add_argument('--no-early-stop', action='store_true',
                       help='Disable early stopping')
    
    args = parser.parse_args()
    
    print_header()
    
    # Determine what to run
    if args.mode == 'quick':
        run_mode_quick()
    elif args.mode == 'benchmark':
        run_mode_benchmark()
    elif args.mode == 'full':
        run_mode_full(args)
    elif args.mode == 'standard':
        run_mode_standard(args)
    elif args.table:
        run_single_table(args)
    else:
        # Default: show help and run quick validation
        parser.print_help()
        print("\n" + "-" * 50)
        print("Running quick validation by default...")
        print("-" * 50 + "\n")
        run_mode_quick()


if __name__ == "__main__":
    main()
