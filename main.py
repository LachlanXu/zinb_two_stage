#!/usr/bin/env python3
"""
Main entry point for reproducing simulation results from:

"An Approach to Analyze Longitudinal Zero-Inflated Microbiome Count Data 
Using Two-Stage Mixed Effects Models"
Wang, Reyes-Gibby & Shete (2021) Statistics in Biosciences

This script reproduces Tables 1-5 from the paper.
"""

import sys
import os
import argparse
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.simulation.runner import (
    run_table1_simulation,
    run_table3_simulation,
    run_table4_simulation,
    run_table5_simulation,
    SimulationRunner
)
from src.simulation.data_generator import SimulationConfig


def format_table1(df: pd.DataFrame) -> str:
    """Format results as Table 1."""
    lines = [
        "=" * 100,
        "Table 1: Results for continuous outcomes (Simplified ZINB model)",
        "=" * 100,
        "",
        f"{'a0':>6} {'a1':>6} {'β0':>6} {'β1':>6} {'β2':>6} {'Zero':>6} "
        f"{'â0':>8} {'â1':>8} {'β̂0':>8} {'β̂1':>8} {'95% cov':>8} {'β̂2':>8} {'95% cov':>8}",
        f"{'':>6} {'':>6} {'':>6} {'':>6} {'':>6} {'Prop':>6} "
        f"{'':>8} {'':>8} {'':>8} {'':>8} {'for β̂1':>8} {'':>8} {'for β̂2':>8}",
        "-" * 100
    ]
    
    for _, row in df.iterrows():
        line = (f"{row.get('a0_true', 0.3):>6.1f} {row.get('a1_true', 0.3):>6.1f} "
                f"{row.get('beta_0_true', 0):>6.1f} {row.get('beta_1_true', 0):>6.1f} "
                f"{row.get('beta_2_true', 0):>6.1f} {row.get('zero_prop', 0)*100:>5.0f}% "
                f"{row.get('a0_hat_mean', np.nan):>8.3f} {row.get('a1_hat_mean', np.nan):>8.3f} "
                f"{row.get('beta_0_hat_mean', np.nan):>8.3f} {row.get('beta_1_hat_mean', np.nan):>8.3f} "
                f"{row.get('cov_beta1', np.nan):>8.3f} {row.get('beta_2_hat_mean', np.nan):>8.3f} "
                f"{row.get('cov_beta2', np.nan):>8.3f}")
        lines.append(line)
    
    lines.append("=" * 100)
    return "\n".join(lines)


def format_table3(df: pd.DataFrame) -> str:
    """Format results as Table 3."""
    lines = [
        "=" * 120,
        "Table 3: Results for continuous outcomes (Extended ZINB model)",
        "=" * 120,
        "",
        f"{'a0':>5} {'a1':>5} {'ã0':>6} {'β0':>5} {'β1':>5} {'β2':>5} {'β3':>5} "
        f"{'â0':>7} {'â1':>7} {'ã̂0':>7} {'β̂0':>7} {'β̂1':>7} {'cov':>6} {'β̂2':>7} {'cov':>6} {'β̂3':>7} {'cov':>6}",
        "-" * 120
    ]
    
    for _, row in df.iterrows():
        line = (f"{0.3:>5.1f} {0.3:>5.1f} {0.405:>6.3f} "
                f"{row.get('beta_0_true', 0):>5.1f} {row.get('beta_1_true', 0):>5.1f} "
                f"{row.get('beta_2_true', 0):>5.1f} {row.get('beta_3_true', 0):>5.1f} "
                f"{row.get('a0_hat_mean', np.nan):>7.3f} {row.get('a1_hat_mean', np.nan):>7.3f} "
                f"{np.nan:>7.3f} "  # ã̂0 not directly tracked
                f"{row.get('beta_0_hat_mean', np.nan):>7.3f} {row.get('beta_1_hat_mean', np.nan):>7.3f} "
                f"{row.get('cov_beta1', np.nan):>6.3f} {row.get('beta_2_hat_mean', np.nan):>7.3f} "
                f"{row.get('cov_beta2', np.nan):>6.3f} {row.get('beta_3_hat_mean', np.nan):>7.3f} "
                f"{row.get('cov_beta3', np.nan):>6.3f}")
        lines.append(line)
    
    lines.append("=" * 120)
    return "\n".join(lines)


def format_table4(df: pd.DataFrame) -> str:
    """Format results as Table 4."""
    lines = [
        "=" * 110,
        "Table 4: Results for time-to-event outcomes (Simplified ZINB model)",
        "=" * 110,
        "",
        f"{'a0':>5} {'a1':>5} {'β0':>5} {'β1':>5} {'β2':>5} {'Zero':>6} {'CP':>6} "
        f"{'â0':>7} {'â1':>7} {'β̂0':>7} {'β̂1':>7} {'cov':>6} {'β̂2':>7} {'cov':>6}",
        f"{'':>5} {'':>5} {'':>5} {'':>5} {'':>5} {'Prop':>6} {'':>6} "
        f"{'':>7} {'':>7} {'':>7} {'':>7} {'β̂1':>6} {'':>7} {'β̂2':>6}",
        "-" * 110
    ]
    
    for _, row in df.iterrows():
        cp = row.get('censoring_pct', row.get('target_censor', 0))
        line = (f"{0.3:>5.1f} {0.3:>5.1f} "
                f"{row.get('beta_0_true', 2.5):>5.1f} {row.get('beta_1_true', 0):>5.1f} "
                f"{row.get('beta_2_true', 0):>5.1f} {row.get('zero_prop', 0.6)*100:>5.0f}% "
                f"{cp*100:>5.1f}% "
                f"{row.get('a0_hat_mean', np.nan):>7.3f} {row.get('a1_hat_mean', np.nan):>7.3f} "
                f"{row.get('beta_0_hat_mean', np.nan):>7.3f} {row.get('beta_1_hat_mean', np.nan):>7.3f} "
                f"{row.get('cov_beta1', np.nan):>6.3f} {row.get('beta_2_hat_mean', np.nan):>7.3f} "
                f"{row.get('cov_beta2', np.nan):>6.3f}")
        lines.append(line)
    
    lines.append("=" * 110)
    return "\n".join(lines)


def format_table5(df: pd.DataFrame) -> str:
    """Format results as Table 5."""
    lines = [
        "=" * 130,
        "Table 5: Results for time-to-event outcomes (Extended ZINB model)",
        "=" * 130,
        "",
        f"{'a0':>5} {'a1':>5} {'ã0':>6} {'β0':>5} {'β1':>5} {'β2':>5} {'β3':>5} {'CP':>6} "
        f"{'â0':>7} {'â1':>7} {'ã̂0':>7} {'β̂0':>7} {'β̂1':>7} {'cov':>6} {'β̂2':>7} {'cov':>6} {'β̂3':>7} {'cov':>6}",
        "-" * 130
    ]
    
    for _, row in df.iterrows():
        cp = row.get('censoring_pct', row.get('target_censor', 0))
        line = (f"{0.3:>5.1f} {0.3:>5.1f} {0.405:>6.3f} "
                f"{row.get('beta_0_true', 2.5):>5.1f} {row.get('beta_1_true', 0):>5.1f} "
                f"{row.get('beta_2_true', 0):>5.1f} {row.get('beta_3_true', 0):>5.1f} "
                f"{cp*100:>5.1f}% "
                f"{row.get('a0_hat_mean', np.nan):>7.3f} {row.get('a1_hat_mean', np.nan):>7.3f} "
                f"{np.nan:>7.3f} "
                f"{row.get('beta_0_hat_mean', np.nan):>7.3f} {row.get('beta_1_hat_mean', np.nan):>7.3f} "
                f"{row.get('cov_beta1', np.nan):>6.3f} {row.get('beta_2_hat_mean', np.nan):>7.3f} "
                f"{row.get('cov_beta2', np.nan):>6.3f} {row.get('beta_3_hat_mean', np.nan):>7.3f} "
                f"{row.get('cov_beta3', np.nan):>6.3f}")
        lines.append(line)
    
    lines.append("=" * 130)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce simulation results from Wang et al. (2021)"
    )
    parser.add_argument(
        '--table', type=int, choices=[1, 2, 3, 4, 5, 0],
        default=0,
        help="Which table to reproduce (0 = all tables)"
    )
    parser.add_argument(
        '--n-replicates', type=int, default=50,
        help="Number of simulation replicates (paper uses 500, default 50 for speed)"
    )
    parser.add_argument(
        '--output-dir', type=str, default='results',
        help="Directory to save results"
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    verbose = not args.quiet
    n_reps = args.n_replicates
    
    print("=" * 60)
    print("Two-Stage ZINB Mixed Effects Model - Simulation Study")
    print("Based on Wang, Reyes-Gibby & Shete (2021)")
    print("=" * 60)
    print(f"\nNumber of replicates: {n_reps}")
    print(f"Output directory: {output_dir}")
    print()
    
    results = {}
    
    # Run requested simulations
    if args.table == 0 or args.table == 1:
        print("\n" + "=" * 60)
        print("Running Table 1 simulations (Simplified ZINB, Continuous)")
        print("=" * 60)
        df1 = run_table1_simulation(n_replicates=n_reps, verbose=verbose)
        results['table1'] = df1
        
        # Save and display
        df1.to_csv(output_dir / 'table1_results.csv', index=False)
        print("\n" + format_table1(df1))
    
    if args.table == 0 or args.table == 3:
        print("\n" + "=" * 60)
        print("Running Table 3 simulations (Extended ZINB, Continuous)")
        print("=" * 60)
        df3 = run_table3_simulation(n_replicates=n_reps, verbose=verbose)
        results['table3'] = df3
        
        df3.to_csv(output_dir / 'table3_results.csv', index=False)
        print("\n" + format_table3(df3))
    
    if args.table == 0 or args.table == 4:
        print("\n" + "=" * 60)
        print("Running Table 4 simulations (Simplified ZINB, Time-to-Event)")
        print("=" * 60)
        df4 = run_table4_simulation(n_replicates=n_reps, verbose=verbose)
        results['table4'] = df4
        
        df4.to_csv(output_dir / 'table4_results.csv', index=False)
        print("\n" + format_table4(df4))
    
    if args.table == 0 or args.table == 5:
        print("\n" + "=" * 60)
        print("Running Table 5 simulations (Extended ZINB, Time-to-Event)")
        print("=" * 60)
        df5 = run_table5_simulation(n_replicates=n_reps, verbose=verbose)
        results['table5'] = df5
        
        df5.to_csv(output_dir / 'table5_results.csv', index=False)
        print("\n" + format_table5(df5))
    
    print("\n" + "=" * 60)
    print("Simulation completed!")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)
    
    return results


if __name__ == '__main__':
    main()
