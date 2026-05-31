#!/usr/bin/env python3
"""
Quick Demo: Two-Stage ZINB Mixed Effects Model

This script demonstrates the complete workflow of the two-stage approach
for analyzing longitudinal zero-inflated microbiome count data.

Based on: Wang, Reyes-Gibby & Shete (2021) Statistics in Biosciences
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.simulation.data_generator import DataSimulator, SimulationConfig
from src.models.zinb_mixed import ZINBMixedModel
from src.models.stage2_regression import LinearRegressionStage2, SemiparametricAFTStage2


def run_demo():
    """Run a single demonstration of the two-stage model."""
    
    print("=" * 70)
    print("Two-Stage ZINB Mixed Effects Model - Demo")
    print("=" * 70)
    
    # =========================================================================
    # Step 1: Generate Simulated Data
    # =========================================================================
    print("\n[Step 1] Generating simulated longitudinal ZINB data...")
    
    # Configuration similar to paper's simulation
    config = SimulationConfig(
        n_patients=100,      # Number of patients
        n_visits=4,          # Number of visits per patient
        a0=0.3,              # Fixed intercept (NB component)
        a1=0.3,              # Fixed slope (NB component)
        sigma_a0=0.5,        # SD of random intercept
        sigma_a1=0.5,        # SD of random slope
        pi_structural=0.3,   # 30% structural zeros
        beta_0=0.0,          # Intercept for outcome model
        beta_1=0.3,          # Effect of random intercept on outcome
        beta_2=0.5,          # Effect of random slope on outcome
        sigma_epsilon=0.5,   # Error SD
        seed=42
    )
    
    # Generate data (simplified ZINB model)
    simulator = DataSimulator(config, model_type='simplified')
    data = simulator.generate_full_dataset(outcome_type='continuous')
    
    print(f"  - Generated {config.n_patients} patients × {config.n_visits} visits")
    print(f"  - Total observations: {len(data['X'])}")
    print(f"  - Proportion of zeros: {np.mean(data['X'] == 0):.1%}")
    print(f"  - Mean count (non-zero): {np.mean(data['X'][data['X'] > 0]):.1f}")
    
    # Show data structure
    print("\n  Data structure:")
    print(f"  - X (counts): shape {data['X'].shape}, range [{data['X'].min()}, {data['X'].max()}]")
    print(f"  - time: {np.unique(data['time'])}")
    print(f"  - Y (outcome): shape {data['Y'].shape}, mean = {np.mean(data['Y']):.3f}")
    
    # =========================================================================
    # Step 2: Fit Stage 1 Model (ZINB Mixed Effects)
    # =========================================================================
    print("\n" + "-" * 70)
    print("[Step 2] Fitting Stage 1: ZINB Mixed Effects Model")
    print("-" * 70)
    
    stage1 = ZINBMixedModel(model_type='simplified', max_iter=50, verbose=False)
    stage1.fit(
        X=data['X'],
        time=data['time'],
        offset=data['offset'],
        patient_ids=data['patient_id']
    )
    
    print("\n" + stage1.summary())
    
    # Compare with true values
    fixed_effects = stage1.get_fixed_effects()
    print("\nComparison with true values:")
    print(f"  a0: true = {config.a0:.3f}, estimated = {fixed_effects['a0']:.3f}")
    print(f"  a1: true = {config.a1:.3f}, estimated = {fixed_effects['a1']:.3f}")
    
    # Get random effects
    random_effects = stage1.get_random_effects()
    
    # Compare random effects with true values
    true_re = data['random_effects']
    corr_intercept = np.corrcoef(true_re['a_i0'], random_effects['intercept_nb'])[0, 1]
    corr_slope = np.corrcoef(true_re['a_i1'], random_effects['slope_nb'])[0, 1]
    
    print(f"\nRandom effects correlation with true values:")
    print(f"  Random intercept: r = {corr_intercept:.3f}")
    print(f"  Random slope: r = {corr_slope:.3f}")
    
    # =========================================================================
    # Step 3: Fit Stage 2 Model (Linear Regression)
    # =========================================================================
    print("\n" + "-" * 70)
    print("[Step 3] Fitting Stage 2: Linear Regression for Continuous Outcome")
    print("-" * 70)
    
    stage2 = LinearRegressionStage2(use_jackknife=True)
    stage2.fit(
        Y=data['Y'],
        random_intercept_nb=random_effects['intercept_nb'],
        random_slope_nb=random_effects['slope_nb']
    )
    
    print("\n" + stage2.summary())
    
    # Compare with true values
    coefs = stage2.get_coefficients()
    print("\nComparison with true values:")
    print(f"  beta_0: true = {config.beta_0:.3f}, estimated = {coefs['beta_0'][0]:.3f}")
    print(f"  beta_1: true = {config.beta_1:.3f}, estimated = {coefs['beta_1'][0]:.3f}")
    print(f"  beta_2: true = {config.beta_2:.3f}, estimated = {coefs['beta_2'][0]:.3f}")
    
    # =========================================================================
    # Step 4: Demonstrate Time-to-Event Outcome
    # =========================================================================
    print("\n" + "=" * 70)
    print("[Step 4] Demonstrating Time-to-Event Outcome Analysis")
    print("=" * 70)
    
    # Generate time-to-event data
    config_tte = SimulationConfig(
        n_patients=100,
        n_visits=4,
        a0=0.3, a1=0.3,
        sigma_a0=0.5, sigma_a1=0.5,
        pi_structural=0.3,
        beta_0=2.5,  # For log(time)
        beta_1=0.3, beta_2=0.5,
        sigma_epsilon=0.5,
        censoring_rate=0.2,
        seed=123
    )
    
    simulator_tte = DataSimulator(config_tte, model_type='simplified')
    data_tte = simulator_tte.generate_full_dataset(outcome_type='time_to_event')
    
    print(f"\n  Generated time-to-event data:")
    print(f"  - Censoring percentage: {1 - np.mean(data_tte['delta']):.1%}")
    print(f"  - Median survival time: {np.median(data_tte['Y']):.2f}")
    
    # Fit Stage 1
    stage1_tte = ZINBMixedModel(model_type='simplified', max_iter=50, verbose=False)
    stage1_tte.fit(
        X=data_tte['X'],
        time=data_tte['time'],
        offset=data_tte['offset'],
        patient_ids=data_tte['patient_id']
    )
    
    re_tte = stage1_tte.get_random_effects()
    
    # Fit Stage 2 (AFT model)
    stage2_tte = SemiparametricAFTStage2(use_jackknife=True)
    stage2_tte.fit(
        time=data_tte['Y'],
        event=data_tte['delta'],
        random_intercept_nb=re_tte['intercept_nb'],
        random_slope_nb=re_tte['slope_nb']
    )
    
    print("\n" + stage2_tte.summary())
    
    # Compare with true values
    coefs_tte = stage2_tte.get_coefficients()
    print("\nComparison with true values:")
    print(f"  beta_0: true = {config_tte.beta_0:.3f}, estimated = {coefs_tte['beta_0'][0]:.3f}")
    print(f"  beta_1: true = {config_tte.beta_1:.3f}, estimated = {coefs_tte['beta_1'][0]:.3f}")
    print(f"  beta_2: true = {config_tte.beta_2:.3f}, estimated = {coefs_tte['beta_2'][0]:.3f}")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    print("""
This demonstration showed the two-stage ZINB mixed effects model:

Stage 1: Fits a Zero-Inflated Negative Binomial mixed effects model to
         longitudinal microbiome count data, extracting patient-specific
         random intercepts and slopes that summarize temporal patterns.

Stage 2: Uses the estimated random effects as predictors in a regression
         model to assess their association with clinical outcomes:
         - Linear regression for continuous outcomes
         - Semiparametric AFT model for time-to-event outcomes

For full simulation studies reproducing the paper's tables, run:
    python main.py --n-replicates 50 --table 1

See README.md for more details.
""")


if __name__ == '__main__':
    run_demo()
