# Two-Stage ZINB Mixed Effects Model for Longitudinal Microbiome Data

This project implements the two-stage mixed effects model approach for analyzing longitudinal zero-inflated microbiome count data, as described in:

> **Wang, J., Reyes-Gibby, C. C., & Shete, S. (2021).** An Approach to Analyze Longitudinal Zero-Inflated Microbiome Count Data Using Two-Stage Mixed Effects Models. *Statistics in Biosciences*, 13, 267-290.
> https://doi.org/10.1007/s12561-020-09295-y

## Overview

The two-stage approach addresses the challenge of associating longitudinal temporal patterns in zero-inflated microbial abundance with clinical outcomes. It consists of:

### Stage 1: Zero-Inflated Negative Binomial (ZINB) Mixed Effects Model

Models the longitudinal microbiome count data as a function of time:

**NB component:**
```
log(μ_ij) = offset_ij + a₀ + a_i0 + (a₁ + a_i1) × t_ij
```

**Logistic component (for structural zeros):**
- Simplified: `logit(π_ij) = ã₀` (constant)
- Extended: `logit(π_ij) = ã₀ + ã_i0` (with random intercept)

Where:
- `a₀, a₁` are fixed effects
- `a_i0, a_i1` are patient-specific random intercepts and slopes
- `ã₀, ã_i0` are fixed and random effects for the zero-inflation component

### Stage 2: Regression Models for Outcomes

Uses the estimated random effects to predict clinical outcomes:

**For continuous outcomes (Linear regression):**
```
Y_i = β₀ + β₁â_i0 + β₂â_i1 + [β₃ã̂_i0] + γᵀZ_i + ε_i
```

**For time-to-event outcomes (Semiparametric AFT):**
```
log(E_i) = β₀ + β₁â_i0 + β₂â_i1 + [β₃ã̂_i0] + γᵀZ_i + ε_i
```

## Project Structure

```
zinb_two_stage/
├── src/
│   ├── models/
│   │   ├── zinb_mixed.py         # Stage 1: ZINB Mixed Effects Model
│   │   └── stage2_regression.py  # Stage 2: Linear/AFT regression
│   ├── simulation/
│   │   ├── data_generator.py     # Simulation data generator
│   │   ├── runner.py             # Original simulation runner
│   │   └── runner_optimized.py   # ⚡ Optimized parallel runner
│   └── utils/
│       ├── distributions.py      # ZINB distribution utilities
│       └── statistics.py         # Statistical utilities
├── results/                      # Output directory for results
├── tests/                        # Unit tests
├── main.py                       # Original main entry
├── main_optimized.py             # ⚡ Optimized main entry
├── demo.py                       # Quick demonstration script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Run the Demo

For a quick demonstration of the two-stage model:

```bash
python demo.py
```

This will:
1. Generate simulated longitudinal ZINB data
2. Fit the Stage 1 ZINB mixed effects model
3. Fit the Stage 2 regression model
4. Display results and comparisons with true values

### Reproduce Paper Tables

To reproduce the simulation results from the paper:

```bash
# Run all tables (with fewer replicates for speed)
python main.py --n-replicates 50

# Run specific table
python main.py --table 1 --n-replicates 50

# Full reproduction (500 replicates as in paper)
python main.py --n-replicates 500
```

## ⚡ Performance Optimization

**Problem**: Full simulation (500 reps × all scenarios) takes 100+ hours.

**Solution**: Use `main_optimized.py` with multiple speedup strategies:

### Optimization Modes

```bash
# Quick validation (< 5 min) - verify code works
python main_optimized.py --mode quick

# Benchmark your system's parallel speedup
python main_optimized.py --mode benchmark

# Standard optimized run (~1-2 hours for Table 1)
python main_optimized.py --mode standard

# Full reproduction with optimizations
python main_optimized.py --mode full --n-replicates 500
```

### Custom Settings

```bash
# Control parallelization
python main_optimized.py --table 1 --workers 8 --n-replicates 200

# Disable early stopping for exact replication
python main_optimized.py --table 1 --n-replicates 100 --no-early-stop
```

### Speedup Strategies

| Strategy | Speedup | Description |
|----------|---------|-------------|
| **Parallel Processing** | 4-16x | Uses all CPU cores |
| **Early Stopping** | 2-5x | Stops when estimates converge |
| **Reduced Iterations** | 1.5-2x | Fewer Stage 1 optimization steps |
| **Batch Processing** | 1.2x | Better memory management |

### Expected Performance

| Mode | Time | Accuracy |
|------|------|----------|
| Quick validation | ~5 min | Low (for testing) |
| Standard (100 reps) | ~30 min | Good |
| Full (500 reps) | ~10-20 hours | High (paper-quality) |

### Optional Dependencies for Maximum Speed

```bash
# Install Numba for JIT compilation (2-3x faster numerics)
pip install numba

# Install joblib for better parallelization
pip install joblib
```

Available tables:
- **Table 1**: Simplified ZINB, continuous outcome
- **Table 3**: Extended ZINB, continuous outcome
- **Table 4**: Simplified ZINB, time-to-event outcome
- **Table 5**: Extended ZINB, time-to-event outcome

## Usage Example

```python
from src.simulation.data_generator import DataSimulator, SimulationConfig
from src.models.zinb_mixed import ZINBMixedModel
from src.models.stage2_regression import LinearRegressionStage2

# Configure simulation
config = SimulationConfig(
    n_patients=100,
    n_visits=4,
    pi_structural=0.3,  # 30% structural zeros
    beta_1=0.3,         # Effect of random intercept
    beta_2=0.5          # Effect of random slope
)

# Generate data
simulator = DataSimulator(config, model_type='simplified')
data = simulator.generate_full_dataset(outcome_type='continuous')

# Stage 1: Fit ZINB Mixed Model
stage1 = ZINBMixedModel(model_type='simplified')
stage1.fit(
    X=data['X'],
    time=data['time'],
    offset=data['offset'],
    patient_ids=data['patient_id']
)

# Get random effects
random_effects = stage1.get_random_effects()

# Stage 2: Fit Linear Regression
stage2 = LinearRegressionStage2(use_jackknife=True)
stage2.fit(
    Y=data['Y'],
    random_intercept_nb=random_effects['intercept_nb'],
    random_slope_nb=random_effects['slope_nb']
)

# View results
print(stage1.summary())
print(stage2.summary())
```

## Key Features

- **Two ZINB model variants**: Simplified (constant zero-inflation) and Extended (random intercept for zeros)
- **Two outcome types**: Continuous (linear regression) and Time-to-event (semiparametric AFT)
- **Jackknife standard errors**: Accounts for uncertainty in random effect estimates
- **Kaplan-Meier weights**: Handles censoring in time-to-event outcomes
- **Comprehensive simulation framework**: Reproduces all main simulation scenarios from the paper

## Simulation Parameters

The simulation follows the paper's protocol:
- **N**: 500 patients (continuous) or 600 patients (time-to-event)
- **M**: 4 visits per patient (t = 0, 1, 2, 3)
- **Random effects**: a_i0, a_i1 ~ N(0, 0.5²)
- **Fixed effects**: a₀ = a₁ = 0.3
- **Dispersion**: k ~ Uniform(1, 2)
- **Structural zero proportions**: 10%, 30%, 60%, 90%
- **β₁ values**: 0, 0.1, 0.3, 0.5, 0.8
- **Censoring rates**: ~10%, ~20%, ~30%

## References

1. Wang, J., Reyes-Gibby, C. C., & Shete, S. (2021). An Approach to Analyze Longitudinal Zero-Inflated Microbiome Count Data Using Two-Stage Mixed Effects Models. Statistics in Biosciences, 13, 267-290.

2. Brooks, M. E., et al. (2017). glmmTMB balances speed and flexibility among packages for zero-inflated generalized linear mixed modeling. The R Journal, 9(2), 378-400.

## License

This implementation is for educational and research purposes.

## Notes

- The paper uses the R package `glmmTMB` for Stage 1. This Python implementation provides equivalent functionality using optimization-based fitting.
- For small sample sizes or extreme zero proportions (>80%), convergence may be challenging.
- Standard errors from Stage 2 are computed using Jackknife resampling as recommended in the paper.
