"""
Simulation Runner for Two-Stage ZINB Mixed Effects Model

Runs simulations to reproduce Tables 1-5 from the paper.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm
import warnings

from .data_generator import DataSimulator, SimulationConfig
from ..models.zinb_mixed import ZINBMixedModel
from ..models.stage2_regression import LinearRegressionStage2, SemiparametricAFTStage2
from ..utils.statistics import coverage_probability
from joblib import Parallel, delayed


@dataclass
class SimulationResult:
    """Store results from a single simulation replicate."""
    # Stage 1 estimates
    a0_hat: float
    a1_hat: float
    a0_tilde_hat: Optional[float] = None
    
    # Stage 2 estimates  
    beta_0_hat: float = None
    beta_1_hat: float = None
    beta_2_hat: float = None
    beta_3_hat: Optional[float] = None
    
    # Standard errors
    beta_1_se: float = None
    beta_2_se: float = None
    beta_3_se: Optional[float] = None
    
    # Convergence
    converged: bool = True
    
    # Additional info
    censoring_pct: Optional[float] = None


class SimulationRunner:
    """
    Run simulation studies to evaluate the two-stage ZINB mixed effects model.
    """
    
    def __init__(self, n_replicates: int = 500, verbose: bool = True):
        """
        Initialize simulation runner.
        
        Parameters
        ----------
        n_replicates : int
            Number of simulation replicates
        verbose : bool
            Show progress bar
        """
        self.n_replicates = n_replicates
        self.verbose = verbose
        
    def run_single_replicate(self, config: SimulationConfig, 
                             model_type: str = 'simplified',
                             outcome_type: str = 'continuous',
                             seed: Optional[int] = None) -> SimulationResult:
        """
        Run a single simulation replicate.
        
        Parameters
        ----------
        config : SimulationConfig
            Simulation configuration
        model_type : str
            'simplified' or 'extended'
        outcome_type : str
            'continuous' or 'time_to_event'
        seed : int, optional
            Random seed
            
        Returns
        -------
        SimulationResult
        """
        if seed is not None:
            config.seed = seed
            np.random.seed(seed)
        
        # Generate data
        simulator = DataSimulator(config, model_type)
        data = simulator.generate_full_dataset(outcome_type)
        
        # Fit Stage 1 model
        stage1_model = ZINBMixedModel(model_type=model_type, max_iter=100, verbose=False)
        
        try:
            stage1_model.fit(
                X=data['X'],
                time=data['time'],
                offset=data['offset'],
                patient_ids=data['patient_id']
            )
            converged = stage1_model.convergence_info.get('converged', False)
        except Exception as e:
            warnings.warn(f"Stage 1 fitting failed: {e}")
            return SimulationResult(
                a0_hat=np.nan, a1_hat=np.nan, converged=False
            )
        
        # Get random effects
        random_effects = stage1_model.get_random_effects()
        fixed_effects = stage1_model.get_fixed_effects()
        
        # Fit Stage 2 model
        if outcome_type == 'continuous':
            stage2_model = LinearRegressionStage2(use_jackknife=True)
            
            if model_type == 'simplified':
                stage2_model.fit(
                    Y=data['Y'],
                    random_intercept_nb=random_effects['intercept_nb'],
                    random_slope_nb=random_effects['slope_nb']
                )
            else:
                stage2_model.fit(
                    Y=data['Y'],
                    random_intercept_nb=random_effects['intercept_nb'],
                    random_slope_nb=random_effects['slope_nb'],
                    random_intercept_logistic=random_effects.get('intercept_logistic')
                )
        else:  # time_to_event
            stage2_model = SemiparametricAFTStage2(use_jackknife=True)
            
            if model_type == 'simplified':
                stage2_model.fit(
                    time=data['Y'],
                    event=data['delta'],
                    random_intercept_nb=random_effects['intercept_nb'],
                    random_slope_nb=random_effects['slope_nb']
                )
            else:
                stage2_model.fit(
                    time=data['Y'],
                    event=data['delta'],
                    random_intercept_nb=random_effects['intercept_nb'],
                    random_slope_nb=random_effects['slope_nb'],
                    random_intercept_logistic=random_effects.get('intercept_logistic')
                )
        
        # Extract results
        coefs = stage2_model.get_coefficients()
        
        result = SimulationResult(
            a0_hat=fixed_effects['a0'],
            a1_hat=fixed_effects['a1'],
            a0_tilde_hat=fixed_effects.get('a0_tilde'),
            beta_0_hat=coefs['beta_0'][0],
            beta_1_hat=coefs['beta_1'][0],
            beta_2_hat=coefs['beta_2'][0],
            beta_1_se=coefs['beta_1'][1],
            beta_2_se=coefs['beta_2'][1],
            converged=converged
        )
        
        if model_type == 'extended' and 'beta_3' in coefs:
            result.beta_3_hat = coefs['beta_3'][0]
            result.beta_3_se = coefs['beta_3'][1]
        
        if outcome_type == 'time_to_event':
            result.censoring_pct = data.get('censoring_pct', 0)
        
        return result
    
    def run_simulation(self, config: SimulationConfig,
                      model_type: str = 'simplified',
                      outcome_type: str = 'continuous') -> pd.DataFrame:
        """
        Run full simulation study.
        
        Parameters
        ----------
        config : SimulationConfig
            Simulation configuration
        model_type : str
            'simplified' or 'extended'
        outcome_type : str
            'continuous' or 'time_to_event'
            
        Returns
        -------
        pd.DataFrame
            Summary statistics from simulation
        """
        results = []
        
        # iterator = range(self.n_replicates)
        # if self.verbose:
        #     iterator = tqdm(iterator, desc="Running simulation")
        
        # for rep in iterator:
        #     result = self.run_single_replicate(
        #         config, model_type, outcome_type, seed=rep
        #     )
        #     results.append(result)
        
        # 使用 joblib 开启多进程，n_jobs=-1 表示使用所有可用的 CPU 核心
        if self.verbose:
            print(f"正在使用多进程并行运行 {self.n_replicates} 次模拟...")

        results = Parallel(n_jobs=-1, verbose=10)(
            delayed(self.run_single_replicate)(config, model_type, outcome_type, seed=rep)
            for rep in range(self.n_replicates)
        )
                
        # Calculate summary statistics
        return self._summarize_results(results, config, model_type)
    
    def _summarize_results(self, results: List[SimulationResult],
                          config: SimulationConfig,
                          model_type: str) -> Dict:
        """Summarize simulation results."""
        # Filter converged results
        converged_results = [r for r in results if r.converged]
        n_converged = len(converged_results)
        
        if n_converged == 0:
            return {'error': 'No converged replicates'}
        
        # Extract estimates
        a0_hats = np.array([r.a0_hat for r in converged_results])
        a1_hats = np.array([r.a1_hat for r in converged_results])
        beta_0_hats = np.array([r.beta_0_hat for r in converged_results])
        beta_1_hats = np.array([r.beta_1_hat for r in converged_results])
        beta_2_hats = np.array([r.beta_2_hat for r in converged_results])
        beta_1_ses = np.array([r.beta_1_se for r in converged_results])
        beta_2_ses = np.array([r.beta_2_se for r in converged_results])
        
        # Calculate coverage probabilities
        cov_beta1 = coverage_probability(config.beta_1, beta_1_hats, beta_1_ses)
        cov_beta2 = coverage_probability(config.beta_2, beta_2_hats, beta_2_ses)
        
        summary = {
            'n_replicates': self.n_replicates,
            'n_converged': n_converged,
            'a0_true': config.a0,
            'a1_true': config.a1,
            'a0_hat_mean': np.mean(a0_hats),
            'a1_hat_mean': np.mean(a1_hats),
            'beta_0_true': config.beta_0,
            'beta_1_true': config.beta_1,
            'beta_2_true': config.beta_2,
            'beta_0_hat_mean': np.mean(beta_0_hats),
            'beta_1_hat_mean': np.mean(beta_1_hats),
            'beta_2_hat_mean': np.mean(beta_2_hats),
            'cov_beta1': cov_beta1,
            'cov_beta2': cov_beta2
        }
        
        if model_type == 'extended':
            beta_3_hats = np.array([r.beta_3_hat for r in converged_results if r.beta_3_hat is not None])
            beta_3_ses = np.array([r.beta_3_se for r in converged_results if r.beta_3_se is not None])
            
            if len(beta_3_hats) > 0:
                cov_beta3 = coverage_probability(config.beta_3, beta_3_hats, beta_3_ses)
                summary['beta_3_true'] = config.beta_3
                summary['beta_3_hat_mean'] = np.mean(beta_3_hats)
                summary['cov_beta3'] = cov_beta3
        
        # For time-to-event, add censoring info
        censor_pcts = [r.censoring_pct for r in converged_results if r.censoring_pct is not None]
        if censor_pcts:
            summary['censoring_pct'] = np.mean(censor_pcts)
        
        return summary


def run_table1_simulation(n_replicates: int = 100, verbose: bool = True) -> pd.DataFrame:
    """
    Reproduce Table 1: Simplified ZINB, continuous outcome.
    
    Parameters
    ----------
    n_replicates : int
        Number of replicates (paper uses 500)
    verbose : bool
        Show progress
        
    Returns
    -------
    pd.DataFrame
        Results matching Table 1 format
    """
    runner = SimulationRunner(n_replicates=n_replicates, verbose=verbose)
    
    results = []
    
    # Null hypothesis scenarios
    for zero_prop in [0.1, 0.3, 0.6]:
        config = SimulationConfig(
            n_patients=500,
            n_visits=4,
            a0=0.3, a1=0.3,
            pi_structural=zero_prop,
            beta_0=0.0, beta_1=0.0, beta_2=0.0
        )
        
        if verbose:
            print(f"\nRunning: Null, Zero Prop = {zero_prop}")
        
        summary = runner.run_simulation(config, 'simplified', 'continuous')
        summary['zero_prop'] = zero_prop
        summary['hypothesis'] = 'null'
        results.append(summary)
    
    # Alternative hypothesis scenarios
    for zero_prop in [0.1, 0.3, 0.6]:
        for beta_1 in [0.1, 0.3, 0.5, 0.8]:
            config = SimulationConfig(
                n_patients=500,
                n_visits=4,
                a0=0.3, a1=0.3,
                pi_structural=zero_prop,
                beta_0=0.0, beta_1=beta_1, beta_2=0.5
            )
            
            if verbose:
                print(f"\nRunning: Alternative, Zero Prop = {zero_prop}, beta_1 = {beta_1}")
            
            summary = runner.run_simulation(config, 'simplified', 'continuous')
            summary['zero_prop'] = zero_prop
            summary['hypothesis'] = 'alternative'
            results.append(summary)
    
    return pd.DataFrame(results)


def run_table3_simulation(n_replicates: int = 100, verbose: bool = True) -> pd.DataFrame:
    """
    Reproduce Table 3: Extended ZINB, continuous outcome.
    """
    runner = SimulationRunner(n_replicates=n_replicates, verbose=verbose)
    
    results = []
    
    # Null hypothesis
    config = SimulationConfig(
        n_patients=500,
        n_visits=4,
        a0=0.3, a1=0.3,
        pi_structural=0.6,
        beta_0=0.0, beta_1=0.0, beta_2=0.0, beta_3=0.0
    )
    
    if verbose:
        print("\nRunning: Null hypothesis (Extended)")
    
    summary = runner.run_simulation(config, 'extended', 'continuous')
    summary['hypothesis'] = 'null'
    results.append(summary)
    
    # Alternative hypothesis
    for beta_1 in [0.1, 0.3, 0.5, 0.8]:
        config = SimulationConfig(
            n_patients=500,
            n_visits=4,
            a0=0.3, a1=0.3,
            pi_structural=0.6,
            beta_0=0.0, beta_1=beta_1, beta_2=0.5, beta_3=0.5
        )
        
        if verbose:
            print(f"\nRunning: Alternative, beta_1 = {beta_1} (Extended)")
        
        summary = runner.run_simulation(config, 'extended', 'continuous')
        summary['hypothesis'] = 'alternative'
        results.append(summary)
    
    return pd.DataFrame(results)


def run_table4_simulation(n_replicates: int = 100, verbose: bool = True) -> pd.DataFrame:
    """
    Reproduce Table 4: Simplified ZINB, time-to-event outcome.
    """
    runner = SimulationRunner(n_replicates=n_replicates, verbose=verbose)
    
    results = []
    
    # Selected scenarios (null + alternative for different censoring rates)
    for censor_rate in [0.1, 0.2, 0.3]:
        # Null hypothesis
        for zero_prop in [0.1, 0.3, 0.6]:
            config = SimulationConfig(
                n_patients=600,
                n_visits=4,
                a0=0.3, a1=0.3,
                pi_structural=zero_prop,
                beta_0=2.5, beta_1=0.0, beta_2=0.0,
                censoring_rate=censor_rate
            )
            
            if verbose:
                print(f"\nRunning: Null, Zero Prop = {zero_prop}, Censor = {censor_rate}")
            
            summary = runner.run_simulation(config, 'simplified', 'time_to_event')
            summary['zero_prop'] = zero_prop
            summary['target_censor'] = censor_rate
            summary['hypothesis'] = 'null'
            results.append(summary)
        
        # Alternative hypothesis (selected scenarios)
        for beta_1 in [0.1, 0.3, 0.5, 0.8]:
            config = SimulationConfig(
                n_patients=600,
                n_visits=4,
                a0=0.3, a1=0.3,
                pi_structural=0.6,
                beta_0=2.5, beta_1=beta_1, beta_2=0.5,
                censoring_rate=censor_rate
            )
            
            if verbose:
                print(f"\nRunning: Alternative, beta_1 = {beta_1}, Censor = {censor_rate}")
            
            summary = runner.run_simulation(config, 'simplified', 'time_to_event')
            summary['zero_prop'] = 0.6
            summary['target_censor'] = censor_rate
            summary['hypothesis'] = 'alternative'
            results.append(summary)
    
    return pd.DataFrame(results)


def run_table5_simulation(n_replicates: int = 100, verbose: bool = True) -> pd.DataFrame:
    """
    Reproduce Table 5: Extended ZINB, time-to-event outcome.
    """
    runner = SimulationRunner(n_replicates=n_replicates, verbose=verbose)
    
    results = []
    
    for censor_rate in [0.1, 0.2, 0.3]:
        # Null hypothesis
        config = SimulationConfig(
            n_patients=600,
            n_visits=4,
            a0=0.3, a1=0.3,
            pi_structural=0.6,
            beta_0=2.5, beta_1=0.0, beta_2=0.0, beta_3=0.0,
            censoring_rate=censor_rate
        )
        
        if verbose:
            print(f"\nRunning: Null, Censor = {censor_rate} (Extended)")
        
        summary = runner.run_simulation(config, 'extended', 'time_to_event')
        summary['target_censor'] = censor_rate
        summary['hypothesis'] = 'null'
        results.append(summary)
        
        # Alternative hypothesis
        for beta_1 in [0.1, 0.3, 0.5, 0.8]:
            config = SimulationConfig(
                n_patients=600,
                n_visits=4,
                a0=0.3, a1=0.3,
                pi_structural=0.6,
                beta_0=2.5, beta_1=beta_1, beta_2=0.5, beta_3=0.5,
                censoring_rate=censor_rate
            )
            
            if verbose:
                print(f"\nRunning: Alternative, beta_1 = {beta_1}, Censor = {censor_rate} (Extended)")
            
            summary = runner.run_simulation(config, 'extended', 'time_to_event')
            summary['target_censor'] = censor_rate
            summary['hypothesis'] = 'alternative'
            results.append(summary)
    
    return pd.DataFrame(results)
