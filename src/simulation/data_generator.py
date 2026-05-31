"""
Data Simulation Module for Two-Stage ZINB Mixed Effects Model

Based on Wang, Reyes-Gibby & Shete (2021) Statistics in Biosciences
Simulation protocol as described in Section 3.1 of the paper.
"""

import numpy as np
from scipy import stats
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class SimulationConfig:
    """Configuration for simulation study."""
    # Sample size
    n_patients: int = 500
    n_visits: int = 4  # M = 4 visits
    
    # Stage 1 parameters (NB component)
    a0: float = 0.3  # Fixed intercept
    a1: float = 0.3  # Fixed slope
    sigma_a0: float = 0.5  # SD of random intercept
    sigma_a1: float = 0.5  # SD of random slope
    
    # Stage 1 parameters (Logistic component) 
    pi_structural: float = 0.3  # Probability of structural zeros (simplified)
    a0_tilde: float = None  # Fixed intercept for logistic (extended)
    sigma_a0_tilde: float = 0.5  # SD of random intercept (extended)
    
    # Dispersion
    k_min: float = 1.0
    k_max: float = 2.0
    
    # Stage 2 parameters
    beta_0: float = 0.0  # Intercept (continuous) or 2.5 (time-to-event)
    beta_1: float = 0.3  # Coefficient for random intercept
    beta_2: float = 0.5  # Coefficient for random slope
    beta_3: float = 0.5  # Coefficient for random intercept (logistic, extended)
    sigma_epsilon: float = 0.5  # SD of error term
    
    # Censoring (for time-to-event)
    censoring_rate: float = 0.2  # Target ~20% censoring
    
    # Offset parameters (for Poisson total counts)
    offset_lambda: float = 10000  # Mean total sequence counts
    
    # Random seed
    seed: Optional[int] = None
    
    def __post_init__(self):
        if self.a0_tilde is None:
            # Convert pi to logit scale
            self.a0_tilde = np.log(self.pi_structural / (1 - self.pi_structural))


class DataSimulator:
    """
    Simulator for longitudinal ZINB data and outcomes.
    
    Implements the simulation approach described in Section 3.1 of the paper.
    """
    
    def __init__(self, config: SimulationConfig = None, model_type: str = 'simplified'):
        """
        Initialize simulator.
        
        Parameters
        ----------
        config : SimulationConfig
            Simulation configuration
        model_type : str
            'simplified' or 'extended'
        """
        self.config = config or SimulationConfig()
        self.model_type = model_type
        
        if self.config.seed is not None:
            np.random.seed(self.config.seed)
    
    def generate_longitudinal_data(self) -> Dict:
        """
        Generate longitudinal ZINB count data (Stage 1).
        
        Returns
        -------
        Dict containing:
            - X: count data (n_patients * n_visits,)
            - time: time points (n_patients * n_visits,)
            - offset: log total counts (n_patients * n_visits,)
            - patient_id: patient identifiers (n_patients * n_visits,)
            - random_effects: true random effects
        """
        N = self.config.n_patients
        M = self.config.n_visits
        
        # Generate random effects
        a_i0 = np.random.normal(0, self.config.sigma_a0, N)  # Random intercepts
        a_i1 = np.random.normal(0, self.config.sigma_a1, N)  # Random slopes
        
        if self.model_type == 'extended':
            a_i0_tilde = np.random.normal(0, self.config.sigma_a0_tilde, N)
        else:
            a_i0_tilde = np.zeros(N)
        
        # Generate dispersion parameter
        k = np.random.uniform(self.config.k_min, self.config.k_max)
        
        # Initialize arrays
        X = []
        time = []
        offset = []
        patient_id = []
        
        for i in range(N):
            for j in range(M):
                t_ij = j  # Time points: 0, 1, 2, 3
                
                # Generate offset (log of total sequence counts)
                total_counts = np.random.poisson(self.config.offset_lambda)
                offset_ij = np.log(max(total_counts, 1))
                
                # Calculate mean of NB component
                # log(mu_ij) = offset + a0 + a_i0 + (a1 + a_i1) * t_ij
                log_mu = (offset_ij + self.config.a0 + a_i0[i] + 
                         (self.config.a1 + a_i1[i]) * t_ij)
                mu_ij = np.exp(log_mu)
                
                # Calculate probability of structural zero
                if self.model_type == 'simplified':
                    pi_ij = self.config.pi_structural
                else:  # extended
                    # logit(pi_ij) = a0_tilde + a_i0_tilde
                    logit_pi = self.config.a0_tilde + a_i0_tilde[i]
                    pi_ij = 1 / (1 + np.exp(-logit_pi))
                
                # Generate count from ZINB
                X_ij = self._generate_zinb(mu_ij, k, pi_ij)
                
                X.append(X_ij)
                time.append(t_ij)
                offset.append(offset_ij)
                patient_id.append(i)
        
        return {
            'X': np.array(X, dtype=int),
            'time': np.array(time, dtype=float),
            'offset': np.array(offset, dtype=float),
            'patient_id': np.array(patient_id, dtype=int),
            'random_effects': {
                'a_i0': a_i0,
                'a_i1': a_i1,
                'a_i0_tilde': a_i0_tilde
            },
            'dispersion': k
        }
    
    def _generate_zinb(self, mu: float, k: float, pi: float) -> int:
        """Generate single ZINB observation."""
        # Generate structural zero indicator
        is_structural_zero = np.random.binomial(1, pi)
        
        if is_structural_zero:
            return 0
        else:
            # Generate from negative binomial
            # Using size=k, prob=k/(k+mu) parameterization
            p = k / (k + mu)
            return np.random.negative_binomial(k, p)
    
    def generate_continuous_outcome(self, random_effects: Dict) -> np.ndarray:
        """
        Generate continuous outcome for Stage 2.
        
        Model: Y_i = beta_0 + beta_1 * a_i0 + beta_2 * a_i1 + [beta_3 * a_i0_tilde] + epsilon_i
        
        Parameters
        ----------
        random_effects : Dict
            Random effects from Stage 1
            
        Returns
        -------
        np.ndarray
            Continuous outcomes
        """
        N = len(random_effects['a_i0'])
        
        # Linear predictor
        Y = (self.config.beta_0 + 
             self.config.beta_1 * random_effects['a_i0'] +
             self.config.beta_2 * random_effects['a_i1'])
        
        if self.model_type == 'extended':
            Y += self.config.beta_3 * random_effects['a_i0_tilde']
        
        # Add error
        epsilon = np.random.normal(0, self.config.sigma_epsilon, N)
        Y += epsilon
        
        return Y
    
    def generate_time_to_event_outcome(self, random_effects: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate time-to-event outcome for Stage 2.
        
        Model: log(E_i) = beta_0 + beta_1 * a_i0 + beta_2 * a_i1 + [beta_3 * a_i0_tilde] + epsilon_i
        
        Parameters
        ----------
        random_effects : Dict
            Random effects from Stage 1
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Observed time (Y) and event indicator (delta)
        """
        N = len(random_effects['a_i0'])
        
        # Generate log event time
        log_E = (self.config.beta_0 + 
                 self.config.beta_1 * random_effects['a_i0'] +
                 self.config.beta_2 * random_effects['a_i1'])
        
        if self.model_type == 'extended':
            log_E += self.config.beta_3 * random_effects['a_i0_tilde']
        
        # Add error
        epsilon = np.random.normal(0, self.config.sigma_epsilon, N)
        log_E += epsilon
        
        # Event time
        E = np.exp(log_E)
        
        # Generate censoring time to achieve target censoring rate
        # Use uniform distribution calibrated to achieve target censoring
        C = self._generate_censoring_time(E)
        
        # Observed time and event indicator
        Y = np.minimum(E, C)
        delta = (E <= C).astype(int)
        
        return Y, delta
    
    def _generate_censoring_time(self, E: np.ndarray) -> np.ndarray:
        """Generate censoring times to achieve target censoring rate."""
        # Calibrate uniform distribution to achieve target censoring rate
        # C ~ Uniform(0, c_max)
        # Approximate c_max to achieve target censoring
        
        sorted_E = np.sort(E)
        target_quantile = 1 - self.config.censoring_rate
        c_max = np.percentile(E, target_quantile * 100) * 2
        
        C = np.random.uniform(0, c_max, len(E))
        
        return C
    
    def generate_full_dataset(self, outcome_type: str = 'continuous') -> Dict:
        """
        Generate complete dataset for two-stage analysis.
        
        Parameters
        ----------
        outcome_type : str
            'continuous' or 'time_to_event'
            
        Returns
        -------
        Dict containing all simulated data
        """
        # Generate Stage 1 data
        stage1_data = self.generate_longitudinal_data()
        
        # Generate Stage 2 outcome
        if outcome_type == 'continuous':
            Y = self.generate_continuous_outcome(stage1_data['random_effects'])
            return {
                **stage1_data,
                'Y': Y,
                'outcome_type': 'continuous'
            }
        else:  # time_to_event
            Y, delta = self.generate_time_to_event_outcome(stage1_data['random_effects'])
            censoring_pct = 1 - np.mean(delta)
            return {
                **stage1_data,
                'Y': Y,
                'delta': delta,
                'censoring_pct': censoring_pct,
                'outcome_type': 'time_to_event'
            }


def create_simulation_scenarios() -> Dict[str, SimulationConfig]:
    """
    Create simulation scenarios as described in the paper.
    
    Returns
    -------
    Dict[str, SimulationConfig]
        Dictionary of named simulation configurations
    """
    scenarios = {}
    
    # Table 1 scenarios (simplified ZINB, continuous outcome)
    for zero_prop in [0.1, 0.3, 0.6]:
        for beta_1 in [0.0, 0.1, 0.3, 0.5, 0.8]:
            name = f"table1_zero{int(zero_prop*100)}_beta1_{beta_1}"
            scenarios[name] = SimulationConfig(
                n_patients=500,
                n_visits=4,
                pi_structural=zero_prop,
                beta_1=beta_1,
                beta_2=0.5 if beta_1 > 0 else 0.0,  # Under null: beta_2=0
                beta_0=0.0
            )
    
    # Table 2 scenarios (high zero proportion 90%)
    for beta_1 in [0.1, 0.3, 0.5, 0.8]:
        for n in [500, 1000]:
            name = f"table2_n{n}_beta1_{beta_1}"
            scenarios[name] = SimulationConfig(
                n_patients=n,
                n_visits=4,
                pi_structural=0.9,
                beta_1=beta_1,
                beta_2=0.5
            )
    
    # Table 3 scenarios (extended ZINB, continuous outcome)
    for beta_1 in [0.0, 0.1, 0.3, 0.5, 0.8]:
        name = f"table3_extended_beta1_{beta_1}"
        # pi = 0.6, so a0_tilde = log(0.6/0.4) = 0.405
        scenarios[name] = SimulationConfig(
            n_patients=500,
            n_visits=4,
            pi_structural=0.6,
            beta_1=beta_1,
            beta_2=0.5 if beta_1 > 0 else 0.0,
            beta_3=0.5 if beta_1 > 0 else 0.0
        )
    
    # Table 4 scenarios (simplified ZINB, time-to-event)
    for zero_prop in [0.1, 0.3, 0.6]:
        for beta_1 in [0.0, 0.1, 0.3, 0.5, 0.8]:
            for censor_rate in [0.1, 0.2, 0.3]:
                name = f"table4_zero{int(zero_prop*100)}_beta1_{beta_1}_censor{int(censor_rate*100)}"
                scenarios[name] = SimulationConfig(
                    n_patients=600,
                    n_visits=4,
                    pi_structural=zero_prop,
                    beta_0=2.5,  # For time-to-event
                    beta_1=beta_1,
                    beta_2=0.5 if beta_1 > 0 else 0.0,
                    censoring_rate=censor_rate
                )
    
    # Table 5 scenarios (extended ZINB, time-to-event)
    for beta_1 in [0.0, 0.1, 0.3, 0.5, 0.8]:
        for censor_rate in [0.1, 0.2, 0.3]:
            name = f"table5_extended_beta1_{beta_1}_censor{int(censor_rate*100)}"
            scenarios[name] = SimulationConfig(
                n_patients=600,
                n_visits=4,
                pi_structural=0.6,
                beta_0=2.5,
                beta_1=beta_1,
                beta_2=0.5 if beta_1 > 0 else 0.0,
                beta_3=0.5 if beta_1 > 0 else 0.0,
                censoring_rate=censor_rate
            )
    
    return scenarios
