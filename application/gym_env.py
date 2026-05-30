import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from domain.simulator_engine import CacheSimulator
from domain.entities import CacheConfig, Policy
from domain.cldm_model import CLDMModel
from application.hwp_service import HWPService

class MemoryEnv(gym.Env):
    """
    Custom Environment that follows gym interface.
    The RL agent interacts with the Memory Simulator here.
    """
    metadata = {"render_modes": ["console"]}

    def __init__(self, workload_df: pd.DataFrame, epoch_size: int = 100):
        super(MemoryEnv, self).__init__()
        
        self.workload = workload_df
        self.epoch_size = epoch_size
        self.current_step = 0
        self.max_steps = len(self.workload) // self.epoch_size
        
        # Actions: 0=LRU, 1=LFU, 2=MRU
        self.action_space = spaces.Discrete(3)
        
        # Observations: [hit_rate_last_epoch, cldm_penalty, temporal_locality, spatial_variance]
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        
        # Initialize Domain Components
        config = CacheConfig(size_bytes=4096, block_size_bytes=64, associativity=8, latency_cycles=2)
        self.simulator = CacheSimulator(config)
        self.cldm = CLDMModel(service_rate_mu=100.0, variance_service_time=0.5)
        self.hwp = HWPService(history_length=self.epoch_size)
        
        self.last_hits = 0
        self.last_misses = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Reset simulator
        config = CacheConfig(size_bytes=4096, block_size_bytes=64, associativity=8, latency_cycles=2)
        self.simulator = CacheSimulator(config)
        self.hwp = HWPService(history_length=self.epoch_size)
        
        self.last_hits = 0
        self.last_misses = 0
        
        observation = np.zeros(4, dtype=np.float32)
        info = {}
        return observation, info

    def step(self, action):
        policy = Policy(action)
        
        start_idx = self.current_step * self.epoch_size
        end_idx = min(start_idx + self.epoch_size, len(self.workload))
        
        epoch_workload = self.workload.iloc[start_idx:end_idx]
        
        # Run simulation for this epoch
        for _, row in epoch_workload.iterrows():
            addr = row['address']
            self.hwp.observe_access(addr)
            self.simulator.access(addr, policy)
            
        # Calculate metrics for the epoch
        epoch_hits = self.simulator.hits - self.last_hits
        epoch_misses = self.simulator.misses - self.last_misses
        epoch_total = epoch_hits + epoch_misses
        
        hit_rate = epoch_hits / epoch_total if epoch_total > 0 else 0.0
        miss_rate = 1.0 - hit_rate
        
        # Get CLDM analytical penalty (latency expected at lower level)
        cldm_penalty = self.cldm.get_penalty_signal(miss_rate, epoch_total, epoch_time=self.epoch_size)
        
        # Normalize penalty for RL observation/reward [0, 1]
        normalized_penalty = min(cldm_penalty / 10.0, 1.0)
        
        # Get HWP features
        hwp_features = self.hwp.get_state_features()
        
        # Construct Observation
        obs = np.array([hit_rate, normalized_penalty, hwp_features[0], hwp_features[1]], dtype=np.float32)
        
        # Reward function: Maximize hit rate, minimize penalty
        reward = hit_rate - (normalized_penalty * 0.5)
        
        self.last_hits = self.simulator.hits
        self.last_misses = self.simulator.misses
        self.current_step += 1
        
        terminated = self.current_step >= self.max_steps
        truncated = False
        info = {
            "hit_rate": hit_rate,
            "cldm_penalty": cldm_penalty,
            "policy_used": policy.name
        }
        
        return obs, reward, terminated, truncated, info

    def render(self):
        pass
