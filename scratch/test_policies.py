import pandas as pd
import numpy as np

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from domain.workload_generator import SyntheticWorkloadGenerator
from domain.simulator_engine import CacheSimulator
from domain.entities import CacheConfig, Policy

def test_policy_on_phase(policy: Policy, workload_phase: pd.DataFrame):
    config = CacheConfig(size_bytes=4096, block_size_bytes=64, associativity=8, latency_cycles=2)
    simulator = CacheSimulator(config)
    
    for addr in workload_phase['address']:
        simulator.access(addr, policy)
        
    hit_rate = simulator.hits / (simulator.hits + simulator.misses)
    return hit_rate

generator = SyntheticWorkloadGenerator()
workload = generator.create_mixed_workload(30000)

phase1 = workload[workload['phase'] == 'Temporal_LRU']
phase2 = workload[workload['phase'] == 'Scanning_MRU']
phase3 = workload[workload['phase'] == 'Frequency_LFU']

for policy in [Policy.LRU, Policy.LFU, Policy.MRU]:
    print(f"--- Policy: {policy.name} ---")
    print(f"Phase 1 (Temporal) Hit Rate: {test_policy_on_phase(policy, phase1):.4f}")
    print(f"Phase 2 (Scanning) Hit Rate: {test_policy_on_phase(policy, phase2):.4f}")
    print(f"Phase 3 (Frequency) Hit Rate: {test_policy_on_phase(policy, phase3):.4f}")
    print()
