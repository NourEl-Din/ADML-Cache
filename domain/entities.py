from dataclasses import dataclass
from enum import Enum

class AccessType(Enum):
    READ = 'R'
    WRITE = 'W'

class Policy(Enum):
    LRU = 0  # Least Recently Used
    LFU = 1  # Least Frequently Used
    MRU = 2  # Most Recently Used

@dataclass
class CacheConfig:
    size_bytes: int
    block_size_bytes: int
    associativity: int
    latency_cycles: int
    
    @property
    def num_blocks(self) -> int:
        return self.size_bytes // self.block_size_bytes
    
    @property
    def num_sets(self) -> int:
        return self.num_blocks // self.associativity

@dataclass
class SimulationState:
    hits: int = 0
    misses: int = 0
    total_latency: int = 0
    
    @property
    def total_accesses(self) -> int:
        return self.hits + self.misses
    
    @property
    def hit_rate(self) -> float:
        if self.total_accesses == 0:
            return 0.0
        return self.hits / self.total_accesses
