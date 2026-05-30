import numpy as np
from typing import Tuple
from .entities import CacheConfig, Policy

class CacheSimulator:
    def __init__(self, config: CacheConfig):
        self.config = config
        
        # Core data structures. Shape: (num_sets, associativity)
        # -1 indicates an empty block
        self.tags = np.full((self.config.num_sets, self.config.associativity), -1, dtype=np.int64)
        self.valid = np.zeros((self.config.num_sets, self.config.associativity), dtype=bool)
        
        # Metadata for policies
        # LRU/MRU: track timestamp of last access
        self.last_access_time = np.zeros((self.config.num_sets, self.config.associativity), dtype=np.int64)
        # LFU: track frequency of access
        self.access_frequency = np.zeros((self.config.num_sets, self.config.associativity), dtype=np.int64)
        
        self.current_time = 0
        self.hits = 0
        self.misses = 0

    def get_set_and_tag(self, address: int) -> Tuple[int, int]:
        block_address = address // self.config.block_size_bytes
        set_index = block_address % self.config.num_sets
        tag = block_address // self.config.num_sets
        return set_index, tag

    def access(self, address: int, policy: Policy) -> bool:
        """
        Simulate a memory access.
        Returns True if hit, False if miss.
        """
        self.current_time += 1
        set_index, tag = self.get_set_and_tag(address)
        
        # Check for hit
        valid_blocks = self.valid[set_index]
        tags_in_set = self.tags[set_index]
        
        hit_idx = np.where(valid_blocks & (tags_in_set == tag))[0]
        
        if len(hit_idx) > 0:
            # Hit!
            self.hits += 1
            idx = hit_idx[0]
            self._update_metadata_on_hit(set_index, idx)
            return True
            
        # Miss!
        self.misses += 1
        self._handle_miss(set_index, tag, policy)
        return False

    def _update_metadata_on_hit(self, set_index: int, block_idx: int):
        self.last_access_time[set_index, block_idx] = self.current_time
        self.access_frequency[set_index, block_idx] += 1

    def _handle_miss(self, set_index: int, tag: int, policy: Policy):
        valid_blocks = self.valid[set_index]
        
        # Are there any empty blocks?
        empty_indices = np.where(~valid_blocks)[0]
        if len(empty_indices) > 0:
            # Fill the first empty block
            evict_idx = empty_indices[0]
        else:
            # Eviction required based on policy
            evict_idx = self._get_eviction_index(set_index, policy)
            
        # Place new block
        self.tags[set_index, evict_idx] = tag
        self.valid[set_index, evict_idx] = True
        self.last_access_time[set_index, evict_idx] = self.current_time
        self.access_frequency[set_index, evict_idx] = 1 # Reset frequency for new block

    def _get_eviction_index(self, set_index: int, policy: Policy) -> int:
        if policy == Policy.LRU:
            # Find minimum access time
            return np.argmin(self.last_access_time[set_index])
        
        elif policy == Policy.MRU:
            # Find maximum access time
            return np.argmax(self.last_access_time[set_index])
            
        elif policy == Policy.LFU:
            # Find minimum frequency
            # Tie breaker: LRU
            freqs = self.access_frequency[set_index]
            min_freq = np.min(freqs)
            candidates = np.where(freqs == min_freq)[0]
            if len(candidates) == 1:
                return candidates[0]
            else:
                # Tie breaker
                times = self.last_access_time[set_index, candidates]
                lru_idx_among_candidates = np.argmin(times)
                return candidates[lru_idx_among_candidates]
        else:
            raise ValueError(f"Unknown policy {policy}")
