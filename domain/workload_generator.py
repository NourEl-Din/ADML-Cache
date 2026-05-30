import numpy as np
import pandas as pd

class SyntheticWorkloadGenerator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def generate_temporal_locality(self, length: int, hot_set_size: int, cold_set_size: int, hot_prob: float = 0.8) -> np.ndarray:
        """
        Phase where a small 'hot' set of addresses is accessed frequently.
        LRU performs best here.
        """
        hot_addresses = np.arange(0, hot_set_size)
        cold_addresses = np.arange(hot_set_size, hot_set_size + cold_set_size)
        
        # Determine if each access is to hot or cold set
        is_hot = self.rng.random(length) < hot_prob
        
        # Sample addresses
        hot_samples = self.rng.choice(hot_addresses, size=np.sum(is_hot))
        cold_samples = self.rng.choice(cold_addresses, size=length - np.sum(is_hot))
        
        workload = np.zeros(length, dtype=int)
        workload[is_hot] = hot_samples
        workload[~is_hot] = cold_samples
        return workload

    def generate_scanning_loop(self, length: int, loop_size: int, offset: int = 10000) -> np.ndarray:
        """
        Phase where we sequentially access an array larger than the cache.
        LRU thrashes here. MRU (Most Recently Used) is typically better.
        """
        base = np.arange(offset, offset + loop_size)
        repeats = int(np.ceil(length / loop_size))
        workload = np.tile(base, repeats)[:length]
        return workload

    def generate_frequency_pattern(self, length: int, num_addresses: int, offset: int = 20000) -> np.ndarray:
        """
        Phase where some addresses are accessed heavily, but not necessarily recently.
        Zipfian distribution is good for this. LFU performs best here.
        """
        # Zipf distribution (a > 1, e.g., 1.5)
        ranks = self.rng.zipf(a=1.5, size=length)
        # Cap ranks to num_addresses to avoid out of bounds
        ranks = np.clip(ranks, 1, num_addresses)
        workload = ranks + offset
        return workload

    def create_mixed_workload(self, total_length: int = 30000) -> pd.DataFrame:
        """
        Creates a workload with distinct phases to test dynamic policy adaptation.
        """
        phase_length = total_length // 3
        
        # Phase 1: Temporal Locality (Favors LRU)
        phase1 = self.generate_temporal_locality(phase_length, hot_set_size=64, cold_set_size=1000)
        
        # Phase 2: Scanning / Looping (Favors MRU)
        # Assuming L1 cache is maybe 128 blocks. A loop of 200 will thrash LRU.
        phase2 = self.generate_scanning_loop(phase_length, loop_size=200, offset=5000)
        
        # Phase 3: Frequency / Zipfian (Favors LFU)
        phase3_length = total_length - 2 * phase_length
        phase3 = self.generate_frequency_pattern(phase3_length, num_addresses=500, offset=10000)
        
        full_addresses = np.concatenate([phase1, phase2, phase3])
        
        # Multiply by 64 (block size) so every sequential number represents a DIFFERENT cache block
        full_addresses = full_addresses * 64
        
        # Mostly reads, occasional writes (e.g., 20% writes)
        is_write = self.rng.random(total_length) < 0.2
        access_types = np.where(is_write, 'W', 'R')
        
        df = pd.DataFrame({
            'address': full_addresses,
            'access_type': access_types,
            'phase': (['Temporal_LRU'] * phase_length) + 
                     (['Scanning_MRU'] * phase_length) + 
                     (['Frequency_LFU'] * (total_length - 2 * phase_length))
        })
        return df

if __name__ == "__main__":
    generator = SyntheticWorkloadGenerator()
    df = generator.create_mixed_workload(3000)
    print("Workload generated:")
    print(df.head())
    print(df['phase'].value_counts())
