import numpy as np

class HWPService:
    """
    Hierarchical Workload Predictor.
    For this phase, it tracks recent access history to provide features to the RL agent.
    In the full version, this runs an LSTM.
    """
    def __init__(self, history_length: int = 50):
        self.history_length = history_length
        self.access_history = []
        
    def observe_access(self, address: int):
        self.access_history.append(address)
        if len(self.access_history) > self.history_length:
            self.access_history.pop(0)
            
    def get_state_features(self) -> np.ndarray:
        """
        Returns a feature vector representing the current workload state.
        We calculate temporal locality (unique addresses / total addresses).
        """
        if not self.access_history:
            return np.array([0.0, 0.0])
            
        unique_addresses = len(set(self.access_history))
        temporal_locality_score = 1.0 - (unique_addresses / len(self.access_history))
        
        # We can also add variance of addresses as a proxy for spatial locality
        address_variance = np.var(self.access_history) if len(self.access_history) > 1 else 0.0
        normalized_variance = min(address_variance / 10000.0, 1.0) # crude normalization
        
        return np.array([temporal_locality_score, normalized_variance], dtype=np.float32)
