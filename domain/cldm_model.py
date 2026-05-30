import math

class CLDMModel:
    """
    Cross-Level Dependency Model (CLDM)
    Uses M/G/1 queuing theory to estimate expected waiting times at a lower memory level
    (e.g., DRAM) based on the miss rate of the upper level (e.g., L2 Cache).
    """
    
    def __init__(self, service_rate_mu: float, variance_service_time: float):
        """
        :param service_rate_mu: Average rate at which the memory level can serve requests (e.g., accesses per second or cycle).
        :param variance_service_time: Variance of the service time (since it's M/G/1, service time is General/varying).
        """
        self.mu = service_rate_mu
        self.variance = variance_service_time
        self.mean_service_time = 1.0 / self.mu if self.mu > 0 else 0

    def calculate_expected_delay(self, arrival_rate_lambda: float) -> float:
        """
        Calculates the expected waiting time in the queue (W_q) using the Pollaczek-Khinchine formula.
        
        :param arrival_rate_lambda: The rate at which misses from the upper cache arrive at this level.
        :return: Expected waiting time in queue. Returns infinity if unstable.
        """
        if arrival_rate_lambda == 0:
            return 0.0
            
        utilization_rho = arrival_rate_lambda * self.mean_service_time
        
        # Stability condition: utilization must be less than 1
        if utilization_rho >= 1.0:
            return float('inf') # System is unstable, queue grows infinitely
            
        # Pollaczek-Khinchine formula for M/G/1 expected waiting time
        numerator = (arrival_rate_lambda ** 2) * self.variance + (utilization_rho ** 2)
        denominator = 2 * arrival_rate_lambda * (1 - utilization_rho)
        
        expected_waiting_time = numerator / denominator
        
        # Total response time = Waiting time in queue + Service time
        total_response_time = expected_waiting_time + self.mean_service_time
        return total_response_time

    def get_penalty_signal(self, miss_rate: float, total_accesses: float, epoch_time: float) -> float:
        """
        Generates a scalar penalty signal for the RL agent based on current miss rate.
        """
        # Arrival rate = (miss_rate * total_accesses) / time
        if epoch_time == 0:
            return 0.0
            
        arrival_rate = (miss_rate * total_accesses) / epoch_time
        return self.calculate_expected_delay(arrival_rate)
