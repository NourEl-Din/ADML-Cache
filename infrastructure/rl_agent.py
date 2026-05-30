from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from application.gym_env import MemoryEnv
import pandas as pd

class MetricsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(MetricsCallback, self).__init__(verbose)
        self.hit_rates = []
        self.penalties = []
        self.rewards = []

    def _on_step(self) -> bool:
        # Access info dict from the environment
        info = self.locals['infos'][0]
        self.hit_rates.append(info['hit_rate'])
        self.penalties.append(info['cldm_penalty'])
        self.rewards.append(self.locals['rewards'][0])
        return True

class MORLCAgent:
    """
    Multi-Objective Reinforcement Learning Controller.
    Uses PPO (Proximal Policy Optimization) to learn the best cache policy.
    """
    def __init__(self, workload_df: pd.DataFrame, epoch_size: int = 100):
        # Create the environment
        self.env = lambda: MemoryEnv(workload_df=workload_df, epoch_size=epoch_size)
        self.vec_env = make_vec_env(self.env, n_envs=1)
        
        # Initialize PPO Agent
        # MlpPolicy uses a standard Neural Network for the Actor-Critic architecture
        # ent_coef=0.05 forces the AI to explore more buttons instead of getting stuck on one early.
        self.model = PPO("MlpPolicy", self.vec_env, verbose=1, learning_rate=0.001, ent_coef=0.05, seed=42)
        self.metrics_callback = MetricsCallback()

    def train(self, total_timesteps: int = 5000):
        print(f"Starting training for {total_timesteps} steps...")
        self.model.learn(total_timesteps=total_timesteps, callback=self.metrics_callback)
        print("Training complete.")

    def evaluate(self, num_episodes: int = 1):
        """
        Runs the trained model on the environment to see its performance.
        """
        obs = self.vec_env.reset()
        hit_rates = []
        policies_chosen = []
        
        done = False
        while not done:
            action, _states = self.model.predict(obs, deterministic=True)
            obs, reward, done, info = self.vec_env.step(action)
            hit_rates.append(info[0]['hit_rate'])
            policies_chosen.append(info[0]['policy_used'])
            
            # done is a numpy array for vec envs
            if done[0]:
                break
                
        return hit_rates, policies_chosen
