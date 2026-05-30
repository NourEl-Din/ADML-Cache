import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from domain.workload_generator import SyntheticWorkloadGenerator
from infrastructure.rl_agent import MORLCAgent

st.set_page_config(page_title="AI Memory Simulator", layout="wide")

st.title("Proactive Memory Management Dashboard")
st.markdown("""
This dashboard visualizes the **Multi-Objective Reinforcement Learning Controller (MORLC)**.
The agent dynamically chooses between LRU, LFU, and MRU cache eviction policies based on the workload phase.
""")

@st.cache_resource
def run_simulation(steps=5000):
    generator = SyntheticWorkloadGenerator(seed=42)
    workload_df = generator.create_mixed_workload(total_length=30000)
    
    agent = MORLCAgent(workload_df=workload_df, epoch_size=100)
    
    # Train quickly
    agent.train(total_timesteps=steps)
    
    # Evaluate
    hit_rates, policies = agent.evaluate()
    
    return workload_df, agent.metrics_callback, hit_rates, policies

with st.sidebar:
    st.header("Simulation Settings")
    train_steps = st.slider("Training Steps", min_value=1000, max_value=20000, value=5000, step=1000)
    if st.button("Run Simulation"):
        st.cache_resource.clear()

st.info("Running simulation... (This may take a few seconds)")
workload_df, metrics, eval_hit_rates, policies = run_simulation(train_steps)

# --- Visualization ---

col1, col2 = st.columns(2)

with col1:
    st.subheader("Training Metrics: Hit Rate")
    fig, ax = plt.subplots()
    ax.plot(metrics.hit_rates, alpha=0.7, color='blue', label="Hit Rate")
    # Add a rolling average
    if len(metrics.hit_rates) > 20:
        rolling = pd.Series(metrics.hit_rates).rolling(window=20).mean()
        ax.plot(rolling, color='orange', label="Rolling Avg (20)")
    ax.set_xlabel("Epoch (100 Accesses)")
    ax.set_ylabel("Hit Rate")
    ax.legend()
    st.pyplot(fig)

with col2:
    st.subheader("CLDM Queuing Penalty")
    fig2, ax2 = plt.subplots()
    ax2.plot(metrics.penalties, alpha=0.7, color='red')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Analytical Penalty (Delay)")
    st.pyplot(fig2)

st.subheader("Evaluation Phase: Dynamic Policy Selection")
st.markdown("The chart below shows which Cache Policy the RL Agent selected during evaluation over time.")

# Convert policies to numerical for plotting
policy_map = {"LRU": 0, "LFU": 1, "MRU": 2}
policy_nums = [policy_map.get(p, 0) for p in policies]

fig3, ax3 = plt.subplots(figsize=(10, 3))
scatter = ax3.scatter(range(len(policies)), policy_nums, c=policy_nums, cmap='viridis', s=10)

ax3.set_yticks([0, 1, 2])
ax3.set_yticklabels(["LRU", "LFU", "MRU"])
ax3.set_xlabel("Evaluation Epoch")
ax3.set_ylabel("Chosen Policy")

# Add background coloring for workload phases if it aligns
st.pyplot(fig3)

st.success("Simulation Complete! You can see how the agent adapts its policy based on the workload.")
