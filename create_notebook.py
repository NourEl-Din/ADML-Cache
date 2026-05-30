import nbformat as nbf
import os

repo_dir = r'c:\Users\NOUR\.gemini\antigravity\scratch\MemorySimulator_AI'

def read_file(path):
    with open(os.path.join(repo_dir, path), 'r', encoding='utf-8') as f:
        lines = f.readlines()
        cleaned_lines = []
        for line in lines:
            if line.startswith('from .') or line.startswith('from domain') or line.startswith('from application') or line.startswith('from infrastructure'):
                continue
            if 'sys.path.append' in line or 'import sys' in line or 'import os' in line:
                continue
            cleaned_lines.append(line)
        return ''.join(cleaned_lines).strip()

try:
    nb = nbf.v4.new_notebook()

    nb.cells.append(nbf.v4.new_markdown_cell('# AI-Driven Memory Simulator'))
    nb.cells.append(nbf.v4.new_code_cell('!pip uninstall -y gym\n!pip install numpy scipy torch gymnasium stable-baselines3 pandas matplotlib nbformat'))

    nb.cells.append(nbf.v4.new_markdown_cell('## 1. Domain Entities & Models'))
    entities = read_file('domain/entities.py')
    cldm = read_file('domain/cldm_model.py')
    nb.cells.append(nbf.v4.new_code_cell(entities + '\n\n' + cldm))

    nb.cells.append(nbf.v4.new_markdown_cell('## 2. Simulator Engine'))
    sim_engine = read_file('domain/simulator_engine.py')
    nb.cells.append(nbf.v4.new_code_cell(sim_engine))

    nb.cells.append(nbf.v4.new_markdown_cell('## 3. Workload Generator'))
    workload_gen = read_file('domain/workload_generator.py')
    nb.cells.append(nbf.v4.new_code_cell(workload_gen))

    nb.cells.append(nbf.v4.new_markdown_cell('## 4. Application Services (HWP & Gym Environment)'))
    hwp = read_file('application/hwp_service.py')
    gym_env = read_file('application/gym_env.py')
    warnings_block = "import warnings\nwarnings.filterwarnings('ignore', category=DeprecationWarning)\n"
    nb.cells.append(nbf.v4.new_code_cell(warnings_block + hwp + '\n\n' + gym_env))

    nb.cells.append(nbf.v4.new_markdown_cell('## 5. Reinforcement Learning Agent'))
    rl_agent = read_file('infrastructure/rl_agent.py')
    nb.cells.append(nbf.v4.new_code_cell(rl_agent))

    nb.cells.append(nbf.v4.new_markdown_cell('## 6. Execution Loop'))
    execution = '''
import matplotlib.pyplot as plt

# Initialize the synthetic workload
generator = SyntheticWorkloadGenerator()
workload_df = generator.create_mixed_workload(total_length=50000)
print(f"Workload generated. Size: {len(workload_df)} accesses.")

# Initialize and train the agent
agent = MORLCAgent(workload_df=workload_df, epoch_size=100)
agent.train(total_timesteps=10000)

# Evaluate the agent
hit_rates, policies = agent.evaluate()
avg_hit_rate = sum(hit_rates) / len(hit_rates) if hit_rates else 0
print(f"\\nAverage Evaluation Hit Rate: {avg_hit_rate:.4f}")
print(f"Policies chosen during evaluation: {set(policies)}")

# Visualizations
plt.figure(figsize=(15, 5))

# Plot Hit Rate over time
plt.subplot(1, 2, 1)
plt.plot(hit_rates, label="Hit Rate", color="#2E86C1", alpha=0.8, linewidth=2)
plt.axhline(y=avg_hit_rate, color='#E74C3C', linestyle='--', label=f"Avg: {avg_hit_rate:.2f}")
plt.title("Hit Rate During Evaluation", fontsize=14, fontweight='bold')
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Hit Rate", fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Plot Policies over time
plt.subplot(1, 2, 2)
policy_mapping = {"LRU": 0, "LFU": 1, "MRU": 2}
policy_nums = [policy_mapping.get(p, 0) for p in policies]
scatter = plt.scatter(range(len(policies)), policy_nums, c=policy_nums, cmap='viridis', alpha=0.7)
plt.yticks([0, 1, 2], ["LRU", "LFU", "MRU"])
plt.title("Dynamic Policy Selection", fontsize=14, fontweight='bold')
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Selected Policy", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()
'''
    nb.cells.append(nbf.v4.new_code_cell(execution))

    nbf.write(nb, os.path.join(repo_dir, 'MemorySimulator.ipynb'))
    print('Notebook created successfully!')
except Exception as e:
    print(f"Failed: {e}")
