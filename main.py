import argparse
from domain.workload_generator import SyntheticWorkloadGenerator
from infrastructure.rl_agent import MORLCAgent

def main():
    parser = argparse.ArgumentParser(description="AI-Driven Memory Simulator")
    parser.add_argument("--mode", type=str, choices=["train", "eval", "dashboard"], default="train", help="Mode to run")
    parser.add_argument("--steps", type=int, default=10000, help="Number of training steps")
    
    args = parser.parse_args()
    
    if args.mode == "dashboard":
        import subprocess
        print("Starting Streamlit Dashboard...")
        subprocess.run(["streamlit", "run", "presentation/dashboard.py"])
        return

    print("1. Generating Synthetic Workload...")
    generator = SyntheticWorkloadGenerator()
    # Generate 50k accesses (3 distinct phases)
    workload_df = generator.create_mixed_workload(total_length=50000)
    print(f"Workload generated. Size: {len(workload_df)} accesses.")
    
    print("2. Initializing MORLC Agent...")
    # Epoch size = 100 accesses per step
    agent = MORLCAgent(workload_df=workload_df, epoch_size=100)
    
    if args.mode == "train":
        agent.train(total_timesteps=args.steps)
        # Optionally save the model
        agent.model.save("trained_morlc_agent")
        print("Model saved to 'trained_morlc_agent.zip'")
        
        # Evaluate right after training
        print("\n--- Quick Evaluation ---")
        hit_rates, policies = agent.evaluate()
        avg_hit_rate = sum(hit_rates) / len(hit_rates) if hit_rates else 0
        print(f"Average Evaluation Hit Rate: {avg_hit_rate:.4f}")
        print("Policies chosen during evaluation:", set(policies))
        
    elif args.mode == "eval":
        # Note: You'd need to load the model first in a real scenario
        # agent.model = PPO.load("trained_morlc_agent")
        print("Evaluating agent...")
        hit_rates, policies = agent.evaluate()
        print(f"Average Hit Rate: {sum(hit_rates)/len(hit_rates):.4f}")

if __name__ == "__main__":
    main()
