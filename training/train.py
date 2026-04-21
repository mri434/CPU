from env.workload_gen import WorkloadGenerator
from env.cpu_env import CPUSchedulerEnv
from models.ppo_agent import PPOAgent


def main():
    # Generate workload
    gen = WorkloadGenerator()
    processes = gen.generate(n=8)

    # Create environment
    env = CPUSchedulerEnv(processes)

    # Create agent
    agent = PPOAgent(env)

    # Train
    print("Training PPO agent...")
    agent.train(timesteps=20000)

    # Save model
    agent.save()

    print("Training complete!")


if __name__ == "__main__":
    main()