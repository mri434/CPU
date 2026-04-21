import time
from env.workload_gen import WorkloadGenerator
from env.cpu_env import CPUSchedulerEnv
from models.ppo_agent import PPOAgent


def print_process(p):
    return f"P{p.pid}(Q{p.queue_level}, rem={p.remaining}, vr={p.vruntime:.1f})"


def main():
    print("\n=== RL CPU Scheduler Live Demo ===\n")

    # Generate workload
    gen = WorkloadGenerator(seed=1)
    processes = gen.generate(n=5)

    # Create env
    env = CPUSchedulerEnv(processes)

    # Load trained agent
    agent = PPOAgent(env)
    agent.load()

    state, _ = env.reset()
    done = False
    step = 0

    while not done:
        step += 1
        p = env.current_process

        print(f"\n--- Step {step} ---")
        print("Current Process:", print_process(p))

        # Show ML prediction
        pred, conf = env.predictor.predict(p)
        type_str = "Interactive" if pred == 1 else "CPU-bound"
        print(f"ML Prediction: {type_str} (confidence={conf:.2f})")

        # RL decision
        action = agent.model.predict(state)[0]
        if hasattr(action, 'item'):
            action = action.item()
        action_map = {0: "Promote", 1: "Stay", 2: "Demote"}
        print(f"RL Action: {action_map[action]}")

        # Step
        state, reward, done, _, _ = env.step(action)

        print(f"Reward: {reward}")
        print("Queues snapshot:")

        for i, q in enumerate(env.queues):
            print(f"Q{i}:", [f"P{proc.pid}" for _, _, proc in q])

        time.sleep(1)  # slow down for demo

    print("\n=== Execution Complete ===")


if __name__ == "__main__":
    main()