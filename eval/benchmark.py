from env.workload_gen import WorkloadGenerator
from env.cpu_env import CPUSchedulerEnv
from models.ppo_agent import PPOAgent
from training.baselines import FCFS, RoundRobin, SJF
from eval.visualise import plot_comparison
import time


def avg(results):
    t = sum(r[0] for r in results) / len(results)
    r = sum(r[1] for r in results) / len(results)
    return t, r


def run_rl(env, agent):
    state, _ = env.reset()
    done = False

    while not done:
        action = agent.model.predict(state)[0]
        state, _, done, _, _ = env.step(action)

    results = []

    for p in env.processes:
        turnaround = p.finish_time - p.arrival
        response = p.start_time - p.arrival if p.start_time else 0
        results.append((turnaround, response))

    return results


def main():
    gen = WorkloadGenerator(seed=int(time.time()))
    processes = gen.generate(n=8)

    # RL
    env = CPUSchedulerEnv(processes)
    agent = PPOAgent(env)
    agent.load()

    rl_results = run_rl(env, agent)

    # Baselines
    fcfs = FCFS()
    rr = RoundRobin()
    sjf = SJF()

    fcfs_results = fcfs.run(processes)
    rr_results = rr.run(processes)
    sjf_results = sjf.run(processes)

    print("\n--- RESULTS ---")
    print("RL Scheduler:", avg(rl_results))
    print("FCFS:", avg(fcfs_results))
    print("Round Robin:", avg(rr_results))
    print("SJF:", avg(sjf_results))

    results = {
        "RL": avg(rl_results),
        "FCFS": avg(fcfs_results),
        "RR": avg(rr_results),
        "SJF": avg(sjf_results)
    }

    plot_comparison(results)


if __name__ == "__main__":
    main()