import gymnasium as gym
from gymnasium import spaces
import numpy as np
import heapq

from models.burst_predictor import BurstPredictor


class CPUSchedulerEnv(gym.Env):

    def __init__(self, processes):
        super().__init__()

        self.processes = processes
        self.time = 0

        # 4 MLFQ queues (heap-based for CFS)
        self.queues = [[], [], [], []]

        self.quantums = [2, 4, 8, 16]

        self.current_process = None

        # ML predictor
        self.predictor = BurstPredictor()
        self.predictor.fit(self.processes)

        # Observation space
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # Actions: promote / stay / demote
        self.action_space = spaces.Discrete(3)

    # ----------------------------
    # RESET
    # ----------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.time = 0
        self.queues = [[], [], [], []]

        for p in self.processes:
            p.reset()
            # ✅ FIX: add pid as tie-breaker
            heapq.heappush(self.queues[0], (p.vruntime, p.pid, p))

        self.current_process = self._get_next_process()

        return self._get_state(), {}

    # ----------------------------
    # STEP
    # ----------------------------
    def step(self, action):
        p = self.current_process

        if p is None:
            return self._get_state(), 0.0, True, False, {}

        # RL decision
        if action == 0 and p.queue_level > 0:
            p.queue_level -= 1
        elif action == 2 and p.queue_level < 3:
            p.queue_level += 1

        quantum = self.quantums[p.queue_level]
        exec_time = min(quantum, p.remaining)

        # Execute
        for _ in range(exec_time):
            self.time += 1
            p.remaining -= 1
            p.vruntime += 1

            if p.start_time is None:
                p.start_time = self.time

            if p.remaining == 0:
                break

        # Reward
        reward = -exec_time

        if p.remaining == 0:
            reward += 10
            p.finish_time = self.time
        else:
            # ✅ FIX: add pid as tie-breaker
            heapq.heappush(
                self.queues[p.queue_level],
                (p.vruntime, p.pid, p)
            )

        # Next process
        self.current_process = self._get_next_process()

        terminated = self.current_process is None
        truncated = False

        return self._get_state(), reward, terminated, truncated, {}

    # ----------------------------
    # MLFQ + CFS selection
    # ----------------------------
    def _get_next_process(self):
        for level in range(4):
            if self.queues[level]:
                # ✅ FIX: unpack 3 values
                _, _, p = heapq.heappop(self.queues[level])
                return p
        return None

    # ----------------------------
    # STATE
    # ----------------------------
    def _get_state(self):
        if self.current_process is None:
            return np.zeros(4, dtype=np.float32)

        p = self.current_process

        pred, confidence = self.predictor.predict(p)

        queue_norm = p.queue_level / 3.0
        burst_flag = 1.0 if p.remaining < 5 else 0.0

        return np.array([
            queue_norm,
            float(pred),
            float(confidence),
            burst_flag
        ], dtype=np.float32)