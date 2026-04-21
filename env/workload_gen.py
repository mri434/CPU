import numpy as np
from .process import Process


class WorkloadGenerator:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def generate(self, n=5):
        processes = []

        for i in range(n):
            arrival = self.rng.integers(0, 10)

            # Mix of interactive vs CPU-bound
            if self.rng.random() < 0.5:
                burst = self.rng.integers(2, 8)   # interactive
                interaction = True
            else:
                burst = self.rng.integers(10, 30) # CPU-bound
                interaction = False

            p = Process(i, arrival, burst)

            # 🔥 interaction signals
            p.inter_event_times = self._generate_interactions(interaction)

            processes.append(p)

        return processes

    def _generate_interactions(self, interactive):
        if interactive:
            return np.random.normal(1, 0.3, size=20)  # fast typing
        else:
            return np.random.normal(5, 1.5, size=20)  # slow / idle