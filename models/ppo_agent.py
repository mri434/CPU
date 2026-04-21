from stable_baselines3 import PPO
from stable_baselines3.common.env_util import DummyVecEnv


class PPOAgent:
    def __init__(self, env):
        self.env = DummyVecEnv([lambda: env])

        self.model = PPO(
            "MlpPolicy",
            self.env,
            verbose=1,
            learning_rate=3e-4,
            gamma=0.99,
            n_steps=512,
            batch_size=64
        )

    def train(self, timesteps=10000):
        self.model.learn(total_timesteps=timesteps)

    def act(self, state):
        action, _ = self.model.predict(state)
        return action

    def save(self, path="ppo_scheduler"):
        self.model.save(path)

    def load(self, path="ppo_scheduler"):
        self.model = PPO.load(path, env=self.env)