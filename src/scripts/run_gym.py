import numpy as np
from src.env.gym_env import SoccerGymEnv

def main():
    env = SoccerGymEnv(seed=0)
    obs, info = env.reset()
    print("obs shape:", obs.shape)

    for i in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(i, "action", action, "reward", reward, "term", terminated, "trunc", truncated)
        if terminated or truncated:
            obs, info = env.reset()

if __name__ == "__main__":
    main()