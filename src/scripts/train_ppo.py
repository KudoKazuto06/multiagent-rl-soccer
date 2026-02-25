import os
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from src.env.gym_env import SoccerGymEnv


def evaluate(model: PPO, n_games: int = 20, seed: int = 123) -> dict:
    env = SoccerGymEnv(seed=seed)
    wins = 0
    losses = 0
    draws = 0
    total_reward = 0.0

    for _ in range(n_games):
        obs, info = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        total_reward += ep_reward

        score = info.get("score", {"a": 0, "b": 0})
        a, b = score["a"], score["b"]
        if a > b:
            wins += 1
        elif b > a:
            losses += 1
        else:
            draws += 1

    return {
        "games": n_games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "avg_reward": total_reward / n_games,
    }


def main():
    os.makedirs("models", exist_ok=True)

    # Vectorized env for faster learning
    env = make_vec_env(lambda: SoccerGymEnv(seed=0), n_envs=8)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        learning_rate=3e-4,
        ent_coef=0.01,
    )

    # Start small first; increase later (e.g. 500k-2M timesteps)
    model.learn(total_timesteps=200_000)

    model_path = "models/ppo_soccer_v1"
    model.save(model_path)
    print(f"Saved model to: {model_path}")

    stats = evaluate(model, n_games=30)
    print("Eval stats:", stats)


if __name__ == "__main__":
    main()