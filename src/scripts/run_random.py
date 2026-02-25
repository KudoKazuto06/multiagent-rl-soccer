from src.env.soccer_env import SoccerEnv
from src.env.constants import (
    ACTION_RIGHT,
    ACTION_DOWN,
    ACTION_STAY,
    ACTION_PASS,
    POSSESSION_FREE,
)


def main():
    env = SoccerEnv(seed=42)

    obs, info = env.reset()
    print("Reset OK")
    print("Obs shape:", obs.shape)
    print("Initial ball:", info["ball"])
    print("A1 start pos:", env.state.players[0].pos)  # type: ignore
    print("A2 start pos:", env.state.players[1].pos)  # type: ignore
    print("B1 start pos:", env.state.players[2].pos)  # type: ignore
    print("B2 start pos:", env.state.players[3].pos)  # type: ignore

    # Plan only controls Team A (A1, A2). Team B will be scripted each step.
    # A1 starts at (2,3). Ball starts at (6,4).
    # Move A1: R, R, R, R, DOWN -> pickup, then PASS to A2.
    plan = [
        [ACTION_RIGHT, ACTION_STAY],
        [ACTION_RIGHT, ACTION_STAY],
        [ACTION_RIGHT, ACTION_STAY],
        [ACTION_RIGHT, ACTION_STAY],
        [ACTION_DOWN,  ACTION_STAY],  # pickup
        [ACTION_PASS,  ACTION_STAY],  # pass attempt
    ]

    for i, (a1_action, a2_action) in enumerate(plan, start=1):
        # Scripted opponent actions for B1,B2 (computed from CURRENT state)
        b1_action, b2_action = env.scripted_actions_team_b()

        # Full action list: [A1, A2, B1, B2]
        actions = [a1_action, a2_action, b1_action, b2_action]

        obs, reward, terminated, truncated, info = env.step(actions)

        owner = env.state.ball.owner_id  # type: ignore
        owner_str = "FREE" if owner == POSSESSION_FREE else f"P{owner}"

        print(
            f"Step {i}: actions={actions} "
            f"A1={env.state.players[0].pos} A2={env.state.players[1].pos} "
            f"B1={env.state.players[2].pos} B2={env.state.players[3].pos} "
            f"owner={owner_str} ball={env.state.ball.pos} reward={reward} info={info}"
        )  # type: ignore

        if terminated or truncated:
            break


if __name__ == "__main__":
    main()

# Run:
# python -m src.scripts.run_random