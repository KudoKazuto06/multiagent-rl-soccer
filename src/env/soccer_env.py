from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np

from .constants import (
    GRID_WIDTH,
    GRID_HEIGHT,
    GOAL_Y_POSITIONS,
    MAX_STEPS,
    TEAM_A,
    TEAM_B,
    POSSESSION_FREE,
    TRAIT_NAMES,
    NUM_ACTIONS,
    ACTION_STAY,
)
from .models import Player, Ball, GameState, Pos


class SoccerEnv:
    """
    2v2 grid soccer environment (custom, Gym-like).
    Team A will be the learning team (reward from Team A perspective).
    """

    def __init__(self, seed: int | None = None):
        self.np_random = np.random.default_rng(seed)
        self.state: GameState | None = None

    # ----------------------------
    # Public API (Gym-like)
    # ----------------------------
    def reset(self) -> Tuple[np.ndarray, Dict]:
        """
        Returns:
            obs: np.ndarray
            info: dict
        """
        players = self._spawn_players_with_traits()
        ball = Ball(pos=self._kickoff_ball_pos(), owner_id=POSSESSION_FREE)

        self.state = GameState(players=players, ball=ball, step_count=0, score_a=0, score_b=0)
        obs = self._get_obs()

        info = {
            "players": [asdict(p) for p in self.state.players],
            "ball": asdict(self.state.ball),
        }
        return obs, info

    def step(self, actions: List[int]) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Placeholder for now.
        actions: list of 4 ints (A1,A2,B1,B2), each in [0, NUM_ACTIONS-1]

        Returns: obs, reward, terminated, truncated, info
        """
        assert self.state is not None, "Call reset() before step()."
        assert len(actions) == 4, "Need 4 actions: [A1, A2, B1, B2]."
        for a in actions:
            assert 0 <= a < NUM_ACTIONS
        
        prev_score_a = self.state.score_a
        prev_score_b = self.state.score_b

        # TODO (next steps): apply movement, possession, pass, shoot, rewards
        # Apply movement
        self._apply_movement(actions)

        # Pickup/steal after movement
        self._apply_possession_rules()

        # Pass (may change possession)
        pass_info = self._apply_pass_if_any(actions)

        # Shoot (may end episode + score)
        shot_info = self._apply_shot_if_any(actions)

        # Sync ball if owned
        self.state.sync_ball_position()

        self.state.step_count += 1

        obs = self._get_obs()
        reward = -0.001
        
        # Goal rewards (based on score change)
        if self.state.score_a > prev_score_a:
            reward += 1.0
        elif self.state.score_b > prev_score_b:
            reward -= 1.0
            
        # Pass bonus (only if Team A completed a pass)
        # A pass is Team A if the passer is on Team A; we infer via owner action at time of pass.
        # Simple v1: if pass completed and the new owner is A1/A2, count it as Team A pass.
        if pass_info.get("pass_completed", False):
            new_owner = self.state.ball.owner_id
            if new_owner in (0, 1):
                reward += 0.02
        
        terminated = bool(shot_info.get("goal", False))
        truncated = self.state.step_count >= MAX_STEPS

        info = {
            "pass": pass_info,
            "shot": shot_info,
            "score": {"a": self.state.score_a, "b": self.state.score_b},
        }

        return obs, reward, terminated, truncated, info

    # ----------------------------
    # Spawning + traits
    # ----------------------------
    def _spawn_players_with_traits(self) -> List[Player]:
        """
        Player IDs:
          0 = A1, 1 = A2, 2 = B1, 3 = B2
        """
        # Fixed starting positions (you can randomize later)
        # Team A starts on the left, Team B on the right
        a_positions: List[Pos] = [(2, 3), (2, 4)]
        b_positions: List[Pos] = [(GRID_WIDTH - 3, 3), (GRID_WIDTH - 3, 4)]

        players: List[Player] = []
        # Team A
        players.append(Player(player_id=0, team=TEAM_A, pos=a_positions[0], traits=self._sample_traits()))
        players.append(Player(player_id=1, team=TEAM_A, pos=a_positions[1], traits=self._sample_traits()))
        # Team B
        players.append(Player(player_id=2, team=TEAM_B, pos=b_positions[0], traits=self._sample_traits()))
        players.append(Player(player_id=3, team=TEAM_B, pos=b_positions[1], traits=self._sample_traits()))

        return players

    def _sample_traits(self) -> Dict[str, float]:
        """
        Sample player traits in [0,1].
        Later we can switch to archetypes or different distributions.
        """
        vals = self.np_random.random(len(TRAIT_NAMES))  # uniform [0,1)
        return {name: float(v) for name, v in zip(TRAIT_NAMES, vals)}

    def _kickoff_ball_pos(self) -> Pos:
        # Center-ish kickoff
        return (GRID_WIDTH // 2, GRID_HEIGHT // 2)

    # ----------------------------
    # Observation
    # ----------------------------
    def _get_obs(self) -> np.ndarray:
        """
        Observation vector:
          - positions of 4 players (x,y)*4 => 8
          - ball position (x,y) => 2
          - possession one-hot (free, p0, p1, p2, p3) => 5
          - traits of 4 players (5 each) => 20
        Total = 35
        """
        assert self.state is not None

        obs: List[float] = []

        # Player positions
        for p in self.state.players:
            obs.extend([p.pos[0], p.pos[1]])

        # Ball position
        obs.extend([self.state.ball.pos[0], self.state.ball.pos[1]])

        # Possession one-hot
        poss = [0.0] * 5  # free + 4 players
        if self.state.ball.owner_id == POSSESSION_FREE:
            poss[0] = 1.0
        else:
            poss[1 + self.state.ball.owner_id] = 1.0
        obs.extend(poss)

        # Traits
        for p in self.state.players:
            for tname in TRAIT_NAMES:
                obs.append(float(p.traits[tname]))

        return np.array(obs, dtype=np.float32)
    
    def _apply_movement(self, actions: List[int]) -> None:
        assert self.state is not None

        # Current positions
        current_positions = {p.player_id: p.pos for p in self.state.players}

        # Proposed positions (start as "no move")
        proposed = dict(current_positions)

        def in_bounds(pos: Pos) -> bool:
            x, y = pos
            return 0 <= x < GRID_WIDTH and 0 <= y < GRID_HEIGHT

        # Compute intended move for each player
        for pid, a in enumerate(actions):
            x, y = current_positions[pid]

            if a == 1:      # up
                nxt = (x, y - 1)
            elif a == 2:    # down
                nxt = (x, y + 1)
            elif a == 3:    # left
                nxt = (x - 1, y)
            elif a == 4:    # right
                nxt = (x + 1, y)
            else:
                nxt = (x, y)  # stay / pass / shoot treated as no-move here

            if in_bounds(nxt):
                proposed[pid] = nxt
            else:
                proposed[pid] = (x, y)

        # Detect collisions: multiple players wanting same tile
        target_to_pids: Dict[Pos, List[int]] = {}
        for pid, tgt in proposed.items():
            target_to_pids.setdefault(tgt, []).append(pid)

        blocked = set()
        for tgt, pids in target_to_pids.items():
            if len(pids) > 1:
                # everyone trying to go to same tile is blocked
                blocked.update(pids)

        # Also block moving into someone who is staying put on that tile
        # (i.e., if pid wants tile of other, but other remains there)
        for pid, tgt in proposed.items():
            if pid in blocked:
                continue
            if tgt == current_positions[pid]:
                continue  # not moving

            for other_id, other_cur in current_positions.items():
                if other_id == pid:
                    continue
                if other_cur == tgt:
                    # other occupies tgt currently
                    # if other is not moving away, block pid
                    if proposed[other_id] == other_cur:
                        blocked.add(pid)

        # Apply final positions
        for p in self.state.players:
            if p.player_id in blocked:
                p.pos = current_positions[p.player_id]
            else:
                p.pos = proposed[p.player_id]

        # Keep ball with owner if owned
        self.state.sync_ball_position()
        
    def _manhattan(self, a: Pos, b: Pos) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])


    def _clip(self, x: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, x)))


    def _apply_possession_rules(self) -> None:
        """
        - If ball is free and a player is on the ball tile => pickup
        - If ball is owned and an opponent is adjacent => contest steal chance
        """
        assert self.state is not None
        ball = self.state.ball

        # 1) Pickup if free
        if ball.owner_id == POSSESSION_FREE:
            for p in self.state.players:
                if p.pos == ball.pos:
                    self.state.set_ball_owner(p.player_id)
                    return  # pickup resolves possession immediately

        # 2) Contest if owned
        owner = self.state.ball_owner()
        if owner is None:
            return

        owner_pos = owner.pos
        owner_team = owner.team

        # Find adjacent opponents
        adjacent_opponents = []
        for opp in self.state.players:
            if opp.team == owner_team:
                continue
            if self._manhattan(opp.pos, owner_pos) == 1:
                adjacent_opponents.append(opp)

        if not adjacent_opponents:
            return

        # Choose the best tackler (max tackle trait) to attempt the steal
        best = max(adjacent_opponents, key=lambda p: p.traits["tackle"])

        tackle = best.traits["tackle"]
        carrier_speed = owner.traits["speed"]

        # Simple steal probability model (tune later)
        # Base 0.20; tackler advantage increases, carrier speed reduces
        p_steal = 0.20 + 0.60 * (tackle - carrier_speed)
        p_steal = self._clip(p_steal, 0.05, 0.80)

        if self.np_random.random() < p_steal:
            self.state.set_ball_owner(best.player_id)
            
    def _teammate_id(self, player_id: int) -> int:
        # Team A: 0 <-> 1, Team B: 2 <-> 3
        if player_id == 0:
            return 1
        if player_id == 1:
            return 0
        if player_id == 2:
            return 3
        if player_id == 3:
            return 2
        raise ValueError("Invalid player_id")


    def _near_pass_zone(self, passer_pos: Pos, receiver_pos: Pos, opp_pos: Pos) -> bool:
        """
        Simple "near the pass" heuristic:
        opponent is within distance <= 2 of passer OR receiver.
        """
        return (self._manhattan(opp_pos, passer_pos) <= 2) or (self._manhattan(opp_pos, receiver_pos) <= 2)


    def _apply_pass_if_any(self, actions: List[int]) -> Dict:
        """
        If the ball owner took ACTION_PASS, attempt a pass.
        Returns info dict about what happened.
        """
        assert self.state is not None
        info: Dict = {"pass_attempted": False, "pass_completed": False, "pass_intercepted": False}

        owner = self.state.ball_owner()
        if owner is None:
            return info

        owner_id = owner.player_id
        if actions[owner_id] != 5:  # ACTION_PASS == 5
            return info

        info["pass_attempted"] = True

        receiver_id = self._teammate_id(owner_id)
        receiver = self.state.get_player(receiver_id)

        passer_pos = owner.pos
        receiver_pos = receiver.pos
        dist = self._manhattan(passer_pos, receiver_pos)

        passer_skill = owner.traits["pass"]

        # Pass completion probability (tune later)
        # base high; decreases with distance; boosted by passer skill
        p_complete = 0.85 - 0.05 * dist + 0.35 * (passer_skill - 0.5)
        p_complete = self._clip(p_complete, 0.05, 0.95)

        # Interception probability
        opponents = [p for p in self.state.players if p.team != owner.team]
        best_intercept = max(opponents, key=lambda p: p.traits["intercept"])
        intercept_skill = best_intercept.traits["intercept"]

        near_count = sum(1 for opp in opponents if self._near_pass_zone(passer_pos, receiver_pos, opp.pos))

        p_intercept = 0.05 + 0.35 * intercept_skill + 0.02 * dist + 0.06 * near_count
        p_intercept = self._clip(p_intercept, 0.05, 0.60)

        # Resolve: interception first, then completion
        r = self.np_random.random()
        if r < p_intercept:
            info["pass_intercepted"] = True
            # Give possession to the best interceptor (simple rule)
            self.state.set_ball_owner(best_intercept.player_id)
            return info

        r2 = self.np_random.random()
        if r2 < p_complete:
            info["pass_completed"] = True
            self.state.set_ball_owner(receiver_id)
            return info

        # Failed pass -> ball becomes free at receiver position (simple)
        self.state.ball.owner_id = POSSESSION_FREE
        self.state.ball.pos = receiver_pos
        return info
    
    def _goal_tiles_for_team(self, attacking_team: int) -> List[Pos]:
        """
        If Team A attacks right goal, Team B attacks left goal.
        Team A goal is on the left edge, Team B goal is on the right edge.
        """
        if attacking_team == TEAM_A:
            # attacking right goal
            x = GRID_WIDTH - 1
        else:
            # attacking left goal
            x = 0
        return [(x, y) for y in GOAL_Y_POSITIONS]


    def _goal_center_for_team(self, attacking_team: int) -> Pos:
        tiles = self._goal_tiles_for_team(attacking_team)
        # center-ish: average y, fixed x
        x = tiles[0][0]
        y = int(round(sum(t[1] for t in tiles) / len(tiles)))
        return (x, y)


    def _adjacent_opponent_count(self, player: Player) -> int:
        assert self.state is not None
        return sum(
            1
            for p in self.state.players
            if p.team != player.team and self._manhattan(p.pos, player.pos) == 1
        )


    def _apply_shot_if_any(self, actions: List[int]) -> Dict:
        """
        If ball owner took ACTION_SHOOT, attempt a shot.
        Returns dict with shot outcome and termination flag.
        """
        assert self.state is not None
        info: Dict = {"shot_attempted": False, "goal": False, "p_goal": 0.0}

        owner = self.state.ball_owner()
        if owner is None:
            return info

        owner_id = owner.player_id
        if actions[owner_id] != 6:  # ACTION_SHOOT == 6
            return info

        info["shot_attempted"] = True

        # Distance to opponent goal center
        goal_center = self._goal_center_for_team(owner.team)
        d = self._manhattan(owner.pos, goal_center)

        shoot_skill = owner.traits["shoot"]
        pressure = self._adjacent_opponent_count(owner)

        # Goal probability model (tune later)
        # Higher shoot -> higher chance
        # Further distance and pressure -> lower chance
        p_goal = 0.25 + 0.60 * shoot_skill - 0.06 * d - 0.12 * pressure
        p_goal = self._clip(p_goal, 0.02, 0.95)
        info["p_goal"] = float(p_goal)

        if self.np_random.random() < p_goal:
            info["goal"] = True
            # Update score
            if owner.team == TEAM_A:
                self.state.score_a += 1
            else:
                self.state.score_b += 1
            return info

        # Miss: ball becomes free near the goal (simple rebound)
        # Put ball at one of the goal tiles (random) or adjacent inward tile
        goal_tiles = self._goal_tiles_for_team(owner.team)
        chosen = goal_tiles[int(self.np_random.integers(0, len(goal_tiles)))]
        gx, gy = chosen

        # Rebound one tile inward from goal line (so it's playable)
        if owner.team == TEAM_A:
            # shot toward right goal, rebound inward to the left
            rebound = (gx - 1, gy)
        else:
            # shot toward left goal, rebound inward to the right
            rebound = (gx + 1, gy)

        # Ensure in bounds
        rx, ry = rebound
        rx = max(0, min(GRID_WIDTH - 1, rx))
        ry = max(0, min(GRID_HEIGHT - 1, ry))

        self.state.ball.owner_id = POSSESSION_FREE
        self.state.ball.pos = (rx, ry)
        return info
    
    def scripted_actions_team_b(self) -> List[int]:
        """
        Returns actions [a_b1, a_b2] for players 2 and 3 (Team B).
        Simple heuristic bot.
        """
        assert self.state is not None

        def move_toward(src: Pos, dst: Pos) -> int:
            sx, sy = src
            dx, dy = dst
            if abs(dx - sx) > abs(dy - sy):
                return 4 if dx > sx else 3  # right/left
            if dy > sy:
                return 2  # down
            if dy < sy:
                return 1  # up
            return 0  # stay

        ball = self.state.ball
        b1 = self.state.players[2]
        b2 = self.state.players[3]

        left_goal_center = (0, int(round(sum(GOAL_Y_POSITIONS) / len(GOAL_Y_POSITIONS))))

        actions = [0, 0]  # for B1,B2

        owner = self.state.ball_owner()
        owner_id = ball.owner_id

        for idx, p in enumerate([b1, b2]):  # idx 0->B1, 1->B2
            if owner_id == p.player_id:
                # I have ball: go to goal, shoot if close
                d = self._manhattan(p.pos, left_goal_center)
                if d <= 3:
                    actions[idx] = 6  # SHOOT
                else:
                    actions[idx] = move_toward(p.pos, left_goal_center)
            else:
                # I don't have ball
                if owner is None:
                    # ball free: chase ball
                    actions[idx] = move_toward(p.pos, ball.pos)
                else:
                    if owner.team == TEAM_B:
                        # teammate has ball: support by moving a bit toward goal but near teammate
                        support_target = owner.pos
                        actions[idx] = move_toward(p.pos, support_target)
                    else:
                        # opponent has ball: chase ball carrier
                        actions[idx] = move_toward(p.pos, owner.pos)

        return actions