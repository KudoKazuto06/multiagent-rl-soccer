from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from .constants import TEAM_A, TEAM_B, POSSESSION_FREE, TRAIT_NAMES

Pos = Tuple[int, int]  # (x, y)


@dataclass
class Player:
    """A single player on the field."""
    player_id: int          # 0..3
    team: int               # TEAM_A or TEAM_B
    pos: Pos
    traits: Dict[str, float]  # keys in TRAIT_NAMES (values in [0,1])


@dataclass
class Ball:
    """Ball position and who owns it."""
    pos: Pos
    owner_id: int = POSSESSION_FREE  # POSSESSION_FREE or player_id (0..3)


@dataclass
class GameState:
    """Full game state for one episode."""
    players: List[Player]      # length 4: A1,A2,B1,B2 (or any consistent order)
    ball: Ball
    step_count: int = 0
    score_a: int = 0
    score_b: int = 0

    def get_player(self, player_id: int) -> Player:
        return self.players[player_id]

    def ball_owner(self) -> Optional[Player]:
        if self.ball.owner_id == POSSESSION_FREE:
            return None
        return self.get_player(self.ball.owner_id)

    def set_ball_owner(self, owner_id: int) -> None:
        self.ball.owner_id = owner_id
        if owner_id != POSSESSION_FREE:
            self.ball.pos = self.get_player(owner_id).pos

    def sync_ball_position(self) -> None:
        """If the ball is owned, keep ball.pos equal to owner's position."""
        if self.ball.owner_id != POSSESSION_FREE:
            self.ball.pos = self.get_player(self.ball.owner_id).pos