"""A small, transparent Poisson model of a football match.

Each team has an attack and a defence rating relative to its league average
(1.0 = average), learned from past goals. Expected goals:

    lambda_home = avg * attack_home * defence_away * sqrt(home_advantage)
    lambda_away = avg * attack_away * defence_home / sqrt(home_advantage)

Independent Poisson goals give a full score matrix, from which every market
follows (1X2, over/under, both teams to score, most likely scores). It is
deliberately simple and explainable -- the assistant compares it with the
*market's* fair probability, which is the sharper reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_GOALS = 10


@dataclass(frozen=True)
class Prediction:
    xg_home: float
    xg_away: float
    home: float
    draw: float
    away: float
    over_2_5: float
    btts: float
    top_scores: tuple[tuple[str, float], ...]


def _poisson(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


def predict(league: dict, home: str, away: str) -> Prediction:
    r = league["ratings"]
    avg, ha = league["avg_goals_per_team"], league["home_advantage"]
    lam_h = avg * r[home]["attack"] * r[away]["defense"] * math.sqrt(ha)
    lam_a = avg * r[away]["attack"] * r[home]["defense"] / math.sqrt(ha)
    ph = [_poisson(i, lam_h) for i in range(MAX_GOALS + 1)]
    pa = [_poisson(j, lam_a) for j in range(MAX_GOALS + 1)]
    cells = {(i, j): ph[i] * pa[j] for i in range(MAX_GOALS + 1) for j in range(MAX_GOALS + 1)}
    total = sum(cells.values())
    cells = {k: v / total for k, v in cells.items()}
    home_w = sum(v for (i, j), v in cells.items() if i > j)
    draw = sum(v for (i, j), v in cells.items() if i == j)
    over = sum(v for (i, j), v in cells.items() if i + j > 2)
    btts = sum(v for (i, j), v in cells.items() if i > 0 and j > 0)
    top = sorted(cells.items(), key=lambda kv: -kv[1])[:3]
    return Prediction(round(lam_h, 2), round(lam_a, 2), home_w, draw, 1 - home_w - draw, over, btts,
                      tuple((f"{i}-{j}", p) for (i, j), p in top))
