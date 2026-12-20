"""Experimental Reinforcement Learning Departure Optimizer (FogSense RL).

SCIENTIFIC & SAFETY BOUNDARIES:
- Uses tabular **Q-Learning** ONLY for departure-time optimization — NEVER for
  primary fog classification (which remains supervised ML).
- Trained and evaluated strictly on **simulated historical weather episodes**.
- NEVER experiments on real travelers and NEVER claims simulation results prove
  improved real-world road safety.
- All recommendations are explicitly tagged `experimental = True`.

Environment:
  State  : (cur_risk_rank [0..3], next_1h_risk_rank [0..3], time_bucket [0..3], waited_hours [0..3])
  Actions: 0 = Depart now, 1 = Wait 1h, 2 = Wait 2h, 3 = Wait 3h (masked by remaining wait budget)
  Reward : Negative trip fog exposure (heavier penalty for HIGH / SEVERE hours) minus waiting penalty.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import MODELS_DIR, RISK_LEVELS

RL_POLICY_PATH = MODELS_DIR / "rl_q_policy.joblib"
RL_REPORT_PATH = MODELS_DIR / "rl_departure_report.json"

ACTION_LABELS: Dict[int, str] = {
    0: "Depart now",
    1: "Wait 1 hour",
    2: "Wait 2 hours",
    3: "Wait 3 hours",
}

# Risk exposure cost per hour of driving in each fog severity tier
# LOW=0.5, MODERATE=2.0, HIGH=6.0, SEVERE=11.0
EXPOSURE_COST: Dict[int, float] = {0: 0.5, 1: 2.0, 2: 6.0, 3: 11.0}
WAIT_PENALTY_PER_HOUR: float = 1.65
MAX_WAIT_HOURS: int = 3


def _time_bucket(hour: int) -> int:
    h = int(hour) % 24
    if 0 <= h <= 5:
        return 0  # Late night / pre-dawn dense fog window
    if 6 <= h <= 9:
        return 1  # Early morning radiative cooling peak
    if 10 <= h <= 16:
        return 2  # Daytime solar warming / clearing window
    return 3      # Evening cooling onset


def _encode_state(cur_risk: int, next_risk: int, hour: int, waited: int) -> Tuple[int, int, int, int]:
    return (
        int(np.clip(cur_risk, 0, 3)),
        int(np.clip(next_risk, 0, 3)),
        _time_bucket(hour),
        int(np.clip(waited, 0, MAX_WAIT_HOURS)),
    )


def _trip_fog_exposure(hourly_ranks: List[int], start_idx: int, duration_hours: int) -> Tuple[float, bool, bool]:
    """Compute cumulative risk exposure & HIGH/SEVERE flags over a journey window."""
    dur = max(1, int(duration_hours))
    end_idx = min(len(hourly_ranks), start_idx + dur)
    window = hourly_ranks[start_idx:end_idx] or [hourly_ranks[-1]]
    exposure = float(sum(EXPOSURE_COST[int(np.clip(r, 0, 3))] for r in window))
    has_high_or_sev = any(r >= 2 for r in window)
    has_sev = any(r >= 3 for r in window)
    return exposure, has_high_or_sev, has_sev


def _simulate_winter_episode(rng: np.random.Generator, horizon_hours: int = 12) -> Dict[str, Any]:
    """Generate a realistic 12-hour North India winter fog risk trajectory episode."""
    start_hour = int(rng.integers(3, 18))
    regime = str(rng.choice(["clear", "patchy", "dense_clearing", "persistent_dense"], p=[0.22, 0.28, 0.30, 0.20]))
    duration_hours = int(rng.integers(2, 5))

    ranks: List[int] = []
    for h_off in range(horizon_hours):
        h = (start_hour + h_off) % 24
        cooling = 1.0 if (h >= 21 or h <= 8) else (0.35 if h in (9, 19, 20) else 0.0)
        if regime == "clear":
            latent = 0.2 + 0.6 * cooling + float(rng.normal(0, 0.35))
        elif regime == "patchy":
            latent = 0.9 + 1.3 * cooling + float(rng.normal(0, 0.45))
        elif regime == "dense_clearing":
            latent = 0.4 + 2.8 * cooling + float(rng.normal(0, 0.35))
        else:
            latent = 2.0 + 1.4 * cooling + float(rng.normal(0, 0.35))
        ranks.append(int(np.clip(round(latent), 0, 3)))

    return {
        "start_hour": start_hour,
        "duration_hours": duration_hours,
        "regime": regime,
        "hourly_ranks": ranks,
    }


def _valid_actions(waited: int, max_wait: int = MAX_WAIT_HOURS) -> List[int]:
    rem = max(0, max_wait - waited)
    return [a for a in (0, 1, 2, 3) if a <= rem]


def train_and_evaluate_rl_departure(
    n_train_episodes: int = 4000,
    n_eval_episodes: int = 800,
    alpha: float = 0.12,
    gamma: float = 0.95,
    seed: int = 42,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train tabular Q-Learning departure policy and benchmark vs. 3 baselines."""
    rng = np.random.default_rng(seed)
    q_table: Dict[Tuple[int, int, int, int], np.ndarray] = {}

    def get_q(state: Tuple[int, int, int, int]) -> np.ndarray:
        if state not in q_table:
            q_table[state] = np.zeros(4, dtype=float)
        return q_table[state]

    # 1. Train Q-Learning agent strictly on simulated episodes
    for ep in range(n_train_episodes):
        eps = max(0.05, 0.90 * (1.0 - ep / max(n_train_episodes * 0.85, 1)))
        episode = _simulate_winter_episode(rng)
        ranks = episode["hourly_ranks"]
        dur = episode["duration_hours"]
        waited = 0
        t = 0

        while True:
            cur_r = ranks[t]
            nxt_r = ranks[min(t + 1, len(ranks) - 1)]
            state = _encode_state(cur_r, nxt_r, episode["start_hour"] + t, waited)
            actions = _valid_actions(waited)

            if waited >= MAX_WAIT_HOURS or t >= len(ranks) - dur:
                action = 0
            elif rng.random() < eps:
                action = int(rng.choice(actions))
            else:
                q_vals = get_q(state)
                action = max(actions, key=lambda a: float(q_vals[a]))

            if action == 0:
                exposure, _, _ = _trip_fog_exposure(ranks, t, dur)
                reward = -exposure
                get_q(state)[0] += alpha * (reward - get_q(state)[0])
                break

            next_waited = waited + action
            next_t = min(t + action, len(ranks) - 1)
            next_state = _encode_state(
                ranks[next_t],
                ranks[min(next_t + 1, len(ranks) - 1)],
                episode["start_hour"] + next_t,
                next_waited,
            )
            step_reward = -WAIT_PENALTY_PER_HOUR * action
            next_actions = _valid_actions(next_waited)
            best_next_q = max(float(get_q(next_state)[na]) for na in next_actions)
            get_q(state)[action] += alpha * (step_reward + gamma * best_next_q - get_q(state)[action])
            waited = next_waited
            t = next_t

    # 2. Fair evaluation on held-out simulated episodes
    eval_rng = np.random.default_rng(seed + 1000)
    eval_episodes = [_simulate_winter_episode(eval_rng) for _ in range(n_eval_episodes)]

    def eval_strategy(name: str, chooser) -> Dict[str, Any]:
        exposures: List[float] = []
        waits: List[int] = []
        high_flags: List[bool] = []
        sev_flags: List[bool] = []
        rewards: List[float] = []
        for ep in eval_episodes:
            wait_h = int(chooser(ep))
            exp_val, has_h, has_s = _trip_fog_exposure(ep["hourly_ranks"], wait_h, ep["duration_hours"])
            exposures.append(exp_val)
            waits.append(wait_h)
            high_flags.append(has_h)
            sev_flags.append(has_s)
            rewards.append(-exp_val - WAIT_PENALTY_PER_HOUR * wait_h)
        return {
            "strategy": name,
            "avg_fog_exposure": round(float(np.mean(exposures)), 2),
            "avg_wait_hours": round(float(np.mean(waits)), 2),
            "high_risk_departure_rate": round(float(np.mean(high_flags)), 4),
            "severe_departure_rate": round(float(np.mean(sev_flags)), 4),
            "mean_reward": round(float(np.mean(rewards)), 2),
        }

    def rl_chooser(ep: Dict[str, Any]) -> int:
        waited = 0
        t = 0
        ranks = ep["hourly_ranks"]
        while waited < MAX_WAIT_HOURS and t < len(ranks) - ep["duration_hours"]:
            state = _encode_state(ranks[t], ranks[min(t + 1, len(ranks) - 1)], ep["start_hour"] + t, waited)
            actions = _valid_actions(waited)
            q_vals = get_q(state)
            action = max(actions, key=lambda a: float(q_vals[a]))
            if action == 0:
                break
            waited += action
            t += action
        return waited

    def immediate_chooser(_ep: Dict[str, Any]) -> int:
        return 0

    def lowest_risk_unbounded(ep: Dict[str, Any]) -> int:
        max_start = min(6, max(0, len(ep["hourly_ranks"]) - ep["duration_hours"]))
        return min(range(max_start + 1), key=lambda w: (_trip_fog_exposure(ep["hourly_ranks"], w, ep["duration_hours"])[0], w))

    def lowest_risk_capped(ep: Dict[str, Any]) -> int:
        max_start = min(MAX_WAIT_HOURS, max(0, len(ep["hourly_ranks"]) - ep["duration_hours"]))
        return min(range(max_start + 1), key=lambda w: (_trip_fog_exposure(ep["hourly_ranks"], w, ep["duration_hours"])[0], w))

    comparison = [
        eval_strategy("Immediate Departure", immediate_chooser),
        eval_strategy("Lowest Risk (No Wait Limit, <=6h)", lowest_risk_unbounded),
        eval_strategy("Lowest Risk (Wait Cap <=3h)", lowest_risk_capped),
        eval_strategy("FogSense RL (Q-Learning, Experimental)", rl_chooser),
    ]

    report: Dict[str, Any] = {
        "ok": True,
        "experimental": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "Tabular Q-Learning",
        "train_episodes": int(n_train_episodes),
        "eval_episodes": int(n_eval_episodes),
        "states_learned": len(q_table),
        "wait_penalty_per_hour": WAIT_PENALTY_PER_HOUR,
        "max_wait_hours": MAX_WAIT_HOURS,
        "exposure_cost_map": {RISK_LEVELS[k]: v for k, v in EXPOSURE_COST.items()},
        "data_origin": "simulated_historical_weather",
        "comparison": comparison,
        "disclaimer": (
            "EXPERIMENTAL DECISION SUPPORT ONLY. Trained and evaluated on simulated winter fog "
            "episodes — NOT field-tested on real travelers. Simulation metrics do NOT prove "
            "improved real-world road safety. Always obey official advisories."
        ),
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "q_table": {str(k): v.tolist() for k, v in q_table.items()},
                "metadata": report,
            },
            RL_POLICY_PATH,
            compress=3,
        )
        RL_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def recommend_departure_action(
    hourly_ranks: List[int],
    current_hour: int,
    waited_hours: int = 0,
    policy_path: Path = RL_POLICY_PATH,
) -> Dict[str, Any]:
    """Return an experimental Q-Learning departure recommendation for live/forecast risk ranks."""
    if not hourly_ranks:
        return {"error": "No hourly fog risk ranks provided.", "experimental": True}

    if not policy_path.exists():
        train_and_evaluate_rl_departure(save_artifacts=True)

    bundle = joblib.load(policy_path)
    q_raw = bundle.get("q_table", {})
    cur_r = int(np.clip(hourly_ranks[0], 0, 3))
    nxt_r = int(np.clip(hourly_ranks[min(1, len(hourly_ranks) - 1)], 0, 3))
    state = _encode_state(cur_r, nxt_r, current_hour, waited_hours)
    actions = _valid_actions(waited_hours)
    q_vals = np.asarray(q_raw.get(str(state), [0.0, 0.0, 0.0, 0.0]), dtype=float)
    best_action = max(actions, key=lambda a: float(q_vals[a]))

    return {
        "experimental": True,
        "recommended_action_id": int(best_action),
        "recommended_action": ACTION_LABELS[best_action],
        "recommended_wait_hours": int(best_action),
        "current_risk_level": RISK_LEVELS[cur_r],
        "next_hour_risk_level": RISK_LEVELS[nxt_r],
        "q_values": {ACTION_LABELS[a]: round(float(q_vals[a]), 2) for a in actions},
        "state_encoded": {
            "cur_risk_rank": state[0],
            "next_1h_risk_rank": state[1],
            "time_bucket": state[2],
            "waited_hours": state[3],
        },
        "disclaimer": (
            "Experimental Q-Learning suggestion trained on simulated episodes — "
            "NOT guaranteed safe. Check official traffic & IMD advisories."
        ),
    }


def load_rl_report() -> Optional[Dict[str, Any]]:
    if RL_REPORT_PATH.exists():
        try:
            return json.loads(RL_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def main() -> None:
    report = train_and_evaluate_rl_departure()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
