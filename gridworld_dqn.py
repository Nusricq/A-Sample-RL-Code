#!/usr/bin/env python3
"""
Single-file GridWorld DQN (PyTorch)

- Minimal, self-contained example of training a DQN agent on a simple GridWorld.
- Environment and agent are both implemented in this single file.
- CLI supports training and evaluation with a saved model.

Example usage:

Train:
    python gridworld_dqn.py --train --episodes 5000 --rows 5 --cols 5 --seed 0 --save-model artifacts/dqn.pt

Eval:
    python gridworld_dqn.py --eval --episodes 100 --rows 5 --cols 5 --load-model artifacts/dqn.pt --render

Requirements:
    pip install -r requirements.txt

Acceptance:
- After training with default settings on a 5x5 grid (no pits/walls), greedy policy should reach Goal in at least 95% of 100 evaluation episodes.
- Simple ASCII render shows sensible path.

Notes:
- Observations are integer state IDs: state_id = row * cols + col.
- Agent network consumes one-hot encoding of the state ID.
- Rewards: -1 per step, +10 on Goal (terminal), -10 on Pit (terminal).
- Actions: 0=Up, 1=Down, 2=Left, 3=Right. Out-of-bounds or into a wall keeps position.
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
from collections import deque
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch import optim
except Exception as e:  # pragma: no cover - informative message if torch missing
    print("This script requires PyTorch. Please install with: pip install torch", file=sys.stderr)
    raise


Position = Tuple[int, int]


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_positions(spec: Optional[str]) -> List[Position]:
    """
    Parse a string containing positions into a list of (row, col) integer tuples.

    Accepted forms (examples):
    - "1,2;3,4" (semicolon-separated)
    - "1,2 3,4" (space-separated)
    - "(1,2),(3,4)" or "[(1,2), (3,4)]"
    - "" (empty or None -> empty list)
    """
    if not spec:
        return []
    # Use regex to find all integer pairs like r,c with optional whitespace/parentheses
    pairs = re.findall(r"(-?\d+)\s*,\s*(-?\d+)", spec)
    res: List[Position] = []
    for r_str, c_str in pairs:
        r, c = int(r_str), int(c_str)
        res.append((r, c))
    return res


class GridWorldEnv:
    """
    Simple N x M grid world.

    - Start S at (0,0) unless specified
    - Goal G at (rows-1, cols-1) unless specified
    - Walls # and Pits P supplied as lists of coordinates

    Observations: integer state ID: state = r * cols + c
    Actions: 0=Up, 1=Down, 2=Left, 3=Right
    Rewards: -1 per step; +10 on reaching G (terminal); -10 on falling into P (terminal)
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        walls: Optional[Iterable[Position]] = None,
        pits: Optional[Iterable[Position]] = None,
        start: Position = (0, 0),
        goal: Optional[Position] = None,
        step_reward: float = -1.0,
        goal_reward: float = 10.0,
        pit_reward: float = -10.0,
        max_steps: Optional[int] = None,
    ) -> None:
        assert rows >= 2 and cols >= 2, "Grid must be at least 2x2"
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal if goal is not None else (rows - 1, cols - 1)
        self.step_reward = float(step_reward)
        self.goal_reward = float(goal_reward)
        self.pit_reward = float(pit_reward)
        self.max_steps = max_steps if max_steps is not None else rows * cols * 4

        self._walls = set(walls or [])
        self._pits = set(pits or [])

        # Validate positions
        def _in_bounds(pos: Position) -> bool:
            r, c = pos
            return 0 <= r < self.rows and 0 <= c < self.cols

        assert _in_bounds(self.start), "Start out of bounds"
        assert _in_bounds(self.goal), "Goal out of bounds"
        # Prevent collisions on S and G
        if self.start in self._walls:
            self._walls.remove(self.start)
        if self.goal in self._walls:
            self._walls.remove(self.goal)
        if self.start in self._pits:
            self._pits.remove(self.start)
        if self.goal in self._pits:
            self._pits.remove(self.goal)

        for w in list(self._walls):
            assert _in_bounds(w), f"Wall {w} out of bounds"
        for p in list(self._pits):
            assert _in_bounds(p), f"Pit {p} out of bounds"

        self._state: Position = self.start
        self._steps = 0

    @property
    def n_states(self) -> int:
        return self.rows * self.cols

    @property
    def n_actions(self) -> int:
        return 4

    def _pos_to_state(self, pos: Position) -> int:
        r, c = pos
        return r * self.cols + c

    def _state_to_pos(self, s: int) -> Position:
        r = s // self.cols
        c = s % self.cols
        return (r, c)

    def reset(self) -> int:
        self._state = self.start
        self._steps = 0
        return self._pos_to_state(self._state)

    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        Take an action in {0,1,2,3} = {Up,Down,Left,Right}.
        If moving out of bounds or into a wall, the agent stays in place.
        Returns: next_state_id, reward, done
        """
        assert 0 <= action < 4
        r, c = self._state
        nr, nc = r, c
        if action == 0:  # up
            nr = r - 1
        elif action == 1:  # down
            nr = r + 1
        elif action == 2:  # left
            nc = c - 1
        elif action == 3:  # right
            nc = c + 1

        # Check bounds
        if not (0 <= nr < self.rows and 0 <= nc < self.cols):
            nr, nc = r, c

        # Check walls: moving into a wall leaves you in place
        if (nr, nc) in self._walls:
            nr, nc = r, c

        self._state = (nr, nc)
        self._steps += 1

        # Terminal checks
        if self._state == self.goal:
            return self._pos_to_state(self._state), self.goal_reward, True
        if self._state in self._pits:
            return self._pos_to_state(self._state), self.pit_reward, True

        # Step penalty
        if self._steps >= self.max_steps:
            # If max steps reached, end episode with step penalty
            return self._pos_to_state(self._state), self.step_reward, True

        return self._pos_to_state(self._state), self.step_reward, False

    def render(self, agent: Optional[Position] = None) -> str:
        """
        Render ASCII grid. If agent=None, use current env state.
        Legend: S=start, G=goal, #=wall, P=pit, A=agent
        """
        grid = [["."] * self.cols for _ in range(self.rows)]
        for (wr, wc) in self._walls:
            grid[wr][wc] = "#"
        for (pr, pc) in self._pits:
            grid[pr][pc] = "P"
        sr, sc = self.start
        gr, gc = self.goal
        grid[sr][sc] = "S"
        grid[gr][gc] = "G"
        ar, ac = agent if agent is not None else self._state
        grid[ar][ac] = "A"
        lines = [" ".join(row) for row in grid]
        return "\n".join(lines)


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.memory = deque(maxlen=self.capacity)

    def push(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.int64),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.int64),
            np.array(dones, dtype=np.float32),  # as float mask
        )

    def __len__(self) -> int:
        return len(self.memory)


class QNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_sizes: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        h1, h2 = hidden_sizes
        self.fc1 = nn.Linear(state_size, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, action_size)
        # Init: small gains for stable start
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity="relu")
        nn.init.uniform_(self.out.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    replay_size: int = 50000
    replay_start_size: int = 1000
    target_update_interval: int = 1000  # in environment steps (hard update)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50000  # linear decay over these steps
    grad_clip_norm: float = 10.0
    hidden_sizes: Tuple[int, int] = (128, 128)


class DQNAgent:
    def __init__(self, state_size: int, action_size: int, device: torch.device, cfg: DQNConfig) -> None:
        self.state_size = state_size
        self.action_size = action_size
        self.device = device
        self.cfg = cfg

        self.policy_net = QNetwork(state_size, action_size, cfg.hidden_sizes).to(self.device)
        self.target_net = QNetwork(state_size, action_size, cfg.hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.lr)
        self.replay = ReplayBuffer(cfg.replay_size)

        self.steps_done = 0

    def one_hot(self, state_ids: torch.Tensor) -> torch.Tensor:
        # state_ids: [B] or scalar; returns [B, state_size]
        return F.one_hot(state_ids, num_classes=self.state_size).float()

    def epsilon(self) -> float:
        # Linear decay from start to end over epsilon_decay_steps
        eps_start, eps_end, eps_decay = self.cfg.epsilon_start, self.cfg.epsilon_end, self.cfg.epsilon_decay_steps
        if eps_decay <= 0:
            return eps_end
        frac = min(1.0, self.steps_done / float(eps_decay))
        return eps_start + (eps_end - eps_start) * frac

    def select_action(self, state_id: int, greedy: bool = False) -> int:
        eps = 0.0 if greedy else self.epsilon()
        self.steps_done += 1 if not greedy else 0
        if random.random() < eps and not greedy:
            return random.randrange(self.action_size)
        with torch.no_grad():
            s = torch.tensor([state_id], dtype=torch.long, device=self.device)
            x = self.one_hot(s)
            q = self.policy_net(x)  # [1, A]
            return int(torch.argmax(q, dim=1).item())

    def push(self, s: int, a: int, r: float, ns: int, d: bool) -> None:
        self.replay.push(s, a, r, ns, d)

    def optimize(self) -> Optional[float]:
        if len(self.replay) < max(self.cfg.batch_size, self.cfg.replay_start_size):
            return None
        batch_size = self.cfg.batch_size
        # Sample
        states, actions, rewards, next_states, dones = self.replay.sample(batch_size)

        states_t = torch.as_tensor(states, dtype=torch.long, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(next_states, dtype=torch.long, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        # Q(s,a)
        state_one_hot = self.one_hot(states_t)
        q_values = self.policy_net(state_one_hot)
        q_sa = q_values.gather(1, actions_t.view(-1, 1)).squeeze(1)

        # Target: r + gamma * max_a' Q_target(ns, a') * (1 - done)
        with torch.no_grad():
            next_one_hot = self.one_hot(next_states_t)
            q_next = self.target_net(next_one_hot)
            max_q_next, _ = torch.max(q_next, dim=1)
            target = rewards_t + (1.0 - dones_t) * self.cfg.gamma * max_q_next

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        if self.cfg.grad_clip_norm is not None and self.cfg.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.cfg.grad_clip_norm)
        self.optimizer.step()
        return float(loss.item())

    def update_target(self) -> None:
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "state_dict": self.policy_net.state_dict(),
                "state_size": self.state_size,
                "action_size": self.action_size,
                "cfg": self.cfg.__dict__,
            },
            path,
        )

    @staticmethod
    def load(path: str, device: torch.device) -> Tuple["DQNAgent", DQNConfig]:
        data = torch.load(path, map_location=device)
        state_size = int(data["state_size"])
        action_size = int(data["action_size"])
        cfg_dict = data.get("cfg", {})
        # Provide defaults for any missing fields
        base_cfg = DQNConfig()
        base_cfg.__dict__.update(cfg_dict)
        agent = DQNAgent(state_size, action_size, device, base_cfg)
        agent.policy_net.load_state_dict(data["state_dict"])
        agent.target_net.load_state_dict(agent.policy_net.state_dict())
        agent.policy_net.eval()  # will set to train later if needed
        return agent, base_cfg


# ------------------------------
# Training and Evaluation Routines
# ------------------------------

def train(args) -> None:
    set_global_seeds(args.seed)

    device = resolve_device(args.device)

    walls = parse_positions(args.walls)
    pits = parse_positions(args.pits)

    env = GridWorldEnv(
        rows=args.rows,
        cols=args.cols,
        walls=walls,
        pits=pits,
        max_steps=args.max_steps if args.max_steps is not None else args.rows * args.cols * 4,
    )

    cfg = DQNConfig(
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        replay_size=args.replay_size,
        replay_start_size=args.replay_start,
        target_update_interval=args.target_update,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay,
        hidden_sizes=(args.hidden1, args.hidden2),
        grad_clip_norm=args.grad_clip,
    )

    agent = DQNAgent(env.n_states, env.n_actions, device, cfg)
    agent.policy_net.train()

    total_steps = 0
    recent_returns: deque = deque(maxlen=100)
    for ep in range(1, args.episodes + 1):
        s = env.reset()
        done = False
        ep_return = 0.0
        steps_this_ep = 0
        while not done:
            a = agent.select_action(s)
            ns, r, done = env.step(a)
            agent.push(s, a, r, ns, done)
            loss = agent.optimize()
            s = ns
            ep_return += r
            total_steps += 1
            steps_this_ep += 1

            if total_steps % cfg.target_update_interval == 0:
                agent.update_target()

        recent_returns.append(ep_return)
        if ep % args.log_interval == 0 or ep == 1:
            avg_ret = sum(recent_returns) / max(1, len(recent_returns))
            print(
                f"Episode {ep:5d}/{args.episodes} | steps:{total_steps:7d} | ep_ret:{ep_return:7.2f} | avg100:{avg_ret:7.2f} | eps:{agent.epsilon():.3f}",
                flush=True,
            )

    if args.save_model:
        save_path = args.save_model
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        agent.save(save_path)
        print(f"Saved model to: {save_path}")

    # Optional quick evaluation to summarize success rate post-training
    if args.quick_eval:
        success_rate = evaluate_policy(env, agent, episodes=min(100, args.episodes // 10), render=False, device=device)
        print(f"QuickEval success rate: {success_rate * 100:.1f}%")


def evaluate_policy(env: GridWorldEnv, agent: DQNAgent, episodes: int, render: bool, device: torch.device) -> float:
    agent.policy_net.eval()
    successes = 0
    for ep in range(episodes):
        s = env.reset()
        done = False
        while not done:
            a = agent.select_action(s, greedy=True)
            s, r, done = env.step(a)
            if render:
                print(env.render())
                print()
        if env._state == env.goal:
            successes += 1
    return successes / float(max(1, episodes))


def evaluate(args) -> None:
    set_global_seeds(args.seed)
    device = resolve_device(args.device)

    walls = parse_positions(args.walls)
    pits = parse_positions(args.pits)

    env = GridWorldEnv(
        rows=args.rows,
        cols=args.cols,
        walls=walls,
        pits=pits,
        max_steps=args.max_steps if args.max_steps is not None else args.rows * args.cols * 4,
    )

    if not args.load_model or not os.path.isfile(args.load_model):
        print("--load-model is required for --eval and must point to an existing file.")
        sys.exit(1)

    agent, _ = DQNAgent.load(args.load_model, device)

    # Sanity check dimensions
    if agent.state_size != env.n_states or agent.action_size != env.n_actions:
        print(
            f"Error: Model dimensions mismatch. Model state_size={agent.state_size}, action_size={agent.action_size} "
            f"but env has state_size={env.n_states}, action_size={env.n_actions}."
        )
        sys.exit(2)

    sr = evaluate_policy(env, agent, episodes=args.episodes, render=bool(args.render), device=device)
    print(f"Success rate over {args.episodes} episodes: {sr * 100:.2f}%")


# ------------------------------
# CLI
# ------------------------------

def resolve_device(device_flag: Optional[str]) -> torch.device:
    if device_flag is None or device_flag == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_flag not in {"cpu", "cuda"}:
        print("--device must be one of: auto, cpu, cuda")
        sys.exit(1)
    if device_flag == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU")
        return torch.device("cpu")
    return torch.device(device_flag)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Single-file GridWorld DQN (PyTorch)")

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Run training")
    mode.add_argument("--eval", dest="do_eval", action="store_true", help="Run evaluation with a saved model")

    # Environment
    p.add_argument("--rows", type=int, default=5, help="Grid rows")
    p.add_argument("--cols", type=int, default=5, help="Grid cols")
    p.add_argument("--walls", type=str, default="", help="Wall cells, e.g. '1,1;2,3'")
    p.add_argument("--pits", type=str, default="", help="Pit cells, e.g. '3,0 4,4'")
    p.add_argument("--max-steps", type=int, default=None, help="Max steps per episode (default rows*cols*4)")

    # Training hyperparameters
    p.add_argument("--episodes", type=int, default=5000, help="Number of episodes")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    p.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size")
    p.add_argument("--replay-size", type=int, default=50000, help="Replay buffer capacity")
    p.add_argument("--replay-start", type=int, default=1000, help="Steps collected before training starts")
    p.add_argument("--epsilon-start", type=float, default=1.0, help="Initial epsilon for epsilon-greedy")
    p.add_argument("--epsilon-end", type=float, default=0.05, help="Final epsilon")
    p.add_argument("--epsilon-decay", type=int, default=50000, help="Linear decay steps for epsilon")
    p.add_argument("--target-update", type=int, default=1000, help="Target network hard update interval (steps)")
    p.add_argument("--hidden1", type=int, default=128, help="Hidden layer 1 size")
    p.add_argument("--hidden2", type=int, default=128, help="Hidden layer 2 size")
    p.add_argument("--grad-clip", type=float, default=10.0, help="Gradient clip global norm (0 to disable)")

    # Seed and device
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto (default), cpu, or cuda",
    )

    # IO
    p.add_argument("--save-model", type=str, default="", help="Path to save trained model (e.g., artifacts/dqn.pt)")
    p.add_argument("--load-model", type=str, default="", help="Path to load trained model for evaluation")

    # Logging
    p.add_argument("--log-interval", type=int, default=100, help="Logging interval (episodes)")
    p.add_argument("--render", action="store_true", help="Render the environment during evaluation")
    p.add_argument("--quick-eval", action="store_true", help="Run a quick evaluation after training")

    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.train:
        # Create directories if save path provided
        if args.save_model:
            os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        train(args)
    elif args.do_eval:
        evaluate(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
