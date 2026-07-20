"""
Minimal DQN training loop for PTCGEnv, with action masking.

Why not Stable-Baselines3's DQN directly: SB3's DQN doesn't support
action masking out of the box (only their MaskablePPO does, via
sb3-contrib, and that's on-policy, not DQN). Since this env's legal
action set changes every turn, masking is essential -- so this script
implements a small but complete DQN by hand: replay buffer, target
network, epsilon-greedy WITH masking (both during exploration and at
greedy argmax), Huber loss. It's intentionally simple/readable so you
can see exactly how masking plugs in, rather than fighting a library's
internals as a beginner.

Usage:
    pip install torch gymnasium numpy
    python3 train_dqn.py --episodes 2000

Swap in a stronger opponent later via `opponent_policy=` on PTCGEnv,
or self-play by loading the trained network into a second env and
having it call model.forward instead of the heuristic bot.
"""

from __future__ import annotations
import argparse
import os
import random
import sys
from collections import deque, namedtuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    raise SystemExit("This script needs PyTorch: pip install torch")

from ptcg_env.data_loader import load_card_pool
from ptcg_env.ptcg_gym_env import PTCGEnv

Transition = namedtuple("Transition", ["obs", "action", "reward", "next_obs", "done", "next_mask"])


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


def masked_argmax(q_values: np.ndarray, mask: np.ndarray) -> int:
    q = q_values.copy()
    q[~mask] = -1e9
    return int(np.argmax(q))


def select_action(model, obs, mask, epsilon, device):
    if random.random() < epsilon:
        legal = np.nonzero(mask)[0]
        return int(np.random.choice(legal))
    with torch.no_grad():
        q = model(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
        q = q.squeeze(0).cpu().numpy()
    return masked_argmax(q, mask)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = load_card_pool(args.dataset)
    env = PTCGEnv(pool, seed=args.seed)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy_net = QNetwork(obs_dim, n_actions).to(device)
    target_net = QNetwork(obs_dim, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=args.lr)
    buffer = ReplayBuffer(args.buffer_size)

    epsilon = args.eps_start
    total_steps = 0
    win_history = deque(maxlen=100)

    for episode in range(1, args.episodes + 1):
        obs, info = env.reset()
        mask = info["action_mask"]
        episode_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action = select_action(policy_net, obs, mask, epsilon, device)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_mask = info["action_mask"]

            buffer.push(obs, action, reward, next_obs, terminated or truncated, next_mask)
            obs, mask = next_obs, next_mask
            episode_reward += reward
            total_steps += 1
            epsilon = max(args.eps_end, epsilon * args.eps_decay)

            if len(buffer) >= args.batch_size and total_steps % args.train_every == 0:
                _optimize(policy_net, target_net, optimizer, buffer, args, device)

            if total_steps % args.target_update_every == 0:
                target_net.load_state_dict(policy_net.state_dict())

        win_history.append(1 if episode_reward > 0 else 0)
        if episode % args.log_every == 0:
            win_rate = sum(win_history) / max(1, len(win_history))
            print(f"episode {episode:5d} | reward {episode_reward:7.2f} | "
                  f"epsilon {epsilon:.3f} | win_rate(last100) {win_rate:.2f}")

        if episode % args.save_every == 0:
            torch.save(policy_net.state_dict(), args.save_path)
            print(f"  saved checkpoint to {args.save_path}")

    torch.save(policy_net.state_dict(), args.save_path)
    print(f"Training complete. Final model saved to {args.save_path}")


def _optimize(policy_net, target_net, optimizer, buffer, args, device):
    batch = buffer.sample(args.batch_size)
    obs = torch.as_tensor(np.stack([t.obs for t in batch]), dtype=torch.float32, device=device)
    actions = torch.as_tensor([t.action for t in batch], dtype=torch.int64, device=device)
    rewards = torch.as_tensor([t.reward for t in batch], dtype=torch.float32, device=device)
    next_obs = torch.as_tensor(np.stack([t.next_obs for t in batch]), dtype=torch.float32, device=device)
    dones = torch.as_tensor([t.done for t in batch], dtype=torch.float32, device=device)
    next_masks = np.stack([t.next_mask for t in batch])

    q_values = policy_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q = target_net(next_obs).cpu().numpy()
        next_q[~next_masks] = -1e9
        best_next_q = torch.as_tensor(next_q.max(axis=1), dtype=torch.float32, device=device)
        target = rewards + args.gamma * best_next_q * (1.0 - dones)

    loss = F.smooth_l1_loss(q_values, target)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 10.0)
    optimizer.step()


def build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ptcg_cards.json")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--buffer_size", type=int, default=50_000)
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.05)
    p.add_argument("--eps_decay", type=float, default=0.9995)
    p.add_argument("--train_every", type=int, default=4)
    p.add_argument("--target_update_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--save_path", default="dqn_ptcg.pt")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train(args)
