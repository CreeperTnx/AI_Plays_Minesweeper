"""3 层卷积 DQN 从零学习玩扫雷（纯 NumPy，无预训练）。"""
import argparse
import os
import random
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROWS = 12
COLS = 9
MINES = 10
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.npz")


# ---------------------------------------------------------------- 扫雷环境
class Minesweeper:
    def __init__(self, rows=ROWS, cols=COLS, mines=MINES, seed=None):
        self.rows, self.cols, self.mines = rows, cols, mines
        self.rng = random.Random(seed)
        self.safe_total = rows * cols - mines
        self.reset()

    def reset(self):
        self.board = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.revealed = np.zeros((self.rows, self.cols), dtype=bool)
        self.mines_placed = False
        self.done = False
        self.won = False
        return self.state()

    def _place_mines(self, sr, sc):
        forbidden = {(sr, sc)}
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = sr + dr, sc + dc
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    forbidden.add((r, c))
        candidates = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in forbidden
        ]
        mine_cells = self.rng.sample(candidates, self.mines)
        for r, c in mine_cells:
            self.board[r, c] = -1
        for r in range(self.rows):
            for c in range(self.cols):
                if self.board[r, c] == -1:
                    continue
                self.board[r, c] = sum(
                    1
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if (dr or dc)
                    and 0 <= r + dr < self.rows
                    and 0 <= c + dc < self.cols
                    and self.board[r + dr, c + dc] == -1
                )
        self.mines_placed = True

    def _reveal(self, r0, c0):
        stack = [(r0, c0)]
        count = 0
        while stack:
            r, c = stack.pop()
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                continue
            if self.revealed[r, c]:
                continue
            self.revealed[r, c] = True
            count += 1
            if self.board[r, c] == 0:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr or dc:
                            stack.append((r + dr, c + dc))
        return count

    def _adjacent_sum(self, mask):
        m = mask.astype(np.int16)
        p = np.pad(m, 1)
        out = np.zeros_like(m)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    out += p[1 + dr : 1 + dr + self.rows, 1 + dc : 1 + dc + self.cols]
        return out

    def state(self):
        st = np.zeros((3, self.rows, self.cols), dtype=np.float32)
        st[0] = self.revealed.astype(np.float32)
        st[1] = np.where(self.revealed, self.board.astype(np.float32), 0.0) / 8.0
        frontier = (~self.revealed) & (self._adjacent_sum(self.revealed) > 0)
        st[2] = frontier.astype(np.float32)
        return st

    def valid_actions(self):
        return np.flatnonzero(~self.revealed).astype(np.int64)

    def step(self, action):
        r, c = divmod(int(action), self.cols)
        if self.revealed[r, c]:
            return self.state(), -0.05, False, {"new": 0, "invalid": True}
        if not self.mines_placed:
            self._place_mines(r, c)
        if self.board[r, c] == -1:
            self.revealed[r, c] = True
            self.done = True
            return self.state(), -1.0, True, {"new": 0, "mine": True}
        new_cells = self._reveal(r, c)
        reward = new_cells / self.safe_total
        if int(self.revealed.sum()) == self.safe_total:
            self.done = True
            self.won = True
            return self.state(), reward + 1.0, True, {"new": new_cells, "won": True}
        return self.state(), reward, False, {"new": new_cells}


# ---------------------------------------------------------------- 卷积层
class Conv:
    """3x3 卷积（pad=1），用 im2col + 矩阵乘实现前向与反向。"""

    def __init__(self, cin, cout, k=3, pad=1, rng=None):
        scale = np.sqrt(2.0 / (cin * k * k))
        self.k, self.pad = k, pad
        self.w = rng.normal(0.0, scale, (cout, cin, k, k)).astype(np.float32)
        self.b = np.zeros(cout, dtype=np.float32)
        self.dw = np.zeros_like(self.w)
        self.db = np.zeros_like(self.b)
        self._cache = None

    def forward(self, x):
        b, c, h, w = x.shape
        xp = np.pad(x, ((0, 0), (0, 0), (self.pad, self.pad), (self.pad, self.pad)))
        win = sliding_window_view(xp, (self.k, self.k), axis=(2, 3))  # (B,C,H,W,k,k)
        col = win.transpose(0, 1, 4, 5, 2, 3).reshape(b, c * self.k * self.k, h * w)
        self._cache = (b, c, h, w, col)
        out = np.einsum("oi,bih->boh", self.w.reshape(self.w.shape[0], -1), col)
        out = out.reshape(b, self.w.shape[0], h, w)
        out += self.b.reshape(1, -1, 1, 1)
        return out

    def backward(self, dout):
        b, c, h, w, col = self._cache
        dz = dout.reshape(b, dout.shape[1], h * w)
        self.dw[...] = np.einsum("boh,bih->oi", dz, col).reshape(self.w.shape)
        self.db[...] = dz.sum(axis=(0, 2))
        dcol = np.einsum("oi,boh->bih", self.w.reshape(self.w.shape[0], -1), dz)
        dcol = dcol.reshape(b, c, self.k, self.k, h, w)
        dxp = np.zeros((b, c, h + 2 * self.pad, w + 2 * self.pad), dtype=np.float32)
        for i in range(self.k):
            for j in range(self.k):
                dxp[:, :, i : i + h, j : j + w] += dcol[:, :, i, j]
        return dxp[:, :, self.pad : self.pad + h, self.pad : self.pad + w]


class ConvQNet:
    """3 层卷积：3→16→32→1，输出每个格子的 Q 值。"""

    def __init__(self, in_ch=3, seed=None):
        rng = np.random.default_rng(seed)
        self.c1 = Conv(in_ch, 16, rng=rng)
        self.c2 = Conv(16, 32, rng=rng)
        self.c3 = Conv(32, 1, rng=rng)
        self.params = [self.c1.w, self.c1.b, self.c2.w, self.c2.b, self.c3.w, self.c3.b]
        self.grads = [self.c1.dw, self.c1.db, self.c2.dw, self.c2.db, self.c3.dw, self.c3.db]
        self.h1 = self.h2 = None

    def forward(self, x):
        self.h1 = np.maximum(self.c1.forward(x), 0)
        self.h2 = np.maximum(self.c2.forward(self.h1), 0)
        return self.c3.forward(self.h2)

    def backward(self, dq):
        d2 = self.c3.backward(dq)
        d1 = self.c2.backward(d2 * (self.h2 > 0))
        self.c1.backward(d1 * (self.h1 > 0))

    def clone_to(self, other):
        for p, q in zip(self.params, other.params):
            q[...] = p

    def soft_update(self, other, tau):
        for p, q in zip(self.params, other.params):
            q[...] = tau * p + (1 - tau) * q

    def save_dict(self, prefix):
        return {f"{prefix}{i}": p for i, p in enumerate(self.params)}

    def load_dict(self, data, prefix):
        for i, p in enumerate(self.params):
            src = data[f"{prefix}{i}"]
            if src.shape == p.shape:
                p[...] = src


class Adam:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        lr_t = self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + self.eps)


# ---------------------------------------------------------------- DQN 智能体
class DQNAgent:
    def __init__(self, rows=ROWS, cols=COLS, gamma=0.95, lr=1e-3,
                 buffer_size=6000, batch=32, seed=None):
        self.rows, self.cols = rows, cols
        self.gamma = gamma
        self.batch = batch
        self.rng = np.random.default_rng(seed)
        self.net = ConvQNet(3, seed=None if seed is None else seed + 1)
        self.target = ConvQNet(3, seed=None if seed is None else seed + 2)
        self.net.clone_to(self.target)
        self.adam = Adam(lr)
        self.buffer = deque(maxlen=buffer_size)
        self.epsilon = 1.0
        self.episodes = 0
        self.updates = 0
        self.loss = 0.0

    def q_map(self, state):
        return self.net.forward(state[None, ...])[0, 0]

    def act(self, state, valid, epsilon=None):
        eps = self.epsilon if epsilon is None else epsilon
        if len(valid) == 0:
            return None
        if self.rng.random() < eps:
            return int(self.rng.choice(valid))
        q = self.q_map(state).reshape(-1) + self.rng.random(self.rows * self.cols) * 1e-6
        masked = np.full_like(q, -1e9)
        masked[valid] = q[valid]
        return int(np.argmax(masked))

    def observe(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def train_batches(self, n):
        n = min(n, len(self.buffer) // self.batch)
        losses = []
        for _ in range(n):
            losses.append(self._train_step())
        if losses:
            self.loss = float(np.mean(losses))

    def _train_step(self):
        idx = self.rng.choice(len(self.buffer), self.batch, replace=False)
        batch = [self.buffer[i] for i in idx]
        states = np.stack([b[0] for b in batch]).astype(np.float32)
        actions = np.array([b[1] for b in batch], dtype=np.int64)
        rewards = np.array([b[2] for b in batch], dtype=np.float32)
        next_states = np.stack([b[3] for b in batch]).astype(np.float32)
        dones = np.array([b[4] for b in batch], dtype=np.float32)

        # 目标网络 + 双 DQN
        q_next_target = self.target.forward(next_states)[:, 0]
        q_next_online = self.net.forward(next_states)[:, 0]
        available = next_states[:, 0] < 0.5
        q_online_masked = np.where(available, q_next_online, -1e9)
        best = np.argmax(q_online_masked.reshape(self.batch, -1), axis=1)
        target_next = q_next_target.reshape(self.batch, -1)[
            np.arange(self.batch), best
        ]
        y = rewards + self.gamma * target_next * (1.0 - dones)

        q_cur = self.net.forward(states)[:, 0].reshape(self.batch, -1)
        q_sel = q_cur[np.arange(self.batch), actions]
        td = q_sel - y
        loss = float(np.mean(np.where(np.abs(td) <= 1.0, 0.5 * td * td, np.abs(td) - 0.5)))
        grad = np.clip(td, -1.0, 1.0).astype(np.float32) / self.batch

        dq = np.zeros((self.batch, 1, self.rows, self.cols), dtype=np.float32)
        flat = dq.reshape(self.batch, -1)
        flat[np.arange(self.batch), actions] = grad
        self.net.backward(dq)
        self.adam.step(self.net.params, self.net.grads)

        self.net.soft_update(self.target, 0.01)
        self.updates += 1
        return loss

    def end_episode(self):
        self.episodes += 1
        self.epsilon = max(0.05, self.epsilon * 0.99)

    def save(self, path=MODEL_PATH):
        data = self.net.save_dict("net")
        data.update(self.target.save_dict("target"))
        np.savez(
            path,
            **data,
            epsilon=np.float32(self.epsilon),
            episodes=np.int64(self.episodes),
            updates=np.int64(self.updates),
        )

    def load(self, path=MODEL_PATH):
        data = np.load(path)
        self.net.load_dict(data, "net")
        self.target.load_dict(data, "target")
        self.epsilon = float(data["epsilon"])
        self.episodes = int(data["episodes"])
        self.updates = int(data["updates"])


# ---------------------------------------------------------------- 无界面训练
def run_episode(env, agent, epsilon, train=True):
    state = env.reset()
    total_reward = 0.0
    steps = 0
    while True:
        action = agent.act(state, env.valid_actions(), epsilon)
        next_state, reward, done, info = env.step(action)
        if train:
            agent.observe(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
        steps += 1
        if done:
            break
    if train:
        agent.train_batches(10)
        agent.end_episode()
    return total_reward, steps, env.won, int(env.revealed.sum())


def headless(games, model_path, fresh):
    if fresh and os.path.exists(model_path):
        os.remove(model_path)
    env = Minesweeper(ROWS, COLS, MINES, seed=random.randint(0, 10 ** 9))
    agent = DQNAgent(ROWS, COLS, seed=0)
    if os.path.exists(model_path):
        agent.load(model_path)
    wins = deque(maxlen=50)
    for i in range(1, games + 1):
        reward, steps, won, opened = run_episode(env, agent, agent.epsilon)
        wins.append(won)
        if i % 50 == 0 or i == games:
            print(
                f"第 {i:5d} 局 | 胜率(近50) {100 * sum(wins) / len(wins):5.1f}% | "
                f"ε {agent.epsilon:.3f} | 奖励 {reward:6.2f} | 开格 {opened:3d}/{env.safe_total} "
                f"| 步数 {steps:3d} | loss {agent.loss:.4f}"
            )
            agent.save(model_path)
    # 贪心评估：只用网络，不再探索
    eval_wins, eval_opened = 0, []
    for _ in range(30):
        _, _, won, opened = run_episode(env, agent, 0.0, train=False)
        eval_wins += won
        eval_opened.append(opened)
    print(
        f"贪心评估 30 局 | 胜率 {100 * eval_wins / 30:.1f}% | "
        f"平均开格 {sum(eval_opened) / 30:.1f}/{env.safe_total}"
    )
    agent.save(model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3 层卷积 DQN 玩扫雷（无界面训练）")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    headless(args.games, args.model, args.fresh)
