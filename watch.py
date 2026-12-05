"""观看 3 层卷积 AI 玩扫雷（12 行 × 9 列），逐局展示。"""
import os
import tkinter as tk
from tkinter import filedialog
from collections import deque

from minesweeper_ai import DQNAgent, MINES, MODEL_PATH, Minesweeper, ROWS, COLS

CELL = 33
PAD = 6
DELAYS = [("慢", 130), ("中", 45), ("快", 6)]
BG = "#f4f4f4"
PANEL_BG = "#fbfbfb"
INK = "#3a3a3a"
SUB = "#666666"
LINE = "#dddddd"


class App:
    def __init__(self, root):
        self.root = root
        root.title("3 层卷积 AI 玩扫雷 · 12 行 × 9 列")
        root.configure(bg=BG)
        root.resizable(False, False)

        self.agent = DQNAgent(ROWS, COLS)
        self.loaded = os.path.exists(MODEL_PATH)
        if self.loaded:
            self.agent.load(MODEL_PATH)

        self.env = Minesweeper(ROWS, COLS, MINES)
        self.state = self.env.reset()
        self.games = 0
        self.wins = deque(maxlen=50)
        self.rewards = deque(maxlen=20)
        self.opened_hist = deque(maxlen=20)
        self.phase = "playing"
        self.paused = False
        self.demo = False
        self.tick_gen = 0
        self.delay_idx = 0
        self.ep_steps = 0
        self.ep_reward = 0.0
        self.opened = 0
        self.message = "从零开始学习" if not self.loaded else "已载入上次的模型，继续学习"

        self._build_ui()
        self.render()
        self.update_stats()
        self.schedule()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------ UI
    def _build_ui(self):
        board_w = COLS * CELL + PAD * 2
        board_h = ROWS * CELL + PAD * 2

        self.canvas = tk.Canvas(
            self.root, width=board_w, height=board_h,
            bg="#e9e9e9", highlightthickness=0,
        )
        self.canvas.grid(row=0, column=0, padx=(14, 8), pady=14)

        panel = tk.Frame(self.root, bg=PANEL_BG, padx=16, pady=14,
                         highlightbackground=LINE, highlightthickness=1)
        panel.grid(row=0, column=1, sticky="ns", padx=(0, 14), pady=14)

        tk.Label(panel, text="3 层卷积 AI", font=("PingFang SC", 16, "bold"),
                 fg=INK, bg=PANEL_BG).pack(anchor="w")
        tk.Label(panel, text="卷积 3→16→32→1  ·  从零训练", font=("PingFang SC", 10),
                 fg=SUB, bg=PANEL_BG).pack(anchor="w", pady=(2, 10))

        self.vars = {}
        for key, label in [
            ("games", "局数"),
            ("eps", "探索率 ε"),
            ("win", "胜率（近 50 局）"),
            ("opened", "本局开格"),
            ("opened_avg", "近 20 局平均开格"),
            ("reward", "近 20 局平均奖励"),
            ("result", "最近结果"),
        ]:
            row = tk.Frame(panel, bg=PANEL_BG)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=label, font=("PingFang SC", 10), fg=SUB,
                     bg=PANEL_BG, width=14, anchor="w").pack(side="left")
            var = tk.StringVar(value="-")
            tk.Label(row, textvariable=var, font=("Helvetica", 11, "bold"),
                     fg=INK, bg=PANEL_BG, anchor="e").pack(side="right")
            self.vars[key] = var

        tk.Frame(panel, bg=LINE, height=1).pack(fill="x", pady=12)

        self.msg_var = tk.StringVar(value=self.message)
        tk.Label(panel, textvariable=self.msg_var, font=("PingFang SC", 10),
                 fg=SUB, bg=PANEL_BG, wraplength=200, justify="left").pack(anchor="w")

        btn_box = tk.Frame(panel, bg=PANEL_BG)
        btn_box.pack(fill="x", pady=(12, 0))
        self.btn_pause = self._button(btn_box, "暂停", self.toggle_pause)
        self.btn_pause.pack(fill="x", pady=3)
        self.btn_speed = self._button(btn_box, "速度：慢", self.cycle_speed)
        self.btn_speed.pack(fill="x", pady=3)
        self.btn_demo = self._button(btn_box, "单局演示：关", self.toggle_demo)
        self.btn_demo.pack(fill="x", pady=3)
        self.btn_save = self._button(btn_box, "保存 AI", self.save_now)
        self.btn_save.pack(fill="x", pady=3)
        self.btn_export = self._button(btn_box, "导出 AI...", self.export_model)
        self.btn_export.pack(fill="x", pady=3)
        self.btn_import = self._button(btn_box, "导入 AI...", self.import_model)
        self.btn_import.pack(fill="x", pady=3)
        self.btn_config = self._button(btn_box, "棋盘设置...", self.open_config)
        self.btn_config.pack(fill="x", pady=3)
        self.btn_reset = self._button(btn_box, "从头开始（清空模型）", self.reset_all)
        self.btn_reset.pack(fill="x", pady=3)

        self.rules_var = tk.StringVar()
        tk.Label(
            panel, textvariable=self.rules_var,
            font=("PingFang SC", 9), fg="#999999", bg=PANEL_BG, justify="left",
        ).pack(anchor="w", pady=(12, 0))
        self._update_rules(ROWS, COLS, MINES)

    def _button(self, parent, text, command):
        return tk.Button(
            parent, text=text, command=command, font=("PingFang SC", 11),
            fg="#666666", bg="#ececec", activeforeground="#333333",
            activebackground="#dcdcdc", relief="flat", bd=0, pady=5,
            highlightthickness=1, highlightbackground="#d5d5d5", cursor="hand2",
        )

    # ------------------------------------------------------------ 渲染
    def render(self, final=False):
        self.canvas.delete("all")
        for r in range(self.env.rows):
            for c in range(self.env.cols):
                x1 = PAD + c * CELL
                y1 = PAD + r * CELL
                x2, y2 = x1 + CELL - 1, y1 + CELL - 1
                if self.env.revealed[r, c]:
                    value = self.env.board[r, c]
                    if value == -1:
                        self.canvas.create_rectangle(x1, y1, x2, y2, fill="#222222",
                                                     outline="#111111")
                        self.canvas.create_oval(x1 + 10, y1 + 10, x2 - 10, y2 - 10,
                                                fill="#f2f2f2", outline="")
                    else:
                        self.canvas.create_rectangle(x1, y1, x2, y2, fill="#ffffff",
                                                     outline="#e4e4e4")
                        if value > 0:
                            shade = "#111111" if value <= 2 else "#555555"
                            self.canvas.create_text(
                                (x1 + x2) / 2, (y1 + y2) / 2, text=str(value),
                                font=("Helvetica", 13, "bold"), fill=shade,
                            )
                elif final and self.env.mines_placed and self.env.board[r, c] == -1:
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill="#d0d0d0",
                                                 outline="#b8b8b8")
                    self.canvas.create_oval(x1 + 10, y1 + 10, x2 - 10, y2 - 10,
                                            fill="#2b2b2b", outline="")
                else:
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill="#c4c4c4",
                                                 outline="#ababab")

    def update_stats(self):
        self.vars["games"].set(str(self.games))
        self.vars["eps"].set("0.000" if self.demo else f"{self.agent.epsilon:.3f}")
        rate = 0.0 if not self.wins else 100.0 * sum(self.wins) / len(self.wins)
        self.vars["win"].set(f"{rate:.0f}%")
        self.vars["opened"].set(f"{self.opened}/{self.env.safe_total}")
        avg_opened = 0.0 if not self.opened_hist else sum(self.opened_hist) / len(self.opened_hist)
        self.vars["opened_avg"].set(f"{avg_opened:.0f}/{self.env.safe_total}")
        avg = 0.0 if not self.rewards else sum(self.rewards) / len(self.rewards)
        self.vars["reward"].set(f"{avg:.3f}")
        self.vars["result"].set(self.message)
        self.msg_var.set(self.message)

    # ------------------------------------------------------------ 游戏循环
    def schedule(self, ms=None):
        if self.phase == "playing" and not self.paused:
            gen = self.tick_gen
            self.root.after(
                DELAYS[self.delay_idx][1] if ms is None else ms,
                lambda: self.tick(gen),
            )

    def tick(self, gen):
        if gen != self.tick_gen or self.phase != "playing" or self.paused:
            return
        epsilon = 0.0 if self.demo else self.agent.epsilon
        action = self.agent.act(self.state, self.env.valid_actions(), epsilon)
        next_state, reward, done, info = self.env.step(action)
        if not self.demo:
            self.agent.observe(self.state, action, reward, next_state, done)
        self.state = next_state
        self.ep_steps += 1
        self.ep_reward += reward
        if info["new"] > 0:
            self.opened += info["new"]
        self.render()
        self.update_stats()
        if done:
            self.end_game()
        else:
            self.schedule()

    def end_game(self):
        self.phase = "between"
        self.games += 1
        self.wins.append(self.env.won)
        self.rewards.append(self.ep_reward)
        self.opened_hist.append(self.opened)
        if self.env.won:
            self.message = "通关！"
        elif done_mine(self.env):
            self.message = "踩雷结束"
        else:
            self.message = "本局结束"
        self.render(final=True)
        self.update_stats()
        self.root.after(700, self.next_game)

    def next_game(self):
        if self.phase != "between":
            return
        if self.demo:
            self.phase = "demo_end"
            self.message = "演示结束 · 可再切换回训练"
            self.update_stats()
            return
        self.agent.train_batches(10)
        self.agent.end_episode()
        self.agent.save(MODEL_PATH)
        self.start_game()

    def start_game(self):
        self.tick_gen += 1
        self.env.reset()
        self.state = self.env.state()
        self.ep_steps = 0
        self.ep_reward = 0.0
        self.opened = 0
        self.phase = "playing"
        self.message = "训练中"
        self.render()
        self.update_stats()
        self.schedule()

    # ------------------------------------------------------------ 控件
    def toggle_pause(self):
        if self.phase in ("demo_end",):
            return
        self.paused = not self.paused
        self.btn_pause.config(text="继续" if self.paused else "暂停")
        if not self.paused:
            self.schedule()

    def cycle_speed(self):
        self.delay_idx = (self.delay_idx + 1) % len(DELAYS)
        self.btn_speed.config(text=f"速度：{DELAYS[self.delay_idx][0]}")

    def toggle_demo(self):
        self.demo = not self.demo
        self.btn_demo.config(text=f"单局演示：{'开' if self.demo else '关'}")
        if self.demo:
            self.paused = False
            self.btn_pause.config(text="暂停")
            self.start_game()
        else:
            self.start_game()

    def save_now(self):
        self.agent.save(MODEL_PATH)
        self.message = f"已保存（{self.agent.episodes} 局）"
        self.update_stats()

    def export_model(self):
        path = filedialog.asksaveasfilename(
            title="导出 AI 模型",
            defaultextension=".npz",
            initialfile="minesweeper_ai_model.npz",
            filetypes=[("NumPy 模型", "*.npz")],
        )
        if not path:
            return
        try:
            self.agent.save(path)
            self.message = f"已导出到 {os.path.basename(path)}"
        except OSError as e:
            self.message = f"导出失败：{e}"
        self.update_stats()

    def import_model(self):
        path = filedialog.askopenfilename(
            title="导入 AI 模型",
            filetypes=[("NumPy 模型", "*.npz")],
        )
        if not path:
            return
        try:
            agent = DQNAgent(ROWS, COLS)
            agent.load(path)
        except (OSError, KeyError, ValueError) as e:
            self.message = f"导入失败：{e}"
            self.update_stats()
            return
        self.agent = agent
        self.demo = False
        self.btn_demo.config(text="单局演示：关")
        self.paused = False
        self.btn_pause.config(text="暂停")
        self.message = f"已导入 {os.path.basename(path)}（训练 {agent.episodes} 局）"
        self.start_game()

    def open_config(self):
        win = tk.Toplevel(self.root)
        win.title("棋盘设置")
        win.configure(bg=BG, padx=20, pady=16)
        win.resizable(False, False)
        win.transient(self.root)

        mode = tk.StringVar(value="default")

        tk.Radiobutton(
            win, text=f"选项一：默认 {ROWS} 行 × {COLS} 列 · {MINES} 个雷",
            variable=mode, value="default", font=("PingFang SC", 11),
            fg=INK, bg=BG, activebackground=BG, selectcolor="#ffffff",
            anchor="w",
        ).pack(fill="x", pady=4)

        custom = tk.Frame(win, bg=BG)
        tk.Radiobutton(
            custom, text="选项二：自定义", variable=mode, value="custom",
            font=("PingFang SC", 11), fg=INK, bg=BG, activebackground=BG,
            selectcolor="#ffffff", anchor="w",
        ).pack(anchor="w")
        fields = tk.Frame(custom, bg=BG)
        fields.pack(anchor="w", padx=26, pady=(4, 0))
        entries = {}
        for i, (key, label, default) in enumerate([
            ("rows", "行数", str(self.env.rows)),
            ("cols", "列数", str(self.env.cols)),
            ("mines", "雷数", str(self.env.mines)),
        ]):
            tk.Label(fields, text=label, font=("PingFang SC", 10), fg=SUB,
                     bg=BG).grid(row=i, column=0, sticky="w", pady=2)
            e = tk.Entry(fields, font=("Helvetica", 11), width=6,
                         highlightthickness=1, highlightbackground=LINE, bd=0)
            e.insert(0, default)
            e.grid(row=i, column=1, padx=(8, 0), pady=2)
            entries[key] = e
        custom.pack(fill="x", pady=4)

        err_var = tk.StringVar()
        tk.Label(win, textvariable=err_var, font=("PingFang SC", 9),
                 fg="#aa0000", bg=BG).pack(anchor="w")

        def apply():
            if mode.get() == "default":
                self.apply_config(ROWS, COLS, MINES)
                win.destroy()
                return
            try:
                rows = int(entries["rows"].get())
                cols = int(entries["cols"].get())
                mines = int(entries["mines"].get())
            except ValueError:
                err_var.set("请输入整数")
                return
            if not (4 <= rows <= 30 and 4 <= cols <= 30):
                err_var.set("行数/列数需在 4~30 之间")
                return
            if not (1 <= mines <= rows * cols - 9):
                err_var.set(f"雷数需在 1~{rows * cols - 9} 之间（保留首击安全区）")
                return
            self.apply_config(rows, cols, mines)
            win.destroy()

        btns = tk.Frame(win, bg=BG)
        btns.pack(fill="x", pady=(10, 0))
        self._button(btns, "确定", apply).pack(side="left", expand=True,
                                               fill="x", padx=(0, 4))
        self._button(btns, "取消", win.destroy).pack(side="left", expand=True,
                                                     fill="x", padx=(4, 0))

    def apply_config(self, rows, cols, mines):
        self.env = Minesweeper(rows, cols, mines)
        # 网络为全卷积，权重跨尺寸通用；但旧棋盘样本尺寸不同，需清空回放池
        self.agent.rows, self.agent.cols = rows, cols
        self.agent.buffer.clear()
        self.canvas.config(width=cols * CELL + PAD * 2,
                           height=rows * CELL + PAD * 2)
        self.root.title(f"3 层卷积 AI 玩扫雷 · {rows} 行 × {cols} 列")
        self.demo = False
        self.btn_demo.config(text="单局演示：关")
        self.paused = False
        self.btn_pause.config(text="暂停")
        self.message = f"棋盘已切换为 {rows} 行 × {cols} 列 · {mines} 个雷"
        self._update_rules(rows, cols, mines)
        self.start_game()

    def _update_rules(self, rows, cols, mines):
        self.rules_var.set(
            f"规则：点开全部 {rows * cols - mines} 个安全格即通关\n"
            f"踩到 {mines} 颗雷之一则本局结束"
        )

    def reset_all(self):
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        self.agent = DQNAgent(self.env.rows, self.env.cols)
        self.games = 0
        self.wins.clear()
        self.rewards.clear()
        self.opened_hist.clear()
        self.ep_steps = 0
        self.demo = False
        self.btn_demo.config(text="单局演示：关")
        self.paused = False
        self.btn_pause.config(text="暂停")
        self.message = "已清空，重新从零开始"
        self.start_game()

    def on_close(self):
        if not self.demo:
            self.agent.save(MODEL_PATH)
        self.root.destroy()


def done_mine(env):
    return not env.won and bool(env.revealed[env.board == -1].any())


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
