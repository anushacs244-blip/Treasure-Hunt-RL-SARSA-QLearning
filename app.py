"""
CSA4708 Reinforcement Learning - CA2 Project
Treasure Hunt RL: 10-Level GridWorld with SARSA & Q-Learning
Streamlit App - Interactive + AI Play
"""
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import copy

st.set_page_config(page_title="Treasure Hunt RL - CSA4708 CA2", page_icon="🏆", layout="wide")

# ============================================================
# LEVEL DEFINITIONS - 10 Levels Increasing Difficulty
# ============================================================
LEVELS = {
    1: {
        "name": "Tutorial Meadow",
        "rows": 5, "cols": 5,
        "start": (0, 0), "goal": (4, 4),
        "walls": [], "lava": [],
        "enemies": [],
        "key": None, "door": None,
        "gems": [(2, 2)],
        "desc": "Learn basic movement. No obstacles. Reach the treasure!",
        "features": ["Empty grid", "1 gem bonus"],
        "stars": 1,
    },
    2: {
        "name": "Rocky Path",
        "rows": 6, "cols": 6,
        "start": (0, 0), "goal": (5, 5),
        "walls": [(2, 2), (2, 3), (3, 2), (4, 4)],
        "lava": [],
        "enemies": [],
        "key": None, "door": None,
        "gems": [(0, 5), (5, 0)],
        "desc": "Walls block your path. Plan your route around rocks.",
        "features": ["4 walls", "2 gems"],
        "stars": 2,
    },
    3: {
        "name": "Lava River",
        "rows": 7, "cols": 7,
        "start": (0, 0), "goal": (6, 6),
        "walls": [(2, 3), (3, 3), (4, 3)],
        "lava": [(5, 1), (5, 2), (5, 3), (5, 4), (5, 5)],
        "enemies": [],
        "key": None, "door": None,
        "gems": [(0, 6)],
        "desc": "A river of lava blocks the bottom. Cross carefully!",
        "features": ["Wall barrier", "5 lava cells (-10)"],
        "stars": 3,
    },
    4: {
        "name": "Canyon Crossing",
        "rows": 8, "cols": 8,
        "start": (0, 0), "goal": (7, 7),
        "walls": [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (5, 4)],
        "lava": [(6, 1), (6, 2), (6, 3), (1, 6), (2, 6)],
        "enemies": [],
        "key": None, "door": None,
        "gems": [(7, 0), (0, 7)],
        "desc": "A canyon wall splits the map. Find the gap at the bottom.",
        "features": ["Long wall", "5 lava cells", "2 gems"],
        "stars": 3,
    },
    5: {
        "name": "Monster Patrol",
        "rows": 8, "cols": 8,
        "start": (0, 0), "goal": (7, 7),
        "walls": [(3, 3), (3, 4), (4, 3), (4, 4)],
        "lava": [(2, 6), (6, 2)],
        "enemies": [{"path": [(5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6)]}],
        "key": None, "door": None,
        "gems": [(0, 7)],
        "desc": "A monster patrols row 5. Time your crossing or get sent back!",
        "features": ["1 moving monster 👾", "Central block", "2 lava"],
        "stars": 4,
    },
    6: {
        "name": "Bridge of Fire",
        "rows": 9, "cols": 9,
        "start": (0, 0), "goal": (8, 8),
        "walls": [(4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6)],
        "lava": [(6, 3), (6, 4), (6, 5), (2, 2), (2, 6)],
        "enemies": [{"path": [(1, 7), (2, 7), (3, 7), (4, 7), (5, 7), (6, 7), (7, 7)]}],
        "key": None, "door": None,
        "gems": [(8, 0), (0, 8)],
        "desc": "Only one bridge crosses the wall — and a monster guards it!",
        "features": ["1 bridge gap", "1 monster guarding bridge", "5 lava"],
        "stars": 5,
    },
    7: {
        "name": "Key & Locked Door",
        "rows": 10, "cols": 10,
        "start": (0, 0), "goal": (9, 9),
        "walls": [(5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7)],
        "lava": [(7, 2), (7, 3), (7, 4), (2, 5)],
        "enemies": [{"path": [(3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7), (3, 8)]}],
        "key": (0, 9), "door": (9, 8),
        "gems": [(9, 0)],
        "desc": "Grab the key 🔑 first, then unlock the door 🚪 to reach the treasure!",
        "features": ["Key + Door mechanic", "1 monster", "4 lava"],
        "stars": 6,
    },
    8: {
        "name": "Double Maze",
        "rows": 10, "cols": 10,
        "start": (0, 0), "goal": (9, 9),
        "walls": [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (7, 2), (7, 3), (7, 4), (7, 5), (7, 6), (7, 7)],
        "lava": [(8, 1), (8, 2), (8, 3), (1, 8), (2, 8), (8, 8)],
        "enemies": [
            {"path": [(4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6), (4, 7), (4, 8)]},
            {"path": [(1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (6, 9), (7, 9), (8, 9)]},
        ],
        "key": None, "door": None,
        "gems": [(0, 9), (9, 0)],
        "desc": "Two mazes, two monsters. Navigate the double trap!",
        "features": ["12 walls (maze)", "2 monsters", "6 lava"],
        "stars": 7,
    },
    9: {
        "name": "Dragon's Gate",
        "rows": 11, "cols": 11,
        "start": (0, 0), "goal": (10, 10),
        "walls": [(5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7), (5, 8), (5, 9)],
        "lava": [(8, 2), (8, 3), (8, 4), (8, 5), (2, 2), (2, 3)],
        "enemies": [
            {"path": [(3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7), (3, 8), (3, 9)]},
            {"path": [(6, 10), (7, 10), (8, 10), (9, 10)]},
        ],
        "key": (10, 0), "door": (10, 9),
        "gems": [(0, 10), (10, 5)],
        "desc": "Cross the great wall, dodge two dragons, find the key, unlock the gate!",
        "features": ["Key + Door", "2 monsters", "6 lava", "Long wall"],
        "stars": 8,
    },
    10: {
        "name": "Ultimate Treasure Vault",
        "rows": 12, "cols": 12,
        "start": (0, 0), "goal": (11, 11),
        "walls": [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7), (3, 8), (8, 3), (8, 4), (8, 5), (8, 6), (8, 7), (8, 8), (8, 9), (8, 10), (8, 11)],
        "lava": [(6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (10, 2), (10, 3), (10, 4), (1, 6), (2, 6)],
        "enemies": [
            {"path": [(5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6), (5, 7), (5, 8), (5, 9), (5, 10)]},
            {"path": [(1, 10), (2, 10), (3, 10), (4, 10), (5, 10), (6, 10), (7, 10)]},
            {"path": [(9, 1), (9, 2), (9, 3), (9, 4), (9, 5), (9, 6), (9, 7), (9, 8)]},
        ],
        "key": (0, 11), "door": (11, 10),
        "gems": [(11, 0), (0, 6), (6, 11)],
        "desc": "The final vault! 3 monsters, 2 walls, key + door, 10 lava. Only a trained agent can win!",
        "features": ["3 monsters", "18 walls", "10 lava", "Key + Door", "3 gems"],
        "stars": 10,
    },
}

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
ACTION_NAMES = {0: "Up ⬆️", 1: "Down ⬇️", 2: "Left ⬅️", 3: "Right ➡️"}

# ============================================================
# ENVIRONMENT
# ============================================================
class GridEnv:
    def __init__(self, level_id):
        cfg = LEVELS[level_id]
        self.level_id = level_id
        self.rows = cfg["rows"]
        self.cols = cfg["cols"]
        self.start = cfg["start"]
        self.goal = cfg["goal"]
        self.walls = set(cfg["walls"])
        self.lava = set(cfg["lava"])
        self.key_pos = cfg["key"]
        self.door_pos = cfg["door"]
        self.gems = list(cfg["gems"])
        self.enemy_paths = [list(e["path"]) for e in cfg["enemies"]]
        self.max_steps = 100 if self.rows <= 8 else 150
        self.reset()

    def reset(self):
        self.pos = self.start
        self.has_key = False
        self.gems_collected = set()
        self.steps = 0
        self.enemy_idx = [0 for _ in self.enemy_paths]
        self.enemy_dir = [1 for _ in self.enemy_paths]
        self.enemy_positions = [p[0] for p in self.enemy_paths]
        return self.state_id()

    def state_id(self):
        r, c = self.pos
        return (r * self.cols + c) * 2 + (1 if self.has_key else 0)

    def _move_enemies(self):
        new_positions = []
        for i, path in enumerate(self.enemy_paths):
            idx = self.enemy_idx[i]
            direction = self.enemy_dir[i]
            nxt = idx + direction
            if nxt >= len(path):
                direction = -1
                nxt = idx - 1
            elif nxt < 0:
                direction = 1
                nxt = idx + 1
            self.enemy_idx[i] = nxt
            self.enemy_dir[i] = direction
            new_positions.append(path[nxt])
        self.enemy_positions = new_positions

    def step(self, action):
        dr, dc = ACTIONS[action]
        r, c = self.pos
        nr, nc = r + dr, c + dc
        reward = -1
        reached_goal = False
        done = False
        event = "move"

        # Bounds / wall / locked door / locked goal
        blocked = False
        if not (0 <= nr < self.rows and 0 <= nc < self.cols):
            blocked = True
            event = "wall_bump"
        elif (nr, nc) in self.walls:
            blocked = True
            event = "wall_bump"
        elif self.door_pos is not None and (nr, nc) == self.door_pos and not self.has_key:
            blocked = True
            event = "door_locked"
        elif self.door_pos is not None and (nr, nc) == self.goal and not self.has_key:
            blocked = True
            event = "goal_locked"

        if not blocked:
            self.pos = (nr, nc)

        # Enemies move every step
        self._move_enemies()
        self.steps += 1

        # Lava
        if self.pos in self.lava:
            reward = -10
            event = "lava"
            self.pos = self.start
        # Enemy collision
        elif self.pos in self.enemy_positions:
            reward = -10
            event = "enemy_hit"
            self.pos = self.start
        else:
            # Key
            if self.key_pos is not None and self.pos == self.key_pos and not self.has_key:
                self.has_key = True
                reward = 5
                event = "key"
            # Gem
            if self.pos in self.gems and self.pos not in self.gems_collected:
                self.gems_collected.add(self.pos)
                reward = reward + 5 if reward == 5 else 5
                if event == "move":
                    event = "gem"
            # Goal
            if self.pos == self.goal and (self.door_pos is None or self.has_key):
                reward = 20
                reached_goal = True
                done = True
                event = "goal"

        if self.steps >= self.max_steps:
            done = True
            if not reached_goal:
                event = "timeout"

        info = {"reached_goal": reached_goal, "event": event}
        return self.state_id(), reward, done, info


# ============================================================
# RL TRAINING
# ============================================================
def epsilon_greedy(Q, state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.randint(4)
    return int(np.argmax(Q[state]))

def train_agent(algo, level_id, episodes=2000, alpha=0.1, gamma=0.95,
                epsilon_start=1.0, epsilon_decay=0.995, max_steps=None):
    env = GridEnv(level_id)
    if max_steps is not None:
        env.max_steps = max_steps
    n_states = env.rows * env.cols * 2
    Q = np.zeros((n_states, 4))
    rewards_hist, steps_hist, success_hist = [], [], []

    for ep in range(episodes):
        epsilon = max(0.01, epsilon_start * (epsilon_decay ** ep))
        state = env.reset()
        total_r, steps, done = 0, 0, False
        info = {"reached_goal": False}
        if algo == "SARSA":
            action = epsilon_greedy(Q, state, epsilon)
        while not done:
            if algo == "SARSA":
                next_state, reward, done, info = env.step(action)
                total_r += reward
                steps += 1
                if done:
                    target = reward
                    Q[state, action] += alpha * (target - Q[state, action])
                else:
                    next_action = epsilon_greedy(Q, next_state, epsilon)
                    target = reward + gamma * Q[next_state, next_action]
                    Q[state, action] += alpha * (target - Q[state, action])
                    action = next_action
                state = next_state
            else:  # Q-Learning
                action = epsilon_greedy(Q, state, epsilon)
                next_state, reward, done, info = env.step(action)
                total_r += reward
                steps += 1
                target = reward if done else reward + gamma * np.max(Q[next_state])
                Q[state, action] += alpha * (target - Q[state, action])
                state = next_state
        rewards_hist.append(total_r)
        steps_hist.append(steps)
        success_hist.append(1 if info.get("reached_goal") else 0)

    return Q, rewards_hist, steps_hist, success_hist

def greedy_rollout(Q, level_id, max_steps=150):
    env = GridEnv(level_id)
    env.max_steps = max_steps
    state = env.reset()
    trajectory = [(env.pos, list(env.enemy_positions), env.has_key, set(env.gems_collected))]
    total_r = 0
    done = False
    info = {"reached_goal": False}
    while not done:
        action = int(np.argmax(Q[state]))
        state, reward, done, info = env.step(action)
        total_r += reward
        trajectory.append((env.pos, list(env.enemy_positions), env.has_key, set(env.gems_collected)))
    return trajectory, total_r, info.get("reached_goal", False)


# ============================================================
# BOARD RENDERING
# ============================================================
def render_board_html(level_id, player_pos, has_key, gems_collected, enemy_positions, is_ai=False):
    cfg = LEVELS[level_id]
    rows, cols = cfg["rows"], cfg["cols"]
    walls = set(cfg["walls"])
    lava = set(cfg["lava"])
    goal = cfg["goal"]
    key_pos = cfg["key"]
    door_pos = cfg["door"]
    gems = set(cfg["gems"])
    enemies = set(enemy_positions) if enemy_positions else set()
    player_emoji = "🤖" if is_ai else "🧑"

    html = '<div style="overflow-x:auto;"><table style="border-collapse:collapse;margin:auto;">'
    for r in range(rows):
        html += "<tr>"
        for c in range(cols):
            cell = (r, c)
            bg = "#f8f9fa"
            emoji = ""
            border = "1px solid #dee2e6"
            if cell in walls:
                bg = "#495057"; emoji = "🧱"
            elif cell in lava:
                bg = "#ff6b6b"; emoji = "🔥"
            elif cell == goal:
                bg = "#ffd43b"; emoji = "💎"
            elif key_pos is not None and cell == key_pos and not has_key:
                bg = "#ffe8cc"; emoji = "🔑"
            elif door_pos is not None and cell == door_pos:
                bg = "#d0bfff" if has_key else "#9775fa"; emoji = "🔓" if has_key else "🚪"
            elif cell in gems and cell not in gems_collected:
                bg = "#e7f5ff"; emoji = "⭐"
            elif cell == cfg["start"]:
                bg = "#d3f9d8"; emoji = "🏁" if cell != player_pos else ""
            if cell in enemies and cell != player_pos:
                bg = "#ffc9c9"; emoji = "👾"
            if cell == player_pos:
                bg = "#a5d8ff"; emoji = player_emoji
            html += f'<td style="width:44px;height:44px;text-align:center;font-size:22px;background:{bg};border:{border};">{emoji}</td>'
        html += "</tr>"
    html += "</table></div>"
    return html

def legend_html():
    return """
    <div style="display:flex;flex-wrap:wrap;gap:12px;justify-content:center;margin:10px 0;font-size:14px;">
      <span>🧑 You</span><span>🤖 AI Agent</span><span>💎 Treasure (Goal +20)</span>
      <span>🔑 Key (+5)</span><span>🚪 Locked Door</span><span>🔓 Unlocked</span>
      <span>🧱 Wall</span><span>🔥 Lava (-10)</span><span>👾 Monster (-10)</span>
      <span>⭐ Gem (+5)</span><span>🏁 Start</span>
    </div>
    <div style="text-align:center;font-size:13px;color:#666;">Step cost: -1 per move &nbsp;|&nbsp; Wall bump: -1 &nbsp;|&nbsp; Lava/Monster: -10 + back to start</div>
    """

# ============================================================
# SESSION STATE
# ============================================================
def init_state():
    if "current_level" not in st.session_state:
        st.session_state.current_level = 1
        st.session_state.player_pos = LEVELS[1]["start"]
        st.session_state.has_key = False
        st.session_state.gems_collected = set()
        st.session_state.score = 0
        st.session_state.steps = 0
        st.session_state.completed = set()
        st.session_state.enemy_positions = [e["path"][0] for e in LEVELS[1]["enemies"]]
        st.session_state.enemy_idx = [0 for _ in LEVELS[1]["enemies"]]
        st.session_state.enemy_dir = [1 for _ in LEVELS[1]["enemies"]]
        st.session_state.last_event = "Welcome! Use arrow buttons to move. Reach 💎 to win!"
        st.session_state.train_results = {}  # (algo, level) -> dict
        st.session_state.ai_trajectory = None
        st.session_state.ai_level = None
        st.session_state.ai_algo = None
        st.session_state.ai_step = 0
        st.session_state.show_ai = False

init_state()

def reset_player(level_id):
    cfg = LEVELS[level_id]
    st.session_state.current_level = level_id
    st.session_state.player_pos = cfg["start"]
    st.session_state.has_key = False
    st.session_state.gems_collected = set()
    st.session_state.score = 0
    st.session_state.steps = 0
    st.session_state.enemy_positions = [e["path"][0] for e in cfg["enemies"]]
    st.session_state.enemy_idx = [0 for _ in cfg["enemies"]]
    st.session_state.enemy_dir = [1 for _ in cfg["enemies"]]
    st.session_state.last_event = f"Level {level_id}: {cfg['name']} — {cfg['desc']}"
    st.session_state.show_ai = False
    st.session_state.ai_trajectory = None

def move_enemies_interactive():
    cfg = LEVELS[st.session_state.current_level]
    new_pos = []
    for i, e in enumerate(cfg["enemies"]):
        path = e["path"]
        idx = st.session_state.enemy_idx[i]
        d = st.session_state.enemy_dir[i]
        nxt = idx + d
        if nxt >= len(path):
            d = -1; nxt = idx - 1
        elif nxt < 0:
            d = 1; nxt = idx + 1
        st.session_state.enemy_idx[i] = nxt
        st.session_state.enemy_dir[i] = d
        new_pos.append(path[nxt])
    st.session_state.enemy_positions = new_pos

def player_move(action):
    level_id = st.session_state.current_level
    cfg = LEVELS[level_id]
    dr, dc = ACTIONS[action]
    r, c = st.session_state.player_pos
    nr, nc = r + dr, c + dc
    walls = set(cfg["walls"]); lava = set(cfg["lava"])
    goal = cfg["goal"]; key_pos = cfg["key"]; door_pos = cfg["door"]
    reward = -1; event = "move"
    blocked = False
    if not (0 <= nr < cfg["rows"] and 0 <= nc < cfg["cols"]):
        blocked = True; event = "wall_bump"
    elif (nr, nc) in walls:
        blocked = True; event = "wall_bump"
    elif door_pos is not None and (nr, nc) == door_pos and not st.session_state.has_key:
        blocked = True; event = "door_locked"
    elif door_pos is not None and (nr, nc) == goal and not st.session_state.has_key:
        blocked = True; event = "goal_locked"
    if not blocked:
        st.session_state.player_pos = (nr, nc)
    move_enemies_interactive()
    st.session_state.steps += 1
    pos = st.session_state.player_pos
    if pos in lava:
        reward = -10; event = "lava"; st.session_state.player_pos = cfg["start"]
    elif pos in st.session_state.enemy_positions:
        reward = -10; event = "enemy_hit"; st.session_state.player_pos = cfg["start"]
    else:
        if key_pos is not None and pos == key_pos and not st.session_state.has_key:
            st.session_state.has_key = True; reward = 5; event = "key"
        if pos in cfg["gems"] and pos not in st.session_state.gems_collected:
            st.session_state.gems_collected.add(pos)
            reward = reward + 5 if reward == 5 else 5
            if event == "move": event = "gem"
        if pos == goal and (door_pos is None or st.session_state.has_key):
            reward = 20; event = "goal"
    st.session_state.score += reward
    msgs = {
        "move": "Moved. Keep going!",
        "wall_bump": "🧱 Wall! Can't go there (-1)",
        "door_locked": "🚪 Locked! Find the 🔑 key first (-1)",
        "goal_locked": "🔒 Treasure locked! Need key first (-1)",
        "lava": "🔥 Lava! -10, back to start!",
        "enemy_hit": "👾 Monster hit you! -10, back to start!",
        "key": "🔑 Key collected! +5 — Door unlocked!",
        "gem": "⭐ Gem! +5 bonus!",
        "goal": "💎 TREASURE FOUND! +20 — Level Complete!",
    }
    st.session_state.last_event = msgs.get(event, event)
    if event == "goal":
        st.session_state.completed.add(level_id)
        st.balloons()
        nxt = level_id + 1
        if nxt <= 10:
            st.session_state.last_event += f" Level {nxt} unlocked! 🎉"
        else:
            st.session_state.last_event += " 🏆 ALL 10 LEVELS COMPLETE! You are an RL Champion!"
    return event

# ============================================================
# UI HEADER
# ============================================================
st.title("🏆 Treasure Hunt RL — 10-Level GridWorld")
st.markdown("**CSA4708 Reinforcement Learning | CA2 Project (Module 3: TD Learning)** &nbsp;•&nbsp; **SARSA vs Q-Learning** &nbsp;•&nbsp; Play yourself OR watch the AI learn!")
st.info("🎯 **Goal:** Reach the 💎 treasure. Each level gets harder — walls, lava, monsters, keys & doors. Complete all 10 levels! &nbsp;|&nbsp; 🤖 **AI Mode:** Train SARSA / Q-Learning live and watch the agent play greedily.")

# Sidebar
with st.sidebar:
    st.header("⚙️ Controls")
    level_options = {f"Level {i} — {LEVELS[i]['name']} {'⭐'*LEVELS[i]['stars']}": i for i in range(1, 11)}
    selected = st.selectbox("Select Level", list(level_options.keys()), index=st.session_state.current_level - 1)
    new_level = level_options[selected]
    if new_level != st.session_state.current_level:
        reset_player(new_level)
        st.rerun()
    cfg = LEVELS[st.session_state.current_level]
    st.markdown(f"**{cfg['name']}** — {cfg['desc']}")
    st.markdown("Features: " + ", ".join(cfg["features"]))
    st.markdown(f"Grid: {cfg['rows']}×{cfg['cols']} | Max steps: {100 if cfg['rows']<=8 else 150}")
    st.divider()
    st.subheader("🤖 AI Training Settings")
    algo_choice = st.radio("Algorithm", ["Q-Learning", "SARSA", "Compare Both"], index=0)
    episodes = st.slider("Episodes", 500, 5000, 3000, step=500)
    alpha = st.slider("Learning rate α", 0.01, 0.5, 0.1, step=0.01)
    gamma = st.slider("Discount γ", 0.5, 0.99, 0.95, step=0.01)
    epsilon_decay = st.slider("ε decay", 0.99, 0.999, 0.995, step=0.001)
    st.divider()
    if st.button("🔄 Reset Level", use_container_width=True):
        reset_player(st.session_state.current_level)
        st.rerun()
    if st.button("🏠 Go to Level 1", use_container_width=True):
        reset_player(1)
        st.rerun()

# Level progress bar
completed = st.session_state.completed
prog_cols = st.columns(10)
for i in range(1, 11):
    with prog_cols[i-1]:
        if i in completed:
            st.success(f"✅ L{i}")
        elif i == st.session_state.current_level:
            st.info(f"▶️ L{i}")
        else:
            st.caption(f"🔒 L{i}")
st.progress(len(completed) / 10, text=f"Progress: {len(completed)}/10 levels complete")

tab_play, tab_train, tab_compare, tab_learn = st.tabs(["🎮 Play Game", "🤖 Train AI & Watch", "📊 SARSA vs Q-Learning", "📖 How It Works (Viva)"])

# ============================================================
# TAB 1: PLAY
# ============================================================
with tab_play:
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader(f"Level {st.session_state.current_level}: {LEVELS[st.session_state.current_level]['name']}")
        st.markdown(legend_html(), unsafe_allow_html=True)
        st.markdown(render_board_html(
            st.session_state.current_level,
            st.session_state.player_pos,
            st.session_state.has_key,
            st.session_state.gems_collected,
            st.session_state.enemy_positions,
            is_ai=False
        ), unsafe_allow_html=True)
        st.write(f"**{st.session_state.last_event}**")
        # Movement pad
        st.markdown("**Move:**")
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            st.write("")
        with c2:
            if st.button("⬆️ Up", key="up", use_container_width=True):
                player_move(0); st.rerun()
        with c3:
            st.write("")
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            if st.button("⬅️ Left", key="left", use_container_width=True):
                player_move(2); st.rerun()
        with c2:
            if st.button("⬇️ Down", key="down", use_container_width=True):
                player_move(1); st.rerun()
        with c3:
            if st.button("➡️ Right", key="right", use_container_width=True):
                player_move(3); st.rerun()
        if st.session_state.current_level in st.session_state.completed and st.session_state.current_level < 10:
            if st.button(f"➡️ Go to Level {st.session_state.current_level+1}", use_container_width=True):
                reset_player(st.session_state.current_level + 1); st.rerun()
    with right:
        st.subheader("📈 Your Stats")
        st.metric("Score", st.session_state.score)
        st.metric("Steps Taken", st.session_state.steps)
        st.metric("Key", "🔑 Yes" if st.session_state.has_key else "🔒 No")
        st.metric("Gems", f"{len(st.session_state.gems_collected)}/{len(LEVELS[st.session_state.current_level]['gems'])}")
        st.metric("Position", f"({st.session_state.player_pos[0]}, {st.session_state.player_pos[1]})")
        st.divider()
        st.subheader("🗺️ Level Map")
        for i in range(1, 11):
            status = "✅ Done" if i in completed else ("▶️ Current" if i == st.session_state.current_level else "🔒 Locked")
            st.write(f"**Level {i}: {LEVELS[i]['name']}** — {status} {'⭐'*LEVELS[i]['stars']}")
        st.divider()
        st.subheader("💡 Tips for Demo")
        st.write("- Play Level 1 live (30 sec), then switch to AI mode for higher levels.")
        st.write("- Monsters move every step — time your crossing!")
        st.write("- Key levels: get 🔑 before 🚪.")

# ============================================================
# TAB 2: TRAIN AI
# ============================================================
with tab_train:
    st.subheader("🤖 Train the Agent (Live)")
    st.write("Click **Train** to run SARSA or Q-Learning on the current level. Training 3000 episodes takes ~3 seconds. Then click **Watch AI Play** to see the greedy policy in action. Tip: use 3000+ episodes for Level 10.")
    train_algo = "Q-Learning" if algo_choice == "Q-Learning" else "SARSA" if algo_choice == "SARSA" else "Q-Learning"
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if st.button("🚀 Train Agent", use_container_width=True):
            with st.spinner(f"Training {train_algo} on Level {st.session_state.current_level}..."):
                Q, rh, sh, succ = train_agent(train_algo, st.session_state.current_level,
                                              episodes=episodes, alpha=alpha, gamma=gamma,
                                              epsilon_decay=epsilon_decay)
                traj, total_r, reached = greedy_rollout(Q, st.session_state.current_level)
                st.session_state.train_results[(train_algo, st.session_state.current_level)] = {
                    "Q": Q, "rewards": rh, "steps": sh, "success": succ,
                    "trajectory": traj, "rollout_reward": total_r, "rollout_success": reached,
                    "episodes": episodes, "alpha": alpha, "gamma": gamma,
                }
                st.session_state.ai_trajectory = traj
                st.session_state.ai_level = st.session_state.current_level
                st.session_state.ai_algo = train_algo
                st.session_state.ai_step = 0
                st.session_state.show_ai = True
            st.success(f"✅ Trained {train_algo}! Rollout: {'🎉 Reached treasure!' if reached else '❌ Did not reach'} (Reward {total_r}, {len(traj)-1} steps)")
            st.rerun()
    with col_info:
        st.write(f"Training on **Level {st.session_state.current_level}** with **{train_algo}** | Episodes: {episodes} | α={alpha} | γ={gamma} | ε decay={epsilon_decay}")

    key = (train_algo, st.session_state.current_level)
    if key in st.session_state.train_results:
        res = st.session_state.train_results[key]
        # Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Avg Reward (last 100 eps)", f"{np.mean(res['rewards'][-100:]):.1f}")
        m2.metric("Success Rate (last 100)", f"{np.mean(res['success'][-100:])*100:.0f}%")
        m3.metric("Avg Steps (last 100)", f"{np.mean(res['steps'][-100:]):.1f}")
        m4.metric("Greedy Rollout", f"{'✅ Win' if res['rollout_success'] else '❌ Fail'} ({res['rollout_reward']})")
        # Learning curve
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(res["rewards"], alpha=0.3, label="Per episode")
        # moving average
        w = 50
        ma = np.convolve(res["rewards"], np.ones(w)/w, mode="valid")
        ax.plot(ma, label=f"Moving avg (w={w})", linewidth=2)
        ax.set_xlabel("Episode"); ax.set_ylabel("Cumulative Reward")
        ax.set_title(f"{train_algo} Learning Curve — Level {st.session_state.current_level} ({LEVELS[st.session_state.current_level]['name']})")
        ax.legend(); ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        # Watch AI Play
        st.divider()
        st.subheader("▶️ Watch AI Play (Greedy Policy)")
        traj = res["trajectory"]
        if "ai_step" not in st.session_state or st.session_state.ai_level != st.session_state.current_level:
            st.session_state.ai_step = 0
        step_idx = min(st.session_state.ai_step, len(traj)-1)
        pos, enemies, has_key, gems_c = traj[step_idx]
        st.markdown(render_board_html(st.session_state.current_level, pos, has_key, gems_c, enemies, is_ai=True), unsafe_allow_html=True)
        st.write(f"Step {step_idx}/{len(traj)-1} | Position {pos} | {'🔑 Has key' if has_key else 'No key'}")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("⏮️ Restart", key="ai_restart"):
                st.session_state.ai_step = 0; st.rerun()
        with b2:
            if st.button("⏭️ Next Step", key="ai_next"):
                st.session_state.ai_step = min(step_idx+1, len(traj)-1); st.rerun()
        with b3:
            if st.button("▶️ Auto Play", key="ai_auto"):
                board_ph = st.empty()
                info_ph = st.empty()
                for i in range(len(traj)):
                    p, e, hk, gc = traj[i]
                    board_ph.markdown(render_board_html(st.session_state.current_level, p, hk, gc, e, is_ai=True), unsafe_allow_html=True)
                    info_ph.write(f"Step {i}/{len(traj)-1} | Position {p} | {'🔑 Has key' if hk else 'No key'}")
                    time.sleep(0.25)
                st.session_state.ai_step = len(traj)-1
                if res["rollout_success"]:
                    st.balloons()
                    st.success("🤖 AI reached the treasure! 🎉")
                time.sleep(0.5)
                st.rerun()
        with b4:
            if st.button("⏭️ Skip to End", key="ai_end"):
                st.session_state.ai_step = len(traj)-1; st.rerun()
        # Q-table snippet
        st.divider()
        st.subheader("🧠 Q-Table (first 5 states)")
        Q = res["Q"]
        q_df = pd.DataFrame(
            np.round(Q[:5], 2),
            columns=["Up ⬆️", "Down ⬇️", "Left ⬅️", "Right ➡️"],
            index=[f"State {i}" for i in range(min(5, len(Q)))],
        )
        st.dataframe(q_df, use_container_width=True)
        st.write("Q(s,a) = value of taking action a in state s. Greedy action = argmax Q(s,·).")
    else:
        st.info("👆 Click **Train Agent** to start. Try Level 1 first — it learns in seconds!")

# ============================================================
# TAB 3: COMPARE
# ============================================================
with tab_compare:
    st.subheader("📊 SARSA vs Q-Learning — Head-to-Head")
    st.write("Both algorithms use the **same TD update** but differ in the target: **SARSA** uses the *actually taken* next action (on-policy), **Q-Learning** uses the *best* next action (off-policy). Train both on the same level to compare.")
    if st.button("⚔️ Train Both & Compare", use_container_width=True):
        with st.spinner("Training SARSA and Q-Learning..."):
            Qs, rs, ss, succs = train_agent("SARSA", st.session_state.current_level, episodes=episodes, alpha=alpha, gamma=gamma, epsilon_decay=epsilon_decay)
            Qq, rq, sq, succq = train_agent("Q-Learning", st.session_state.current_level, episodes=episodes, alpha=alpha, gamma=gamma, epsilon_decay=epsilon_decay)
            trajs, rr_s, reach_s = greedy_rollout(Qs, st.session_state.current_level)
            traj_q, rr_q, reach_q = greedy_rollout(Qq, st.session_state.current_level)
            st.session_state.train_results[("SARSA", st.session_state.current_level)] = {"Q": Qs, "rewards": rs, "steps": ss, "success": succs, "trajectory": trajs, "rollout_reward": rr_s, "rollout_success": reach_s, "episodes": episodes, "alpha": alpha, "gamma": gamma}
            st.session_state.train_results[("Q-Learning", st.session_state.current_level)] = {"Q": Qq, "rewards": rq, "steps": sq, "success": succq, "trajectory": traj_q, "rollout_reward": rr_q, "rollout_success": reach_q, "episodes": episodes, "alpha": alpha, "gamma": gamma}
        st.success("✅ Both trained! See comparison below.")
        st.rerun()
    ks = ("SARSA", st.session_state.current_level)
    kq = ("Q-Learning", st.session_state.current_level)
    if ks in st.session_state.train_results and kq in st.session_state.train_results:
        rs = st.session_state.train_results[ks]; rq = st.session_state.train_results[kq]
        fig, ax = plt.subplots(figsize=(10, 4))
        w = 50
        ma_s = np.convolve(rs["rewards"], np.ones(w)/w, mode="valid")
        ma_q = np.convolve(rq["rewards"], np.ones(w)/w, mode="valid")
        ax.plot(ma_s, label="SARSA (on-policy)", linewidth=2)
        ax.plot(ma_q, label="Q-Learning (off-policy)", linewidth=2)
        ax.set_xlabel("Episode"); ax.set_ylabel("Avg Reward (moving avg)")
        ax.set_title(f"SARSA vs Q-Learning — Level {st.session_state.current_level} ({LEVELS[st.session_state.current_level]['name']})")
        ax.legend(); ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        # Table
        df = pd.DataFrame({
            "Metric": ["Avg reward (last 100)", "Success rate (last 100)", "Avg steps (last 100)", "Greedy rollout"],
            "SARSA": [f"{np.mean(rs['rewards'][-100:]):.1f}", f"{np.mean(rs['success'][-100:])*100:.0f}%", f"{np.mean(rs['steps'][-100:]):.1f}", f"{'✅ Win' if rs['rollout_success'] else '❌ Fail'} ({rs['rollout_reward']})"],
            "Q-Learning": [f"{np.mean(rq['rewards'][-100:]):.1f}", f"{np.mean(rq['success'][-100:])*100:.0f}%", f"{np.mean(rq['steps'][-100:]):.1f}", f"{'✅ Win' if rq['rollout_success'] else '❌ Fail'} ({rq['rollout_reward']})"],
        })
        st.dataframe(df, use_container_width=True)
        st.write("**Takeaway for viva:** Q-Learning (off-policy, max target) usually learns faster / finds shorter paths. SARSA (on-policy) is more conservative and safer near lava/monsters. Both converge to optimal with enough episodes.")
        # Watch both
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("🤖 SARSA Agent")
            p, e, hk, gc = rs["trajectory"][-1]
            st.markdown(render_board_html(st.session_state.current_level, p, hk, gc, e, is_ai=True), unsafe_allow_html=True)
            st.write(f"Final: {p} | {'✅ Win' if rs['rollout_success'] else '❌ Fail'}")
        with c2:
            st.subheader("🤖 Q-Learning Agent")
            p, e, hk, gc = rq["trajectory"][-1]
            st.markdown(render_board_html(st.session_state.current_level, p, hk, gc, e, is_ai=True), unsafe_allow_html=True)
            st.write(f"Final: {p} | {'✅ Win' if rq['rollout_success'] else '❌ Fail'}")
    else:
        st.info("👆 Click **Train Both & Compare** to run the head-to-head on the current level.")

# ============================================================
# TAB 4: HOW IT WORKS
# ============================================================
with tab_learn:
    st.subheader("📖 How It Works — For Your Viva & PPT")
    st.markdown("""
    ### 1. Problem as an MDP
    - **States (S):** Every cell (row, col) + has-key flag → `state_id = (r*cols + c)*2 + has_key`
    - **Actions (A):** 4 moves — Up, Down, Left, Right
    - **Rewards (R):** Step -1, Wall -1, Lava/Monster -10, Key +5, Gem +5, Treasure +20
    - **Goal:** Maximize cumulative reward = find shortest safe path to 💎

    ### 2. TD Learning (Module 3)
    Temporal Difference learning updates value estimates **from the TD error** — the difference between the predicted value and the observed reward + next value. It learns **online, one step at a time**, without waiting for the episode to end (unlike Monte Carlo).

    **TD(0) Prediction update:**
    ```
    V(S) ← V(S) + α [ R + γ·V(S') − V(S) ]
    ```
    where `δ = R + γ·V(S') − V(S)` is the TD error.

    ### 3. SARSA (On-Policy TD Control)
    ```
    Q(S,A) ← Q(S,A) + α [ R + γ·Q(S',A') − Q(S,A) ]
    ```
    - `A'` is the action **actually taken** next (chosen ε-greedily).
    - Learns the value of the **behavior policy** — safer, more conservative.
    - In our game: SARSA learns to avoid lava/monsters more cautiously.

    ### 4. Q-Learning (Off-Policy TD Control)
    ```
    Q(S,A) ← Q(S,A) + α [ R + γ·max_a' Q(S',a') − Q(S,A) ]
    ```
    - Uses the **best** next action (`max`), regardless of what was actually taken.
    - Learns the **optimal policy** directly — usually faster, finds shorter paths.
    - In our game: Q-Learning typically reaches 💎 in fewer steps.

    ### 5. ε-Greedy Exploration
    - With prob ε: random action (explore). With prob 1−ε: greedy `argmax Q` (exploit).
    - ε starts at 1.0 and decays (`ε ← ε × 0.995` each episode) → early exploration, late exploitation.

    ### 6. SARSA vs Q-Learning vs DP vs MC
    | Method | Update | Policy | Needs model? | Learns online? |
    |---|---|---|---|---|
    | DP | Full backup | Optimal | Yes | No |
    | MC | End-of-episode return | On-policy | No | No (waits) |
    | TD(0) | 1-step TD error | Prediction | No | Yes |
    | SARSA | 1-step, actual A' | On-policy control | No | Yes |
    | Q-Learning | 1-step, max A' | Off-policy control | No | Yes |

    ### 7. Demo Script (10 minutes, 5 members)
    1. **Member 1 (Intro):** Problem + MDP mapping (2 min)
    2. **Member 2 (Play):** Play Level 1 manually, show rewards (2 min)
    3. **Member 3 (Train):** Train Q-Learning live, show learning curve (2 min)
    4. **Member 4 (Watch + Compare):** Auto-play AI, SARSA vs Q-Learning chart (2 min)
    5. **Member 5 (Levels + Conclusion):** Jump to Level 7/10, show difficulty scaling + results (2 min)
    """)
    st.divider()
    st.subheader("🧪 Try This Live in Class")
    st.write("1. Play Level 1 manually → reach 💎 in ~8 steps.")
    st.write("2. Train Q-Learning (2000 eps) → watch learning curve rise → Auto Play → AI wins greedily.")
    st.write("3. Train Both → compare curves → explain on-policy vs off-policy.")
    st.write("4. Jump to Level 7 (Key & Door) → show state includes has-key flag.")
    st.write("5. Jump to Level 10 → show 3 monsters + maze → AI still wins after training!")

st.divider()
st.caption("CSA4708 CA2 • Treasure Hunt RL • Built with Streamlit + NumPy + Matplotlib • TD(0) / SARSA / Q-Learning • Good luck! 🍀")
