<<<<<<< HEAD
# 🏆 Treasure Hunt RL — CSA4708 CA2 Project
**10-Level GridWorld with SARSA & Q-Learning (Module 3: TD Learning)**

## Quick Start (2 minutes)
```bash
cd gridworld_rl
pip install -r requirements.txt
streamlit run app.py
```
Open the URL shown (usually http://localhost:8501). For classroom projector, use fullscreen.

## What You Built
- **Interactive game:** Play yourself with arrow buttons (🧑) — 10 levels, increasing difficulty
- **AI mode:** Train SARSA / Q-Learning live, watch 🤖 play greedily, see learning curves
- **Compare mode:** SARSA vs Q-Learning head-to-head on same level
- **Viva tab:** All formulas + demo script built into the app

## 10 Levels (Difficulty Scaling)
| Level | Name | Grid | What's New |
|---|---|---|---|
| 1 | Tutorial Meadow | 5×5 | Empty — learn movement |
| 2 | Rocky Path | 6×6 | 4 walls |
| 3 | Lava River | 7×7 | Wall + 5 lava (-10) |
| 4 | Canyon Crossing | 8×8 | Long wall + 5 lava |
| 5 | Monster Patrol | 8×8 | 1 moving monster 👾 |
| 6 | Bridge of Fire | 9×9 | 1 bridge + monster guard |
| 7 | Key & Locked Door | 10×10 | 🔑 Key + 🚪 Door mechanic |
| 8 | Double Maze | 10×10 | 12 walls + 2 monsters |
| 9 | Dragon's Gate | 11×11 | Key+Door + 2 monsters |
| 10 | Ultimate Vault | 12×12 | 3 monsters + 18 walls + 10 lava + Key/Door |

**Rewards:** Step -1, Wall -1, Lava/Monster -10 (back to start), Key +5, Gem +5, Treasure +20

## 10-Minute Demo Script (5 Members × 2 min)
1. **Member 1 — Intro (2 min):** "Our project is a 10-level Treasure Hunt game modeled as an MDP. States = cells + has-key flag, Actions = 4 moves, Rewards = ... Goal = maximize cumulative reward." Show Level 1 board.
2. **Member 2 — Play (2 min):** Play Level 1 manually with arrow buttons. Reach 💎 in ~8 steps. Explain step cost -1 and why shortest path matters.
3. **Member 3 — Train (2 min):** Go to "Train AI" tab, select Q-Learning, click Train (3000 eps). Show learning curve rising, success rate → 100%. Explain TD update + ε-greedy.
4. **Member 4 — Watch + Compare (2 min):** Click Auto Play — AI wins greedily. Then Compare tab: Train Both, show SARSA vs Q-Learning curves. Explain on-policy (actual A') vs off-policy (max A').
5. **Member 5 — Levels + Conclusion (2 min):** Jump to Level 7 (Key & Door) — show state includes has-key. Jump to Level 10 — train + auto-play. Conclude: TD learns online, Q-Learning faster, SARSA safer. Show progress bar 10/10.

## Viva Q&A (Most Likely Questions)
- **TD(0) update?** `V(S) ← V(S) + α[R + γV(S') − V(S)]`, TD error δ = R + γV(S') − V(S)
- **SARSA update?** `Q(S,A) ← Q(S,A) + α[R + γQ(S',A') − Q(S,A)]` — uses actually taken A' (on-policy)
- **Q-Learning update?** `Q(S,A) ← Q(S,A) + α[R + γ·max Q(S',a') − Q(S,A)]` — uses best A' (off-policy)
- **SARSA vs Q-Learning?** SARSA conservative/safer, Q-Learning faster/optimal. Both TD control, model-free, online.
- **DP vs MC vs TD?** DP needs model + full backup, MC waits till episode end, TD learns 1-step online.
- **Why ε-greedy?** Explore early (ε=1), exploit late (ε→0.01). Decay 0.995/episode.
- **State with key?** `state_id = (r*cols + c)*2 + has_key` — doubles states but captures door dependency.

## PPT Structure (8 Slides, as per CA2)
1. Title + Team + Objectives
2. Problem Statement + Real-World Application (robot navigation, warehouse, pathfinding)
3. RL Concept: MDP + TD(0) + SARSA + Q-Learning formulas
4. Algorithm + Step-by-Step Workflow (ε-greedy loop diagram)
5. System Architecture (Streamlit UI → Env → Agent → Q-Table → Charts)
6. Implementation + Code Snippets (Env.step, train_agent, Q-update lines)
7. Demo Screenshots + Learning Curves (L1, L7, L10)
8. Results + Conclusion (success rates, SARSA vs Q-Learning table)

## Files
- `app.py` — Complete Streamlit app (single file, no other code needed)
- `requirements.txt` — Dependencies
- `README.md` — This file
- `PPT_Outline.md` — Slide-by-slide PPT content with speaker notes
=======
# Treasure-Hunt-RL-SARSA-QLearning
An interactive 10-level Treasure Hunt game using Reinforcement Learning, implementing SARSA and Q-Learning algorithms to train an AI agent for intelligent pathfinding.
>>>>>>> 8dc163afbab26ba2be1f76c5c9de90f8b7fbf0e0
