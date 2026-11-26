# PPT Outline — Treasure Hunt RL (CSA4708 CA2)
**8 slides, 10 minutes. Each slide = ~1 min. All 5 members present.**

---

## Slide 1: Title & Objectives (Member 1)
**Title:** Treasure Hunt RL: 10-Level GridWorld with SARSA & Q-Learning
**Team:** [Your 5 names + USNs]
**Objectives:**
- Model a game as an MDP (States, Actions, Rewards)
- Implement TD(0) Prediction, SARSA, Q-Learning from scratch
- Show level-up difficulty (walls → lava → monsters → key/door)
- Compare on-policy vs off-policy learning live

**Speaker note:** "We built a playable game + AI that learns to play it. You can play yourself, or watch the AI learn."

---

## Slide 2: Problem Statement & Real-World Application (Member 1)
**Problem:** Agent starts at 🏁, must reach 💎 treasure while avoiding 🧱 walls, 🔥 lava, 👾 monsters. Higher levels add 🔑 key + 🚪 door dependency.
**Real-world:** Robot warehouse navigation, rescue robot pathfinding, game NPC AI, autonomous delivery — all are grid MDPs with obstacles + dynamic hazards.
**Why GridWorld?** Simple to visualize, rigorous MDP, perfect for TD learning demo.

**Speaker note:** "This is exactly how warehouse robots learn shortest safe paths."

---

## Slide 3: RL Concept — MDP + TD Learning (Member 2)
**MDP mapping:**
- S = (row, col, has_key) → `state_id = (r*cols + c)*2 + has_key`
- A = {Up, Down, Left, Right}
- R = Step -1, Wall -1, Lava/Monster -10, Key +5, Gem +5, Treasure +20
- γ = 0.95, α = 0.1, ε: 1.0 → 0.01 (decay 0.995)

**TD(0) Prediction:** `V(S) ← V(S) + α[R + γV(S') − V(S)]`
TD error δ = R + γV(S') − V(S). Learns online, 1-step, no model needed.

**Speaker note:** "TD learns from surprise — the difference between what we expected and what happened."

---

## Slide 4: Algorithms — SARSA vs Q-Learning (Member 2)
**SARSA (On-Policy):** `Q(S,A) ← Q(S,A) + α[R + γQ(S',A') − Q(S,A)]`
- A' = actually taken next action. Conservative, safe near lava.

**Q-Learning (Off-Policy):** `Q(S,A) ← Q(S,A) + α[R + γ·max Q(S',a') − Q(S,A)]`
- Uses best next action. Faster, optimal, shorter paths.

**Workflow:** Reset → ε-greedy action → step env → TD update → repeat → decay ε → greedy rollout

**Speaker note:** "Same update, different target. SARSA asks 'what did I actually do next?', Q-Learning asks 'what's the best I could do next?'"

---

## Slide 5: System Architecture (Member 3)
```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│ Streamlit UI│────▶│ GridEnv      │────▶│ Agent        │
│ (Play/Train)│◀────│ (10 levels)  │◀────│ (SARSA/Q)    │
└─────────────┘     └──────────────┘     └──────────────┘
       │                   │                    │
       ▼                   ▼                    ▼
  Board + Charts      Rewards/States      Q-Table + Curves
```
- **UI:** Streamlit tabs — Play, Train, Compare, Viva
- **Env:** 10 level configs, monsters patrol, key/door logic
- **Agent:** NumPy Q-table, ε-greedy, TD updates
- **Tech:** Python, Streamlit, NumPy, Matplotlib

**Speaker note:** "Single-file app — easy to run anywhere in class."

---

## Slide 6: Implementation — Key Code (Member 3)
**Env step (excerpt):**
```python
if pos in lava: reward = -10; pos = start
elif pos in enemies: reward = -10; pos = start
elif pos == goal and has_key: reward = 20; done = True
```
**Q-Learning update:**
```python
target = reward + gamma * np.max(Q[next_state])
Q[state, action] += alpha * (target - Q[state, action])
```
**SARSA update:**
```python
next_action = epsilon_greedy(Q, next_state, epsilon)
target = reward + gamma * Q[next_state, next_action]
Q[state, action] += alpha * (target - Q[state, action])
```
**Speaker note:** "Only 2 lines differ between SARSA and Q-Learning — that's the whole on-policy vs off-policy story."

---

## Slide 7: Demo & Results (Member 4)
**Live demo order:**
1. Play Level 1 manually → win in 8 steps
2. Train Q-Learning (3000 eps, ~3 sec) → curve rises, success → 100%
3. Auto Play → AI wins greedily
4. Compare tab → SARSA vs Q-Learning curves side-by-side
5. Jump to Level 7 (key/door) + Level 10 (3 monsters) → train + win

**Results table (typical, Level 1):**
| Metric | SARSA | Q-Learning |
|---|---|---|
| Avg reward (last 100) | ~17 | ~17.5 |
| Success rate | 100% | 100% |
| Greedy steps | 8 | 8 |

**Level 10:** 100% success after 2000 eps, greedy rollout reaches vault in ~44 steps.

**Speaker note:** "Watch the curve — early episodes fail, later episodes win consistently. That's learning."

---

## Slide 8: Conclusion & Future Work (Member 5)
**Conclusion:**
- TD learning works: agent learns shortest safe path from rewards alone
- Q-Learning (off-policy) learns faster; SARSA (on-policy) is safer near hazards
- 10-level scaling proves generalization — same algorithm solves all difficulties
- Interactive + AI modes make RL tangible for users

**Future work:** Deep Q-Network (DQN) for larger maps, multi-agent monsters that learn too, Pygame graphics, leaderboard.

**Thank you! Questions?**

**Speaker note:** "We didn't just code algorithms — we built a game where you can feel the difference between on-policy and off-policy."
