# The hop game: a hand-written environment small enough to draw, and PPO
# trained on it.
#
# Six squares in a row, numbered 0 to 5. The player starts on square 0.
# Each move is "step" (one square) or "jump" (two squares). Landing on a
# square pays the number printed on it. A move that reaches or passes
# square 5 stops on square 5, which pays 1.0 and ends the game (so from
# square 4 both moves land on square 5).
#
#   square : 0      1      2      3      4      5
#   reward : start  +0.2   -0.5   0      +0.5   +1.0 (end)
#
# Everything here is ours: the environment, the numbers on the squares,
# gamma = 0.9 and lambda = 0.8 (chosen so that discounting and blending are
# visible in a four-move game; the PPO paper used gamma = 0.99 and
# lambda = 0.95 on robots and Atari).
#
# Names follow the loop of the series: the "prompt" of a game is its start
# square, the "answer" is the list of moves; every model call takes both,
# and replays the moves to find the square before each move (the
# position). Padding after a game ends has mask 0 and is left out of every
# loss.
#
# Run: python -I hop_game.py > hop_game.out   (CPU; about 6 s for the
# whole script on our machine, of which the training loop is about 1.4 s;
# fixed seeds; stdout is deterministic; the training loop's wall time goes
# to stderr). Checked with torch 2.11.0+cpu, Python 3.13.

import os
import sys
import time
import torch

torch.manual_seed(0)
torch.set_num_threads(1)

REWARD = [0.0, 0.2, -0.5, 0.0, 0.5, 1.0]   # paid on landing; index = square
LAST = 5
MOVES = ["step", "jump"]          # action 0 moves 1 square, action 1 moves 2
GAMMA, LAM = 0.9, 0.8
T_MAX = 5                                   # the longest game is five moves


def move(square, action):
    nxt = min(square + 1 + action, LAST)
    return nxt, REWARD[nxt], nxt == LAST


def section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum()


# ---------------------------------------------------------------------------
section("1. The environment")
print("square :", "  ".join(f"{s:>5d}" for s in range(6)))
print("reward :", "  ".join(f"{r:>+5.1f}" for r in REWARD),
      "(square 0 = start, square 5 = end)")
print("moves  : step = +1 square, jump = +2 squares; "
      "a move that reaches or passes 5 stops on 5")
print(f"gamma = {GAMMA}, lambda = {LAM}")

# ---------------------------------------------------------------------------
section("2. One episode: rewards along the way, and the return")
episode_moves = [0, 1, 0, 0]               # step, jump, step, step
sq, squares, rewards = 0, [0], []
for a in episode_moves:
    sq, r, done = move(sq, a)
    squares.append(sq)
    rewards.append(r)
print("moves   :", [MOVES[a] for a in episode_moves])
print("squares :", squares)
print("rewards :", rewards, " total (undiscounted) =",
      round(sum(rewards), 4))


def returns_of(rewards, gamma):
    # G_t = r_t + gamma * G_{t+1}, with G = 0 after the last move
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return out[::-1]


for g in (1.0, GAMMA):
    G = returns_of(rewards, g)
    print(f"returns G_t with gamma = {g}: ", [round(x, 4) for x in G])
G0_terms = [f"{GAMMA ** t:.3f} x {r:+.1f}" for t, r in enumerate(rewards)]
print("G_0 with gamma = 0.9 term by term:", " + ".join(G0_terms), "=",
      round(returns_of(rewards, GAMMA)[0], 4))

print()
print("Does the discount change the best move? "
      "From square 3 (ours, exact arithmetic):")
for g in (0.9, 0.4):
    # step to 4 (+0.5), then any move to 5 (+1)
    step_val = REWARD[4] + g * REWARD[5]
    jump_val = REWARD[5]            # jump straight to 5 (+1), game over
    best = "step" if step_val > jump_val else "jump"
    print(f"  gamma = {g}: step = 0.5 + {g} x 1.0 = {step_val:.2f}; "
          f"jump = {jump_val:.2f} -> {best}")


# ---------------------------------------------------------------------------
section("3. The value of a square for the starting policy "
        "(50/50 step or jump), gamma = 0.9")


def exact_values(p_step, gamma, verbose=False):
    # V(s) = sum over moves of pi(a|s) * (r + gamma * V(next));
    # V(5) = 0 (the game is over)
    V = [0.0] * 6
    for s in range(LAST - 1, -1, -1):
        v, parts = 0.0, []
        for a in (0, 1):
            nxt, r, done = move(s, a)
            pa = p_step[s] if a == 0 else 1.0 - p_step[s]
            vn = 0.0 if done else V[nxt]
            v += pa * (r + gamma * vn)
            parts.append(f"{pa:.1f} x ({r:+.1f} + {gamma} x {vn:.4f})")
        V[s] = v
        if verbose:
            print(f"  V({s}) = " + " + ".join(parts) + f" = {v:.4f}")
    return V


print("Calculated exactly, working backwards from the end (V(5) = 0):")
V_uniform = exact_values([0.5] * 6, GAMMA, verbose=True)
print("V (exact):", [round(v, 4) for v in V_uniform])

print()
print("TD error (one-step surprise) "
      "delta = r + gamma x V(next) - V(here), V(end) = 0")
for s in (3, 0):
    ds = []
    for a in (0, 1):
        nxt, r, done = move(s, a)
        d = r + GAMMA * (0.0 if done else V_uniform[nxt]) - V_uniform[s]
        ds.append(d)
        print(f"  square {s}, {MOVES[a]:>4s}: {r:+.1f} + 0.9 x "
              f"{0.0 if done else V_uniform[nxt]:.4f} - "
              f"{V_uniform[s]:.4f} = {d:+.4f}")
    print(f"  square {s}: average over the two moves (50/50) = "
          f"{0.5 * ds[0] + 0.5 * ds[1]:+.4f}")


def gae(rewards, values, gamma, lam):     # pads: reward 0, value 0
    # The helper of Part 2's PPO loop, verbatim apart from zeros_like.
    # Complete episodes only: the value after the last move is 0 (a real
    # end, not a cutoff); pads come only after the end.
    #   delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
    #   A_t     = delta_t + gamma * lam * A_{t+1}
    adv, last, next_v = torch.zeros_like(values), 0, 0  # value after end = 0
    for t in reversed(range(values.shape[-1])):
        delta = rewards[..., t] + gamma * next_v - values[..., t]
        last = delta + gamma * lam * last
        adv[..., t] = last
        next_v = values[..., t]
    return adv


print()
print("The episode step, jump, step, step "
      "with the exact values of the starting policy:")
ep_vals = torch.tensor([[V_uniform[s] for s in squares[:-1]]],
                       dtype=torch.float64)
ep_rew = torch.tensor([rewards], dtype=torch.float64)
ep_mask = torch.ones(1, 4, dtype=torch.float64)
deltas = []
for t in range(4):
    nv = 0.0 if t == 3 else V_uniform[squares[t + 1]]
    deltas.append(rewards[t] + GAMMA * nv - V_uniform[squares[t]])
    print(f"  delta_{t} = {rewards[t]:+.1f} + 0.9 x {nv:.4f} - "
          f"{V_uniform[squares[t]]:.4f} = {deltas[-1]:+.4f}")
print("  values V(s_t) :", [round(v, 4) for v in ep_vals[0].tolist()])
print("  deltas        :", [round(d, 4) for d in deltas])
print("  discounted sum of all deltas: "
      + " + ".join(f"{GAMMA ** t:.3f} x {d:.4f}"
                   for t, d in enumerate(deltas))
      + f" = {sum(GAMMA ** t * d for t, d in enumerate(deltas)):.4f}")
for lam in (0.0, LAM, 1.0):
    A = gae(ep_rew, ep_vals, GAMMA, lam)
    Y = A + ep_vals                          # targets = adv + values
    print(f"  lambda = {lam}: advantages =",
          [round(x, 4) for x in A[0].tolist()],
          " targets (A + V) =", [round(x, 4) for x in Y[0].tolist()])
G = returns_of(rewards, GAMMA)
print("  check lambda = 1: G_t - V(s_t) =",
      [round(G[t] - V_uniform[squares[t]], 4) for t in range(4)])

print()
print("A rollout cut off before the game ends "
      "(truncation, not termination):")
# Keep only the first two moves (step to 1, jump to 3); the game is still
# running on square 3. The return of move 0 cannot be completed, so the
# critic's value of square 3 stands in.
cut = 0.2 + GAMMA * 0.0 + GAMMA ** 2 * V_uniform[3]
print(f"  moves 0-1 only, cut on square 3: 0.2 + 0.9 x 0 + 0.81 x V(3) = "
      f"0.2 + 0.81 x {V_uniform[3]:.4f} = {cut:.4f}")
print(f"  (the full game's return from move 0 is {G[0]:.4f}; "
      f"at a real end the boundary value is 0)")

# ---------------------------------------------------------------------------
section("4. The blend lambda: noise against bias (starting policy)")


def play_batch(p_step_fn, n, gen):
    # Plays n games from square 0. Returns prompts [n] (start squares),
    # answers [n, T] (moves), rewards [n, T], mask [n, T] (1 on real
    # moves, 0 on padding after the game ends).
    P = torch.zeros(n, dtype=torch.long)
    A = torch.zeros(n, T_MAX, dtype=torch.long)
    R = torch.zeros(n, T_MAX)
    M = torch.zeros(n, T_MAX)
    for i in range(n):
        s = int(P[i])
        for t in range(T_MAX):
            p = p_step_fn(s)
            a = 0 if torch.rand(1, generator=gen).item() < p else 1
            nxt, r, done = move(s, a)
            A[i, t], R[i, t], M[i, t] = a, r, 1.0
            s = nxt
            if done:
                break
    return P, A, R, M


def positions(prompts, answers, mask):
    # The square before each move, found by replaying the moves from the
    # start square.
    S = torch.zeros_like(answers)
    for i in range(answers.shape[0]):
        s = int(prompts[i])
        for t in range(answers.shape[1]):
            S[i, t] = s
            if mask[i, t] > 0:
                s = move(s, int(answers[i, t]))[0]
    return S


gen = torch.Generator().manual_seed(1)
P, A, R, M = play_batch(lambda s: 0.5, 20000, gen)
S = positions(P, A, M)
V_exact = torch.tensor(V_uniform)
V_zero = torch.zeros(6)
n_step = int((A[:, 0] == 0).sum())
n_jump = int((A[:, 0] == 1).sum())
print(f"20000 games sampled; {n_step} began with step, "
      f"{n_jump} with jump.")
print("Advantage estimates of the FIRST move (square 0); "
      "true advantage: step +0.1736, jump -0.1736")
print("spread = standard deviation over the games with that first move")
for name, Vt in (("exact critic", V_exact),
                 ("critic that knows nothing (V = 0)", V_zero)):
    vals = Vt[S] * M
    print(f"  {name}:")
    for lam in (0.0, LAM, 1.0):
        adv = gae(R, vals, GAMMA, lam)
        a0 = adv[:, 0]
        st, jp = a0[A[:, 0] == 0], a0[A[:, 0] == 1]
        print(f"    lambda = {lam}: step mean {st.mean().item():+.4f} "
              f"(std {st.std().item():.4f}),"
              f" jump mean {jp.mean().item():+.4f} "
              f"(std {jp.std().item():.4f})")


def all_games(square, prob, sqs, rws):
    # Every complete game from `square` under the 50/50 policy:
    # (probability, squares, rewards).
    for a in (0, 1):
        nxt, r, done = move(square, a)
        if done:
            yield prob * 0.5, sqs + [square], rws + [r]
        else:
            yield from all_games(nxt, prob * 0.5, sqs + [square],
                                 rws + [r])


def exact_first_move_stats(first, Vt, lam):
    # Exact mean and standard deviation of the first move's GAE estimate,
    # over every game that starts with `first`, weighted by its
    # probability under the 50/50 policy.
    nxt, r0, _ = move(0, first)
    outs = []
    for prob, sqs, rws in all_games(nxt, 1.0, [0], [r0]):
        a_hat, nxt_v, nxt_a = 0.0, 0.0, 0.0
        for t in reversed(range(len(rws))):
            d = rws[t] + GAMMA * nxt_v - float(Vt[sqs[t]])
            a_hat = d + GAMMA * lam * nxt_a
            nxt_v, nxt_a = float(Vt[sqs[t]]), a_hat
        outs.append((prob, a_hat))
    mean = sum(p * x for p, x in outs)
    var = sum(p * (x - mean) ** 2 for p, x in outs)
    return mean, var ** 0.5


print("  exact (enumerating every game), exact critic, first move = step:")
for lam in (0.0, LAM, 1.0):
    m_, s_ = exact_first_move_stats(0, V_exact, lam)
    print(f"    lambda = {lam}: mean {m_:+.4f}, std {s_:.5f}")
print("  (std 0 at lambda 0 holds here because the game is deterministic "
      "and the first move is fixed)")

print()
print("Square 3 only (true advantage: step +0.2, jump -0.2), "
      "critic that knows nothing (V = 0):")
for lam in (0.0, 1.0):
    vals = V_zero[S] * M
    adv = gae(R, vals, GAMMA, lam)
    at3 = (S == 3) & (M > 0)
    st = adv[at3 & (A == 0)]
    jp = adv[at3 & (A == 1)]
    print(f"    lambda = {lam}: step mean {st.mean().item():+.4f}, "
          f"jump mean {jp.mean().item():+.4f}"
          f" -> looks better: {'step' if st.mean() > jp.mean() else 'jump'}")

# ---------------------------------------------------------------------------
section("5. PPO on the hop game")
# The game loop of this post (the section "The loop, one line at a time"),
# in the same order. Actor and critic are tables: one row per square
# (deliberately: a table does not share anything between squares, unlike
# a neural network). The actor's row holds two logits (step, jump); the
# critic's row holds one value.


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # starts at 50/50 everywhere
        self.logits = torch.nn.Parameter(torch.zeros(6, 2))

    def log_prob(self, prompts, answers, mask):                  # [N, T]
        S = positions(prompts, answers, mask)
        lp = torch.log_softmax(self.logits[S], dim=-1)
        return lp.gather(-1, answers[..., None])[..., 0]

    def p_step(self, s):
        return torch.softmax(self.logits[s], -1)[0].item()


class Critic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # knows nothing at the start
        self.v = torch.nn.Parameter(torch.zeros(6))

    def values(self, prompts, answers, mask):
        # value of the square BEFORE move t
        return self.v[positions(prompts, answers, mask)]


def split(n, parts, gen):
    # disjoint parts of the batch
    return torch.randperm(n, generator=gen).chunk(parts)


actor, critic = Actor(), Critic()
ACTOR_LR, CRITIC_LR = 0.02, 0.05
optimizer = torch.optim.Adam(actor.parameters(), lr=ACTOR_LR)
critic_optimizer = torch.optim.Adam(critic.parameters(), lr=CRITIC_LR)
N_GAMES, PASSES, PARTS, ROUNDS, CLIP = 32, 4, 4, 40, 0.2
print(f"games per round = {N_GAMES}; the critic loop and the actor loop "
      f"each make {PASSES} passes over")
print(f"{PARTS} disjoint mini-batches; rounds = {ROUNDS}; clip = {CLIP}; "
      f"actor lr = {ACTOR_LR}, critic lr = {CRITIC_LR};")
print("Adam; no entropy bonus, no advantage whitening, no reference model; "
      "losses averaged over real moves only")
print("best path = step, jump, step, "
      "then either move from square 4 (both land on square 5)")

print()
print("Before the first update, for the episode step, jump, step, step "
      "(critic = 0 everywhere):")
with torch.no_grad():
    w_p = torch.zeros(1, dtype=torch.long)
    w_a = torch.tensor([episode_moves])
    w_m = torch.ones(1, 4)
    w_val = critic.values(w_p, w_a, w_m)
    w_adv = gae(torch.tensor([rewards]), w_val, GAMMA, LAM)
    w_tgt = w_adv + w_val                    # targets = adv + values
print("  values     :", [round(x, 4) for x in w_val[0].tolist()])
print("  advantages :", [round(x, 6) for x in w_adv[0].tolist()],
      "(gamma 0.9, lambda 0.8; with V = 0, delta = reward)")
print("  targets Y  :", [round(x, 6) for x in w_tgt[0].tolist()],
      "(advantage + value; here equal to the advantages)")
print("  the episode's discounted return from move 0, for comparison: %.4f"
      % returns_of(rewards, GAMMA)[0])
y0 = w_tgt[0, 0].item()
print("  critic loss term on move 0: 0.5 x (V - Y)^2 = "
      "0.5 x (0 - %.6f)^2 = %.6f" % (y0, 0.5 * y0 ** 2))
print("  its gradient dL/dV = V - Y = %.6f "
      "(negative: gradient descent raises V)" % (0.0 - y0))
lp0 = actor.log_prob(w_p, w_a, w_m)[0, 0]
ratio0 = torch.exp(lp0 - lp0.detach())
pg0 = -torch.min(ratio0 * w_adv[0, 0],
                 torch.clamp(ratio0, 1 - CLIP, 1 + CLIP) * w_adv[0, 0])
pg0.backward()
g = actor.logits.grad[0].tolist()
actor.logits.grad = None
print("  actor term on move 0 (step from square 0, p = 0.5, ratio = 1): "
      "-ratio x A = %.6f" % pg0.item())
print("  d term / d log p = -ratio x A = %.6f" % (-w_adv[0, 0].item()))
print("  d term / d logit(step) = -A x (1 - p) = %.6f ; "
      "d term / d logit(jump) = +A x p = %.6f" % (g[0], g[1]))
print("  (single loss terms, before averaging over a mini-batch)")

play_gen = torch.Generator().manual_seed(2)
split_gen = torch.Generator().manual_seed(3)
t0 = time.time()
print()
print("row k = the policy after k update rounds "
      "(row 0: before any update; row 40: after the last, no update)")
print("score = total reward of a game, undiscounted; "
      "V = value, discounted with gamma 0.9")
print("flat share = share of actor move terms on the clip's flat branch "
      "(A > 0 and ratio > 1.2, or")
print("             A < 0 and ratio < 0.8), over all passes of that round; "
      "a count, not a measure of benefit")
print()
print("  row  sampled score  exact expected score  P(best path)  "
      "critic V(start)  exact V(start)  flat share  critic loss")
history = []
for it in range(ROUNDS + 1):
    with torch.no_grad():
        p = [actor.p_step(s) for s in range(6)]
        # exact, under the current policy
        p_best = p[0] * (1 - p[1]) * p[3]
        # expected total reward, exactly
        exp_score = exact_values(p, 1.0)[0]
        # what a perfect critic would say
        exact_v0 = exact_values(p, GAMMA)[0]
    # --- the game loop -----------------------------------------------------
    prompts, answers, rewards_b, mask = play_batch(       # sampler.generate
        actor.p_step, N_GAMES, play_gen)
    score = (rewards_b * mask).sum(1)
    with torch.no_grad():                                 # recorded once
        old_lp = actor.log_prob(prompts, answers, mask)           # [N, T]
        values = critic.values(prompts, answers, mask) * mask     # [N, T]
    rewards_b = rewards_b * mask                          # one per move
    adv = gae(rewards_b, values, GAMMA, LAM)              # [N, T], fixed
    targets = adv + values                                # critic's target
    flat, real, closs_sum, closs_n = 0.0, 0.0, 0.0, 0
    if it < ROUNDS:
        for _ in range(PASSES):                           # the critic
            for idx in split(N_GAMES, PARTS, split_gen):
                v = critic.values(prompts[idx], answers[idx], mask[idx])
                err = v - targets[idx]                    # value error
                critic_loss = masked_mean(0.5 * err ** 2,
                                          mask[idx])      # L_critic
                critic_loss.backward(); critic_optimizer.step()
                critic_optimizer.zero_grad()
                closs_sum += critic_loss.item(); closs_n += 1
        for _ in range(PASSES):                           # the actor
            for idx in split(N_GAMES, PARTS, split_gen):
                lp = actor.log_prob(prompts[idx], answers[idx], mask[idx])
                ratio = torch.exp(lp - old_lp[idx])
                a_ = adv[idx]
                pg = -torch.min(ratio * a_,
                                torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * a_)
                loss = masked_mean(pg, mask[idx])
                loss.backward(); optimizer.step(); optimizer.zero_grad()
                on_flat = (((a_ > 0) & (ratio > 1 + CLIP))
                           | ((a_ < 0) & (ratio < 1 - CLIP)))
                flat += (on_flat.float() * mask[idx]).sum().item()
                real += mask[idx].sum().item()
    # sampler.load_weights(actor): here the actor itself plays, so nothing
    # is copied
    # -----------------------------------------------------------------------
    row = (it, score.mean().item(), exp_score, p_best,
           values[:, 0].mean().item(), exact_v0,
           flat / real if real else float("nan"),
           closs_sum / closs_n if closs_n else float("nan"))
    history.append(row)
    print(f"  {row[0]:>3d}  {row[1]:>13.3f}  {row[2]:>20.3f}  "
          f"{row[3]:>12.3f}  {row[4]:>15.3f}  {row[5]:>14.3f}"
          f"  {row[6]:>10.3f}  {row[7]:>11.4f}")
elapsed = time.time() - t0
csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "hop_game_curve.csv")
with open(csv_path, "w") as f:
    f.write("row,sampled_score,exact_expected_score,p_best_path,"
            "critic_v_start,exact_v_start,flat_share,critic_loss\n")
    for row in history:
        f.write(",".join(f"{x:.4f}" if isinstance(x, float) else str(x)
                         for x in row) + "\n")

with torch.no_grad():
    p_final = [actor.p_step(s) for s in range(6)]
V_true_final = exact_values(p_final, GAMMA)
print()
print("After training:")
print("  P(step) per square 0..4    :", [round(x, 3) for x in p_final[:5]])
print("  critic V per square 0..4   :",
      [round(x, 3) for x in critic.v[:5].tolist()])
print("  exact V of final policy    :",
      [round(x, 3) for x in V_true_final[:5]])
print("  best path: step, jump, step, step; score 0.2 + 0 + 0.5 + 1.0 = 1.7; "
      "discounted return 1.334")
print("  on square 2 the better move is jump (to +0.5 on square 4):",
      f"step -> 0 + 0.9 x V(3), jump -> 0.5 + 0.9 x V(4), "
      f"with exact V of the final policy:"
      f" {0 + GAMMA * V_true_final[3]:.3f} vs "
      f"{0.5 + GAMMA * V_true_final[4]:.3f}")
p_rand_best = 0.5 * 0.5 * 0.5
print(f"  starting policy: P(best path) = 0.5^3 = {p_rand_best}; "
      f"expected score (exact) = "
      f"{round(exact_values([0.5] * 6, 1.0)[0], 5)}")
print(f"  games played in the {ROUNDS} update rounds: {ROUNDS * N_GAMES} "
      f"(plus {N_GAMES} in the final row)")
# machine-dependent, not captured
print(f"wall time of the training loop: {elapsed:.1f} s", file=sys.stderr)

# ---------------------------------------------------------------------------
section("6. What collapses for a language model: "
        "one reward at the end, gamma = lambda = 1")
# Illustrative critic values for a four-token answer (the first value 0.4
# is the one used in Part 2); the score 1 sits on the last token, every
# other token's reward is 0; no leash term.
r_lm = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
v_lm = torch.tensor([[0.4, 0.6, 0.8, 0.94]])
A_lm = gae(r_lm, v_lm, 1.0, 1.0)
Y_lm = A_lm + v_lm
print("rewards :", r_lm[0].tolist())
print("values  :", [round(x, 4) for x in v_lm[0].tolist()], "(illustrative)")
print("GAE(1,1):", [round(x, 4) for x in A_lm[0].tolist()],
      "(raw, before any whitening)")
print("score - value:", [round(1.0 - v, 4) for v in v_lm[0].tolist()])
print("targets (A + V):", [round(x, 4) for x in Y_lm[0].tolist()],
      "= the returns G_t here, because lambda = 1")

# ---------------------------------------------------------------------------
section("7. Tool output in the middle of an answer: the mask")
# Lines copied from verl's compute_gae_advantage_return (commit
# 3fdf2b5488, verl/trainer/ppo/core_algos.py), run on a toy row: 2
# generated tokens, 2 tool-output tokens (mask 0), 2 generated tokens; the
# score 1 on the last token, every other reward 0; gamma = lambda = 1.
# Values illustrative. verl would then whiten the advantages; not done
# here.
token_level_rewards = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
values = torch.tensor([[0.3, 0.4, 0.9, 0.9, 0.6, 0.8]])
response_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]])
gamma, lam = 1.0, 1.0
deltas_seen = {}
with torch.no_grad():
    nextvalues = 0
    lastgaelam = 0
    advantages_reversed = []
    gen_len = token_level_rewards.shape[-1]

    for t in reversed(range(gen_len)):
        delta = token_level_rewards[:, t] + gamma * nextvalues \
            - values[:, t]
        deltas_seen[t] = (delta.item(),
                          float(nextvalues)
                          if not torch.is_tensor(nextvalues)
                          else nextvalues.item())
        lastgaelam_ = delta + gamma * lam * lastgaelam

        # skip values and TD-error on observation tokens
        nextvalues = values[:, t] * response_mask[:, t] \
            + (1 - response_mask[:, t]) * nextvalues
        lastgaelam = lastgaelam_ * response_mask[:, t] \
            + (1 - response_mask[:, t]) * lastgaelam

        advantages_reversed.append(lastgaelam)
    advantages = torch.stack(advantages_reversed[::-1], dim=1)
print("tokens       : [gen, gen, tool, tool, gen, gen]")
print("rewards      :", token_level_rewards[0].tolist(),
      "; gamma = lambda = 1")
print("mask         :", response_mask[0].tolist())
print("values       :", [round(x, 4) for x in values[0].tolist()],
      "(illustrative; the tool-token values are ignored)")
for t in (5, 4, 1, 0):
    d, nv = deltas_seen[t]
    print(f"  token {t} (generated): delta = "
          f"{token_level_rewards[0, t].item():.0f} + {nv:.1f} - "
          f"{values[0, t].item():.1f} = {d:+.1f}")
print("advantages   :", [round(x, 4) for x in advantages[0].tolist()],
      "(raw, before whitening)")
print("used in loss :",
      [round(x, 4) for x in (advantages * response_mask)[0].tolist()])
print("token 1: delta = 0 + 0.6 - 0.4 = 0.2 (next value taken from token 4);"
      " A = 0.2 + A(token 4) = 0.2 + 0.4 = 0.6")
