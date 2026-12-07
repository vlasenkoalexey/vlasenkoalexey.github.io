---
title: "The RL Primer You'll Finally Understand, Part 3: GAE, from Games to Agents"
list_title: "The RL Primer, Part 3: GAE, from Games to Agents"
date: 2026-12-05 22:03:00 -0800
description: "How PPO judges each move: GAE, the generalized advantage estimator, explained from the intuition down on a six-square game, then followed to language models and to multi-turn agents that call tools: what the loss masks out (the tool's output), and where the rewards go."
categories: [Machine Learning, Reinforcement Learning]
tags: [rl-primer, pytorch, reinforcement-learning, ppo, gae, agents, verl, post-training]
math: true
image:
  path: /assets/images/rl-primer-3-from-games-to-agents/hero.png
  alt: "The RL Primer You'll Finally Understand, Part 3: GAE, from games to agents. The six-square hop game with the step from square 0 to square 1 marked as the move we judge and the critic's forecasts 0.7896, 0.848, 1.24, 1.2, 1.0 and 0 under the squares; that step judged by the real ending in two games, +0.54 and -0.31, and by one move's news, +0.17 in both; the trust dial, lambda = 0.8, between one move's news (0) and the real ending (1); and an agent's answer as four blocks, model text, tool output, model text, tool output. Tags: GAE, a dial between one move's news and the real ending; critic, forecasts every position; agents, tool output in context, out of the loss."
---

> **The series**
> 1. [GRPO and DeepSeek-R1](/2026/12/rl-primer-1-grpo-deepseek-r1/)
> 2. [PPO, RLHF, DPO](/2026/12/rl-primer-2-ppo-rlhf-dpo/)
> 3. GAE, from Games to Agents (this post)
> 4. [Training an Agent with RL: ReTool and DeepSWE](/2026/12/rl-primer-4-training-an-agent-with-rl/)
> 5. [Scaling the Loop](/2026/12/rl-primer-5-scaling-the-loop/)
> 6. [How a Reasoning Model Is Trained: DeepSeek-R1 and On-Policy Distillation](/2026/12/rl-primer-6-reasoning-model-end-to-end/)
> 
> Videos: [the RL Primer playlist](https://www.youtube.com/playlist?list=PLeIRgjzoRB9k). All parts: [posts tagged rl-primer](/tags/rl-primer/).
{: .prompt-info }

{% include embed/youtube.html id='fs20Kg6w3dc' %}

This post is about GAE, the generalized advantage estimator: how PPO judges each move. In Parts 1 and 2 every answer got one score, at the end, and two knobs, the discount $$\gamma$$ (gamma) and the blend $$\lambda$$ (lambda), were set to 1. Here we go back to where PPO came from, a game with a reward after every move, and turn both knobs back on. GAE is a dial between trusting what actually happened and trusting the critic's forecast. We build it from the intuition down, run its code on a six-square game, train PPO on that game (a few seconds on a CPU), and follow the same function to language models and to agents that call tools.

As in Parts 1 and 2, every formula comes first with its symbols named, and the code that computes it follows. Code labelled "ours" is written for this post; the game, its numbers and the run are ours too. The clips are cut from the video, with its pauses removed, and play at 1.5x speed (the one of the dial lambda at normal speed).

> **This part is dense on theory.** I went deep here because I wanted to understand the reasoning and the mechanics behind GAE myself, not just call the function. If the theory is not what you came for, read the short version below and skip to [GAE for a language model](#gae-for-a-language-model) and [Many turns, with tools](#many-turns-with-tools); the later parts of the series need nothing more from this one.
{: .prompt-tip }

**TLDR: GAE boils down to this function** (ours, the one the loops in this series call):

```python
def gae(rewards, values, gamma, lam):     # pads: reward 0, value 0
    adv, last, next_v = zeros_like(values), 0, 0  # value after end = 0
    for t in reversed(range(values.shape[-1])):
        delta = rewards[..., t] + gamma * next_v - values[..., t]
        last = delta + gamma * lam * last
        adv[..., t] = last
        next_v = values[..., t]
    return adv
```

It walks the episode backwards. `delta` is the news of one step: the reward plus the critic's next forecast, minus its forecast before the step. The advantage of a step is its own news plus the next step's advantage, shrunk by `gamma * lam`. With `lam = 0` only the step's own news counts; with `lam = 1` everything that actually happened afterwards counts. For a language model scored once at the end, with both set to 1, it gives the score minus the critic's value, $$A_t = S - V_t$$, which is what Part 2 used. The rest of this post is why those four lines are the right ones.

## What Parts 1 and 2 built

The ideas this post builds on, each with its formula and the section that introduced it. In the formulas, $$x$$ is the prompt, $$y_t$$ the answer's token at position $$t$$, $$y_{<t}$$ the tokens before it, $$T$$ the number of answer tokens, and $$\pi_\theta(y_t \mid x, y_{<t})$$ the probability that the model being trained, with weights $$\theta$$, gives that token; this model is the **policy**.

| Idea | Formula | Introduced in |
|---|---|---|
| The loop: the **sampler** writes answers, a **scorer** gives each a number, and the **actor**, the copy being trained, sends its new weights back to the sampler. | | [Part 1, the loop](/2026/12/rl-primer-1-grpo-deepseek-r1/#produce-get-judged-adjust-and-the-loop-in-four-lines) |
| The **advantage**: the score minus what the model usually gets on the prompt; in GRPO, the mean of a group of answers to it. The loss is fine-tuning on the model's own answer, weighted by its advantage. | $$A_i = S_i - \text{mean}$$, $$L = -A \, \frac{1}{T} \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$$ | [Part 1, the advantage](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage), [GRPO](/2026/12/rl-primer-1-grpo-deepseek-r1/#that-is-grpo) |
| The **ratio** compares a token's probability now with the one recorded before any update (`old_lp`); the **clipped** term goes flat past 1.2 for a positive advantage and below 0.8 for a negative one. The clip discourages large moves; it does not limit them. | $$\rho_t = \exp(\log \pi_\theta - \log \pi_{\text{old}})$$, $$L_t = -\min\big(\rho_t A,\ \text{clip}(\rho_t, 0.8, 1.2) A\big)$$ | [Part 1, the ratio and the clip](/2026/12/rl-primer-1-grpo-deepseek-r1/#several-updates-from-one-batch-the-ratio-and-the-clip) |
| The leash: each token's loss gains $$\beta \, k_t$$, with $$k_t$$ a sampled estimate of the KL to a frozen **reference** (a copy of the starting model) and $$\beta$$ its weight. | $$L_t + \beta \, k_t$$ | [Part 1, the leash](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-leash-a-frozen-reference) |
| The **critic**: a second network that predicts the score to expect from the answer so far; its value for token $$t$$ reads only the prompt and the tokens before $$t$$. With one score $$S$$ at the end and both knobs at 1: | $$A_t = S - V_t$$ | [Part 2, the critic](/2026/12/rl-primer-2-ppo-rlhf-dpo/#the-critic-in-the-simple-case), [one PPO iteration](/2026/12/rl-primer-2-ppo-rlhf-dpo/#one-ppo-iteration-with-numbers) |
| The **reward model**: a network trained on people's rankings that takes the rule's place as the scorer; PPO against it is the RLHF recipe. DPO trains on pairs against the frozen reference, with no sampling loop. | | [the reward model](/2026/12/rl-primer-2-ppo-rlhf-dpo/#the-reward-model-one-training-step), [RLHF](/2026/12/rl-primer-2-ppo-rlhf-dpo/#rlhf-the-ppo-step-with-a-reward-model), [DPO](/2026/12/rl-primer-2-ppo-rlhf-dpo/#dpo-the-loss-and-one-update) |

The scorer judges; the critic predicts. Part 2 ended with this PPO loop (ours, a sketch):

{% capture recap_loop %}{% highlight python linenos mark_lines="8 9 10 33 34 35 36 37 38 39 40" %}
answers = sampler.generate(prompts, n=1)  # [P, 1, T] 1 answer per prompt
mask = response_mask(answers)             # [P, 1, T] 1 = answer token, 0 = pad
scores = scorer(prompts, answers)         # [P, 1] 1 or 0
with no_grad():                           # recorded once, before any update
    old_lp = actor.log_prob(prompts, answers)      # [P, 1, T] answer tokens
    ref_lp = reference.log_prob(prompts, answers)  # [P, 1, T] frozen copy
    values = critic.values(prompts, answers) * mask  # [P, 1, T] 0 on pads
rewards = scores[..., None] * last_token(mask)  # [P, 1, T] score on last
adv = gae(rewards, values, gamma=1.0, lam=1.0)  # [P, 1, T]
returns = adv + values                    # [P, 1, T] the critic's target
# adv = masked_whiten(adv, mask)         # verl default; off in our numbers
for mini in split(prompts, answers, mask, returns, parts=4):  # critic
    v = critic.values(mini.prompts, mini.answers)    # [.., T] with grad
    err = v - mini.returns                           # [.., T] value error
    critic_loss = masked_mean(0.5 * err ** 2, mini.mask)  # L_critic
    critic_loss.backward(); critic_opt.step(); critic_opt.zero_grad()
for mini in split(prompts, answers, mask, adv, old_lp, ref_lp, parts=4):
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    ratio = exp(lp - mini.old_lp)                    # 1.0 at first update
    pg = -minimum(ratio * mini.adv, clip(ratio, 0.8, 1.2) * mini.adv)
    kl = kl_to_reference(lp, mini.ref_lp)            # per token
    loss = masked_mean(pg + beta * kl, mini.mask)    # beta = 0.001
    loss.backward(); optimizer.step(); optimizer.zero_grad()
sampler.load_weights(actor)               # the sampler gets the new weights

def masked_mean(x, mask):                 # mean over real answer tokens
    return (x * mask).sum() / mask.sum()

def kl_to_reference(lp, ref_lp):          # sampled KL estimate (k3)
    log_ref_over_actor = ref_lp - lp
    return exp(log_ref_over_actor) - log_ref_over_actor - 1

def gae(rewards, values, gamma, lam):     # pads: reward 0, value 0
    adv, last, next_v = zeros_like(values), 0, 0  # value after end = 0
    for t in reversed(range(values.shape[-1])):
        delta = rewards[..., t] + gamma * next_v - values[..., t]
        last = delta + gamma * lam * last
        adv[..., t] = last
        next_v = values[..., t]
    return adv
{% endhighlight %}{% endcapture %}
{{ recap_loop | replace: '<figure class="highlight"><pre><code class="language-python" data-lang="python">', '<div class="language-python highlighter-rouge" markdown="0"><div class="highlight"><code>' | replace: '</code></pre></figure>', '</code></div></div>' | replace: '<td class="gutter gl">', '<td class="rouge-gutter gl">' | replace: '<td class="code">', '<td class="rouge-code">' }}

`P` is the number of prompts, `T` the number of answer tokens (padded), and `mask` is 1 on real answer tokens; `last_token(mask)` puts the score on the last one. `split` cuts the batch into four mini-batches, and `masked_mean` averages over real tokens only. Two copies train: the critic in the first loop, toward `returns`, and the actor in the second, whose new weights the last line copies into the sampler. `masked_whiten`, verl's default, rescales the advantages over the batch; our numbers leave it off.

Three lines vary between methods, `rewards`, `adv` and `returns`, highlighted above together with the `gae` function that `adv` calls: they decide what the critic's forecast `values` (PPO's `expected` in [Part 1's table](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage)) is subtracted from, and what the critic is trained toward. This post explains the arguments `gamma` and `lam` that Part 2 set to 1, and why `returns` gets a new name.

## A game, in words you already know

PPO was published in 2017 and tested on 7 simulated robot tasks and 49 Atari games; the paper has no language task. In a game, an agent looks at the position and picks a move, and the game answers with the next position and a reward. A reward can follow every move. One play from start to finish is an **episode**. In the words of Parts 1 and 2:

| In a game | For a language model |
|---|---|
| the policy, which picks the moves | the model being trained (the actor) |
| a move | a token |
| a position (Part 1 called it the state) | the prompt plus the answer so far |
| an episode | one answer |
| a reward after any move | one score, on the last token |

In our game the position is just the square; for a language model it is all the text so far. **A language model's answer is an episode like a game's, one token per move; in Parts 1 and 2 its score came after the last move.**

Our game, made up for this post: six squares, numbered 0 to 5, starting on square 0. Each move is a **step**, one square, or a **jump**, two. Landing on a square pays its reward; a move that reaches or passes square 5 stops there, pays 1, and ends the game.

| square | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| reward for landing here | start | +0.2 | -0.5 | 0 | +0.5 | +1.0, end |

In code (an excerpt of [`hop_game.py`](/assets/images/rl-primer-3-from-games-to-agents/hop_game.py), our script for this post):

```python
REWARD = [0.0, 0.2, -0.5, 0.0, 0.5, 1.0]   # paid on landing; index = square
LAST = 5
MOVES = ["step", "jump"]          # action 0 moves 1 square, action 1 moves 2

def move(square, action):
    nxt = min(square + 1 + action, LAST)
    return nxt, REWARD[nxt], nxt == LAST
```

`move` returns the next square, the reward for landing on it, and whether the game is over.

## One episode, every number

Play it once: step onto square 1 (+0.2), jump over square 2 and its -0.5 to square 3 (0), step to square 4 (+0.5), step to square 5 (+1.0, the end). We number the moves from 0, and $$r_t$$ is the reward for move $$t$$, so the rewards are 0.2, 0, 0.5 and 1.0, adding up to 1.7, the best this game allows. An answer from Part 1 has rewards too, one per token: 0, 0, 0, and the score on the last token.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-3-from-games-to-agents/episode-poster.png">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/episode.webm" type="video/webm">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/episode.mp4" type="video/mp4">
</video>

_The episode on the board, each reward dropping into its move's slot (slot t is move t, not square t), and an answer from Part 1 under it with its score on the last token._

Which move earned what? The last step collected the 1.0, but the jump avoided square 2. To judge a move, look at what comes after it.

## The return: rewards still to come

What comes after a move is its **return**: the rewards from this move to the end of the episode. With $$r_t$$ the reward for move $$t$$ (`rewards`) and $$T$$ the number of moves (here 4):

$$ G_t = r_t + r_{t+1} + \dots + r_{T-1} \qquad \text{or, backwards:} \qquad G_t = r_t + G_{t+1}, \quad G_T = 0 $$

Rewards before a move are not in its return: the move cannot change them. The game is played forward, move 0, 1, 2, 3, but the backward rule computes move 3 first, because each return needs the return of the move after it. In `G = r + G_next`, `r` is this move's own reward and `G_next` is the return of the **next** move, this move's future (ours):

```python
rewards = [0.2, 0.0, 0.5, 1.0]  # r_0 .. r_3, our episode
T = len(rewards)                # 4 moves
G = 0.0                         # G_T = 0: nothing after the last move
for t in reversed(range(T)):    # the loop runs backwards: t = 3, 2, 1, 0
    G_next = G                  # the return of the NEXT move, t + 1
    G = rewards[t] + G_next     # G_t = r_t + G_{t+1}
    print(f"move {t}: G_{t} = r_{t} + G_{t + 1} = "
          f"{rewards[t]} + {round(G_next, 4)} = {round(G, 4)}")
```

```text
move 3: G_3 = r_3 + G_4 = 1.0 + 0.0 = 1.0
move 2: G_2 = r_2 + G_3 = 0.5 + 1.0 = 1.5
move 1: G_1 = r_1 + G_2 = 0.0 + 1.5 = 1.5
move 0: G_0 = r_0 + G_1 = 0.2 + 1.5 = 1.7
```

Side by side, the two orders:

| game order (time) | loop order | `r`: this move's reward | `G_next`: the next move's return | `G`: this move's return |
|---|---|---|---|---|
| move 0 | 4th trip, the last | 0.2 | 1.5 | 1.7 |
| move 1 | 3rd trip | 0 | 1.5 | 1.5 |
| move 2 | 2nd trip | 0.5 | 1.0 | 1.5 |
| move 3 | 1st trip | 1.0 | 0, nothing after the last move | 1.0 |

With one score on the last token, every token's return is that score: the final score $$S$$ of Parts 1 and 2. (This post writes $$r_t$$ for the reward of move $$t$$, as the PPO and GAE papers do; Sutton and Barto write $$R_{t+1}$$.)

## The discount

Now the first knob, $$\gamma$$, the **discount**, a number between 0 and 1, usually close to 1. Gamma adds no reward of its own. It only shrinks **later** rewards: at $$\gamma = 0.9$$ a reward one move ahead counts 90%, two moves ahead 81%, three moves ahead 72.9%. This move's own reward always counts in full. It discounts the future, not the past: the rewards before a move are not in its return at all. $$\gamma = 0$$ keeps only the move's own reward; $$\gamma = 1$$ is the plain sum, the setting of Parts 1 and 2. With $$l$$ the number of moves ahead:

$$ G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots = \sum_{l=0}^{T-1-t} \gamma^l \, r_{t+l} \qquad \text{or, backwards:} \qquad G_t = r_t + \gamma \, G_{t+1}, \quad G_T = 0 $$

In code it is the loop above with two lines changed (ours):

```python
gamma = 0.9                     # the discount
# ... the loop above, with these two lines changed:
    G = rewards[t] + gamma * G_next          # G_t = r_t + gamma G_{t+1}
    print(f"move {t}: G_{t} = {rewards[t]} + {gamma} x "
          f"{round(G_next, 4)} = {round(G, 4)}")
```

```text
move 3: G_3 = 1.0 + 0.9 x 0.0 = 1.0
move 2: G_2 = 0.5 + 0.9 x 1.0 = 1.4
move 1: G_1 = 0.0 + 0.9 x 1.4 = 1.26
move 0: G_0 = 0.2 + 0.9 x 1.26 = 1.334
```

The formula has powers of $$\gamma$$ and the loop has none. Unroll the loop on our episode, innermost bracket first, and the powers appear:

$$ G_0 = 0.2 + 0.9 \times \big( 0 + 0.9 \times ( 0.5 + 0.9 \times 1.0 ) \big) = 0.2 + 0 + 0.405 + 0.729 = 1.334 $$

The 1.0 at the end sits inside three brackets, so it is multiplied by 0.9 three times: each trip through the loop multiplies everything after the current move by $$\gamma$$ once more. The same episode with and without the discount:

| move $$t$$ | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| reward $$r_t$$ | 0.2 | 0 | 0.5 | 1.0 |
| return $$G_t$$, $$\gamma = 1$$ | 1.7 | 1.5 | 1.5 | 1.0 |
| return $$G_t$$, $$\gamma = 0.9$$ | 1.334 | 1.26 | 1.4 | 1.0 |

Each discounted return is smaller, except the last move's, because nothing follows it. Toward the first move the returns mostly grow, not because of the discount but because an earlier move has more rewards ahead of it; with the discount one can even be smaller than the next, as 1.26 after 1.4. The discount pulls later rewards toward zero whatever their sign, so a later penalty hurts less too: square 2's -0.5, one move ahead, counts as $$0.9 \times (-0.5) = -0.45$$.

The discount can change which move is best. On square 3, a step pays 0.5 now and 1.0 one move later; a jump pays 1.0 now and ends the game. The step is worth $$0.5 + \gamma \times 1.0$$: 1.4 at $$\gamma = 0.9$$, so it beats the jump's 1.0, but only 0.9 at $$\gamma = 0.4$$, where the jump wins.

## Why discount at all

There are three different reasons.

1. **A finite sum.** In a task that never ends, the plain sum of rewards can grow without limit. With every reward between $$-r_{\max}$$ and $$r_{\max}$$ and $$\gamma < 1$$, the discounted sum is at most a geometric series: $$\lvert G_t \rvert \le r_{\max} / (1 - \gamma)$$.
2. **Less noise, at a price.** A reward many moves ahead carries the luck of every move in between. Discounting it can lower the **variance**, how much the estimate changes from one sample of games to the next, and adds **bias**, a systematic difference from the quantity you set out to estimate. The GAE paper uses $$\gamma$$ this way: its goal is the undiscounted sum.
3. **A discounted goal.** Sometimes the discounted sum is the goal itself, and a reward now is worth more than later, as on square 3.

PPO used $$\gamma = 0.99$$ on both its robot and its Atari tasks; our game uses 0.9. **A discount keeps endless sums finite, trades a little bias for less noise, or states a goal that prefers early rewards; which reason applies depends on the task.**

![Three cards under the discount dial at 0.9: a finite running sum when gamma is below 1; less variance for some bias, after the GAE paper; and square 3, where the step wins at gamma 0.9 and the jump at gamma 0.4.](/assets/images/rl-primer-3-from-games-to-agents/discount-reasons.png)

_The three reasons to discount: a finite sum, less variance for some bias, and a goal that prefers early rewards._

## The value of a position: the forecast

**The value of a position, $$V(s)$$, is the return to expect from it on average; it is the number PPO's critic is trained to predict, and from here on we call it the forecast.**

A return belongs to one episode; the next play from the same square may go differently, because the policy picks its moves at random. With $$s$$ a position (here, a square), $$\pi$$ the policy, and $$s_t$$ the position before move $$t$$:

$$ V(s) = \mathbb{E}_\pi\big[\, G_t \mid s_t = s \,\big] $$

$$\mathbb{E}_\pi[\dots \mid s_t = s]$$ is the average over games played with $$\pi$$ from $$s$$, and $$V$$ is `values` in the code. Here we can calculate it exactly; a real critic only approximates it. Take the starting policy, a step or a jump with probability one half each, and $$\gamma = 0.9$$. From square 4 both moves land on square 5 and pay 1.0, so $$V(4) = 1.0$$. From square 3 a step is worth $$0.5 + 0.9 \times V(4) = 1.4$$ and a jump $$1.0$$, so $$V(3) = 1.2$$. The same rule works backwards to the start: for a move $$a$$ from $$s$$ that lands on $$s'$$ with reward $$r(s, a)$$, with $$V = 0$$ after the end,

$$ V(s) = \sum_{a} \pi(a \mid s) \, \big( r(s, a) + \gamma \, V(s') \big) $$

In code, with `move` from the game section (ours): each square's forecast is the sum over its two moves of the probability, 0.5, times the reward plus $$\gamma$$ times the landing square's forecast.

```python
V = [0.0] * 6                  # V(5) = 0: the game is over
for s in (4, 3, 2, 1, 0):      # backwards from the end
    V[s] = sum(0.5 * (r + 0.9 * (0.0 if done else V[nxt]))  # pi(a|s) = 0.5
               for nxt, r, done in (move(s, 0), move(s, 1)))
print("V (exact):", [round(v, 4) for v in V])
```

```text
V (exact): [0.7896, 0.848, 1.24, 1.2, 1.0, 0.0]
```

These five forecasts, for squares 0 to 4, are the ones used for the rest of the post. A forecast belongs to a policy: change the policy and the forecasts change.

**How a real critic learns them.** A real task has far too many positions to calculate this way, so a learned model takes over: the **critic**, a position in, one number out. It learns by regression: in its simplest form, on every batch, alongside the policy, its forecast for each square is pushed toward what complete games from that square actually returned. (PPO as usually run uses a blended target instead, built from the same rewards and forecasts; [the loop section](#the-loop-one-line-at-a-time) shows it.) Its loss on one observed return $$G$$ from position $$s$$, and its gradient, are

$$ L_{\text{critic}} = \tfrac{1}{2} \big( V(s) - G \big)^2 \qquad \frac{\partial L_{\text{critic}}}{\partial V(s)} = V(s) - G $$

In code, a forecast for square 0 that starts at 0 and takes one gradient step per observed return (ours, continuing):

```python
import torch

gen = torch.Generator().manual_seed(0)

def play_return(square, gamma=0.9):
    # one game from `square` under the 50/50 policy; returns its G
    G, discount, done = 0.0, 1.0, False
    while not done:
        action = int(torch.rand(1, generator=gen).item() < 0.5)  # 1 = jump
        square, r, done = move(square, action)
        G += discount * r            # + gamma^l r_{t+l}
        discount *= gamma
    return G

v = torch.zeros((), requires_grad=True)   # the critic's forecast, square 0
opt = torch.optim.SGD([v], lr=0.002)
for _ in range(20000):
    G = play_return(0)                    # a return actually observed
    critic_loss = 0.5 * (v - G) ** 2      # L_critic = 1/2 (V(s) - G)^2
    critic_loss.backward()                # gradient: V(s) - G
    opt.step(); opt.zero_grad()           # pulls v toward G
print(f"learned forecast for square 0: {v.item():.4f}  (exact: 0.7896)")
```

```text
learned forecast for square 0: 0.8034  (exact: 0.7896)
```

Each step moves the forecast a little toward the return just observed; over many games it settles near their average, with some noise from the last games it saw. A square seen in few games can be forecast wrongly ([Going further](#a-wrong-forecast) shows what one wrong forecast does). For a language model, each forecast may read only the prompt and the tokens before its move.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-3-from-games-to-agents/values-critic-poster.png">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/values-critic.webm" type="video/webm">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/values-critic.mp4" type="video/mp4">
</video>

_The forecasts of the coin-flip policy at gamma 0.9, filled right to left from V(4) = 1.0 to V(0) = 0.7896; then the critic's loss pulling the forecast for square 0 toward the returns it observes, and the critic's input: a square in the game, the prompt plus the tokens before t for a language model._

<a id="the-generalized-advantage-estimator"></a>

## Why GAE, and a drive home

**Training needs one number per move, its advantage, but the critic only forecasts positions; GAE builds each move's advantage from the rewards and those forecasts, and a drive home shows how.**

A move's advantage says whether it turned out better or worse than expected; it weights that move in the policy's loss. The critic's forecast from square 0 is the same whichever move comes next, so on its own it cannot say whether the step from square 0 to square 1 was a good choice. With one score at the end, Part 2 used $$A_t = S - V_t$$. With a reward after every move there is a choice: wait for the real return, as in the return section, or lean on the critic's forecasts sooner; GAE, the estimator PPO uses, is a dial between the two. We take it in three steps: the intuition, on a drive home; the complete formula; and the training loop's own `gae` function, run line by line on the game.

The drive (the minutes are illustrative, ours): the route has four stretches, and on the first you take a turn, the move we judge. Before you start, your navigation app forecasts the whole trip at 30 minutes. After each stretch you have a new estimate of the total: the minutes you really drove so far, plus the app's new forecast for the rest.

| after | real minutes driven so far | + the app's forecast for the rest | = estimated total |
|---|---|---|---|
| nothing yet (before the turn) | 0 | 30 | 30 |
| stretch 1, the turn: 5 min | 5 | 22 | 27 |
| stretch 2: 10 min | 5 + 10 = 15 | 14 | 29 |
| stretch 3, a jam: 12 min | 15 + 12 = 27 | 6 | 33 |
| stretch 4: 6 min, home | 27 + 6 = 33 | 0 | 33 |

Every estimate of the trip is real minutes behind you plus a forecast for the road ahead. In the game, the rewards are the real part and the critic's forecasts play the app.

![The route in four stretches, stretch 1 driven (white) and the rest forecast (teal); under it the estimates, 30 before the turn and 5 + 22 = 27 after stretch 1, with a colour key: white real, teal forecast, magenta news, lime and red advantage.](/assets/images/rl-primer-3-from-games-to-agents/drive-estimate.png)

_Every estimate of the trip is the real minutes behind you, white, plus the app's forecast for the rest, teal._

## Two ways to judge the turn

**The turn can be judged by waiting until home, which is real but noisy, or by its own news right after its stretch, which is steadier but only as good as the forecast.**

- **Wait until home.** You arrive after 33 minutes, against the 30 forecast before the turn: judged 3 minutes lost, -3. This is the **Monte Carlo estimate**: Monte Carlo just means using what actually happened, played out to the end, instead of a forecast. It needs no forecast for the road ahead, but the arrival also carries every jam after the turn, like the one on stretch 3, so it is noisy.
- **The turn's own news.** Right after stretch 1, the estimated total dropped from 30 to 5 + 22 = 27: 3 minutes saved, +3. Judging the turn by that drop is the **temporal-difference (TD) estimate**. It comes at once and is usually steadier, because the later jams do not touch it, but it is only as good as the app's forecast of 22 for the rest.

![The route driven to home with a jam on stretch 3: the -3 of waiting until home (Monte Carlo: real, noisy) and the +3 of the turn's own news (TD: steadier, only as good as the forecast).](/assets/images/rl-primer-3-from-games-to-agents/two-ways.png)

_Two ways to judge the turn: wait until home, -3, or the turn's own news, +3._

## Every stretch has news: delta

**Every stretch has news, how much it dropped the estimated total; written with rewards and forecasts it is delta, and the news of all four stretches, added up, is the wait-until-home answer.**

Take stretch 2: the estimate goes from 27 to 29, 2 minutes lost, news -2. The first 5 minutes are in both estimates and drop out, which leaves the forecast before the stretch against this stretch's own minutes plus the forecast after it: $$22 - (10 + 14) = -2$$. This news is called the **TD error**, written $$\delta$$ (delta). To write it with rewards, count minutes as negative: the reward of a stretch, $$r_t$$, is minus the minutes driven on it, and the forecast $$V(s_t)$$ is minus the minutes still to go from the position $$s_t$$ before it. Then the drop is the standard formula:

$$ {\color{#F23DC6} \delta_t} = r_t + \gamma \, V(s_{t+1}) - V(s_t) $$

It has two sources: the reward, which the road or the game pays, and two forecasts, the one after the stretch and the one before it. On the drive $$\gamma = 1$$, a minute counting the same whenever you drive it: for stretch 2, $$-10 + (-14) - (-22) = -2$$. The four stretches bring +3, -2, -4 (the jam) and 0.

![Each stretch's news as the gap between neighbouring estimates, +3, -2, -4 and 0, and the card "what the news is": delta_t = r_t + gamma V(s_t+1) - V(s_t), with r the reward (minus the minutes driven), V the forecast (minus the minutes still to go) and gamma 1.](/assets/images/rl-primer-3-from-games-to-agents/news-delta.png)

_What the news is: 22 - (10 + 14) = -2 for stretch 2, or, with minutes counted as negative rewards and forecasts, delta_t = r_t + gamma V(s_t+1) - V(s_t)._

Now add up the news of all four stretches: $$+3 - 2 - 4 + 0 = -3$$. Every estimate in the middle (27, 29, 33) is the "after" of one stretch and the "before" of the next, so it is added once and taken back once. What is left is the first estimate against the arrival, 30 against 33: the wait-until-home answer. In code (ours, self-contained):

```python
driven = [5, 10, 12, 6]        # real minutes driven on stretches 1..4
to_go = [30, 22, 14, 6, 0]     # the app's forecast of the rest; 0 at home
r = [-m for m in driven]       # reward: minus the minutes driven
V = [-m for m in to_go]        # forecast: minus the minutes still to go
gamma = 1                      # a minute is a minute: no discount
delta = [r[t] + gamma * V[t + 1] - V[t] for t in range(4)]   # the news
print("news of each stretch:", delta)
print("added up:", sum(delta), " wait until home:", to_go[0] - sum(driven))
```

```text
news of each stretch: [3, -2, -4, 0]
added up: -3  wait until home: -3
```

## The dial lambda

**GAE blends the two ways with a dial, lambda: the advantage is the turn's own news plus the later news, fading by gamma times lambda per stretch, so near news is trusted more than far news.**

The blend is set by a dial, $$\lambda$$ (lambda, `lam` in the code), between 0 and 1: the second knob that Parts 1 and 2 set to 1. Build the turn's advantage from the news one stretch at a time:

$$ \begin{aligned} A_t &= {\color{#F23DC6} \delta_t} && \text{one delta: stretch 1, the turn} \\ &+ (\gamma \lambda) \, {\color{#F66FD5} \delta_{t+1}} && \text{two deltas: stretch 2 joins} \\ &+ (\gamma \lambda)^2 \, {\color{#F99DE3} \delta_{t+2}} && \text{three deltas: stretch 3 joins} \\ &+ \dots && \text{and so on to the end} \end{aligned} $$

On the drive $$\gamma = 1$$; with the dial at $$\lambda = 1/2$$ the factors are 1, 1/2, 1/4 and 1/8, and the turn's advantage is $$3 - 2/2 - 4/4 + 0/8 = +1$$. The two ways are the two ends of the dial: at $$\lambda = 0$$ only the turn's own news is left, +3 (TD); at $$\lambda = 1$$, with $$\gamma = 1$$, nothing fades and the sum is all the news, -3 (Monte Carlo). In code, with `delta` and `gamma` from the last snippet (ours, continuing):

```python
for lam in (0, 0.5, 1):        # the dial; gamma = 1 on the drive
    A = sum((gamma * lam) ** l * delta[l] for l in range(4))  # the fading sum
    print(f"lambda = {lam}: advantage of the turn {A:+.0f}")
```

```text
lambda = 0: advantage of the turn +3
lambda = 0.5: advantage of the turn +1
lambda = 1: advantage of the turn -3
```

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-3-from-games-to-agents/dial-steps-poster.png">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/dial-steps.webm" type="video/webm">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/dial-steps.mp4" type="video/mp4">
</video>

_The advantage built one delta at a time at gamma 1 and lambda 1/2: +3, then -1 (x 1/2), then -1 (x 1/4), then 0 (x 1/8), so +1; each delta keeps its stretch's colour._

**Why fade at all?** The news of a far stretch is mostly about what happened later, not about this turn: the jam on stretch 3 has nothing to do with it. Fading it usually lowers the noise, but leans more on the forecasts in between. **And why not stop at zero?** The forecast right after the turn may be wrong, and later news can correct it.

Gamma and lambda do different jobs. $$\gamma$$ says how much a later reward is worth at all: it sets the sum being estimated, whether that discounted sum is the goal itself or, as in the GAE paper, a less noisy stand-in for the undiscounted one. $$\lambda$$ says how much to trust what happened over the forecast: it is part of the estimate. The PPO paper used $$\lambda = 0.95$$; the language-model setup of Part 2 uses 1.

## The formula, complete

**GAE is three lines: what the news is, where it is used, and how it is computed backwards, starting from zero after the last move.**

That was the intuition; here is the whole formula, in the notation of the GAE paper. A game has $$T$$ moves, numbered 0 to $$T - 1$$; a move plays the part of a stretch, its reward is the real part, and the critic's forecasts play the app.

> **(1) What the news is.** A move's news is its reward, plus the discounted forecast after the move, minus the forecast before it:
>
> $$ {\color{#F23DC6} \delta_t} = r_t + \gamma \, V(s_{t+1}) - V(s_t) $$
>
> **(2) Where the news is used.** A move's advantage is its own news plus the news of every later move, fading by $$\gamma \lambda$$ per move:
>
> $$ A_t = \sum_{k=0}^{T-t-1} (\gamma \lambda)^k \, {\color{#F23DC6} \delta_{t+k}} $$
>
> **(3) How it is computed.** Backwards, from the last move to the first: a move's own news plus $$\gamma \lambda$$ times the next move's advantage, with nothing left after the last move:
>
> $$ A_t = {\color{#F23DC6} \delta_t} + \gamma \lambda \, A_{t+1} \qquad A_T = 0, \quad V(s_T) = 0 $$
{: .prompt-tip }

Lines (2) and (3) are the same sum. Unroll line (3) and each trip adds the next move's news with one more factor of $$\gamma \lambda$$; what is left at the end, $$(\gamma \lambda)^{T-t} A_T$$, is 0:

$$ \begin{aligned} A_t &= \delta_t + \gamma \lambda \, A_{t+1} = \delta_t + (\gamma \lambda) \, \delta_{t+1} + (\gamma \lambda)^2 A_{t+2} \\ &= \dots = \sum_{k=0}^{T-t-1} (\gamma \lambda)^k \, \delta_{t+k} + (\gamma \lambda)^{T-t} A_T \end{aligned} $$

Every symbol, and the variable that holds it in the `gae` function below:

| symbol | meaning | in the function |
|---|---|---|
| $$r_t$$ | the reward of move $$t$$, from the game | `rewards[..., t]` |
| $$V(s_t)$$ | the critic's forecast from the position before move $$t$$ | `values[..., t]` |
| $$V(s_{t+1})$$ | the forecast from the position after move $$t$$; 0 after the last move | `next_v` |
| $$\delta_t$$ (delta) | the news of move $$t$$, the TD error | `delta` |
| $$\gamma$$ (gamma), $$\lambda$$ (lambda) | the discount, the dial | `gamma`, `lam` |
| $$A_t$$ | the advantage of move $$t$$ | `adv[..., t]`; $$A_{t+1}$$, the next move's, is `last` |
| $$T$$ | the number of moves, 4 in our game | `values.shape[-1]` |
| $$k$$ | moves ahead of move $$t$$ | none: the function never forms the sum |

The dial's two ends, in the same notation:

- **$$\lambda = 0$$:** every term of line (2) after the first is 0, and $$A_t = \delta_t$$, the move's own news: the TD estimate.
- **$$\lambda = 1$$, for a game played to its end:** write out the news and each forecast in the middle is added by one move's news and taken back by the next one's; with $$V(s_T) = 0$$ only the rewards and the first forecast are left, $$A_t = \sum_{k=0}^{T-t-1} \gamma^k \, r_{t+k} - V(s_t)$$: the discounted return minus the forecast before the move, the Monte Carlo estimate.

![The card "GAE, complete" with its three lines, the two special cases (lambda = 0: TD; lambda = 1: Monte Carlo, a game played to its end), and a legend tying each symbol to its variable in the gae function.](/assets/images/rl-primer-3-from-games-to-agents/gae-formula.png)

_GAE, complete: what the news is, where it is used, the backward line that computes it, and the two special cases._

## The function

**The training loop's `gae` helper is line (3) run backwards over the moves, with line (1) computed inside the loop; line (2) is never written out.**

The game loop below calls it as `adv = gae(rewards, values, gamma=0.9, lam=0.8)`. Here is the function, the helper of the loop listings:

```python
def gae(rewards, values, gamma, lam):     # pads: reward 0, value 0
    adv, last, next_v = zeros_like(values), 0, 0  # value after end = 0
    for t in reversed(range(values.shape[-1])):
        delta = rewards[..., t] + gamma * next_v - values[..., t]
        last = delta + gamma * lam * last
        adv[..., t] = last
        next_v = values[..., t]
    return adv
```

Line by line:

- **`def gae(rewards, values, gamma, lam):`** `rewards[..., t]` is $$r_t$$ and `values[..., t]` is $$V(s_t)$$; in the loop both are `[P, 1, T]`, one entry per move of every game in the batch, and the `...` picks move `t` of every game at once. Games shorter than `T` are padded after their end with reward 0 and value 0, and the pads add nothing.
- **`adv, last, next_v = zeros_like(values), 0, 0`.** Room for one advantage per move, and the starting values of line (3): `last` is $$A_T = 0$$ and `next_v` is $$V(s_T) = 0$$, because after the last move nothing is left. That assumes a complete game; for a game cut off before its end, `next_v` would start from the critic's forecast of the last position.
- **`for t in reversed(range(values.shape[-1])):`** `t` runs $$T - 1, \dots, 0$$: backwards, because line (3) needs the next move's advantage first.
- **`delta = ...`.** Line (1): the reward, plus $$\gamma$$ times the forecast after the move, minus the forecast before it.
- **`last = delta + gamma * lam * last`.** Line (3). The `last` on the right is $$A_{t+1}$$, computed on the previous trip; the `last` on the left is $$A_t$$.
- **`adv[..., t] = last`.** Stores $$A_t$$ in the slot of move `t`.
- **`next_v = values[..., t]`.** The forecast before move `t` is the forecast after move `t - 1`, the move the next trip handles.

The loop's next line, `targets = adv + values`, adds the forecast back: $$Y_t = A_t + V(s_t)$$, an estimate of the return from move $$t$$, and the critic's training target. At $$\lambda = 1$$, for a game played to its end, it is exactly the discounted return.

## The function, on the game

**Run on our episode, the function fills the advantages from the last move to the first and gives the first step 0.44432, the number line (2) gives.**

The inputs are our episode, the path 0-1-3-4-5: the rewards 0.2, 0, 0.5 and 1.0, and as `values` the exact forecasts of [the forecast section](#the-value-of-a-position-the-forecast) for the squares the moves start from, 0, 1, 3 and 4: 0.7896, 0.848, 1.2 and 1.0. The dials are $$\gamma = 0.9$$ and $$\lambda = 0.8$$, so $$\gamma \lambda = 0.72$$. The snippet runs the function's body on the game with a print after each backward trip, then makes the training loop's call (ours; paste the `gae` function above first):

```python
import torch
from torch import zeros_like

# the game, path 0-1-3-4-5: one reward per move, and the forecast of the
# square each move starts from (squares 0, 1, 3, 4)
rewards = torch.tensor([0.2, 0.0, 0.5, 1.0])
values = torch.tensor([0.7896, 0.848, 1.2, 1.0])
gamma, lam = 0.9, 0.8

# the body of gae, line for line, with one print per backward iteration
adv, last, next_v = zeros_like(values), 0, 0
for t in reversed(range(values.shape[-1])):
    delta = rewards[..., t] + gamma * next_v - values[..., t]
    last = delta + gamma * lam * last
    adv[..., t] = last
    next_v = values[..., t]
    print(f"t = {t}: delta {delta:.4f}  last {last:.5f}  "
          f"adv {[round(a, 5) for a in adv.tolist()]}")

adv = gae(rewards, values, gamma=0.9, lam=0.8)   # the training loop's call
targets = adv + values                           # the critic's target
print("adv    ", [round(a, 5) for a in adv.tolist()])
print("targets", [round(y, 5) for y in targets.tolist()])
```

```text
t = 3: delta 0.0000  last 0.00000  adv [0.0, 0.0, 0.0, 0.0]
t = 2: delta 0.2000  last 0.20000  adv [0.0, 0.0, 0.2, 0.0]
t = 1: delta 0.2320  last 0.37600  adv [0.0, 0.376, 0.2, 0.0]
t = 0: delta 0.1736  last 0.44432  adv [0.44432, 0.376, 0.2, 0.0]
adv     [0.44432, 0.376, 0.2, 0.0]
targets [1.23392, 1.224, 1.4, 1.0]
```

Line by line:

- **`t = 3`**, the last step: line (1) with `next_v` still at $$V(s_T) = 0$$ gives $$1.0 + 0.9 \times 0 - 1.0 = 0$$, because the final reward is exactly what the critic forecast from square 4; line (3) with `last` at $$A_T = 0$$ keeps it 0.
- **`t = 2`**: line (1), $$0.5 + 0.9 \times 1.0 - 1.2 = 0.2$$; line (3) adds $$0.72 \times 0$$, so the advantage is 0.2.
- **`t = 1`**, the jump: no reward but a rising forecast, $$0 + 0.9 \times 1.2 - 0.848 = 0.232$$; line (3) carries the advantage just computed: $$0.232 + 0.72 \times 0.2 = 0.376$$.
- **`t = 0`**, the first step: $$0.2 + 0.9 \times 0.848 - 0.7896 = 0.1736$$; then $$0.1736 + 0.72 \times 0.376 = 0.44432$$.
- **`targets`** is $$Y_t = A_t + V(s_t)$$: for the first move $$0.44432 + 0.7896 = 1.23392$$, an estimate of its return that leans partly on the critic (the episode's real discounted return from move 0 is 1.334).

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-3-from-games-to-agents/gae-loop-poster.png">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/gae-loop.webm" type="video/webm">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/gae-loop.mp4" type="video/mp4">
</video>

_The `gae` function run on the game, one backward trip at a time: rewards and forecasts fly into the call, each executed line is lit with its values, and the carried `last` moves one column left per trip._

The result, adv[0] = 0.44432, is the number line (2) gives from the four printed deltas:

$$ A_0 = 0.1736 + 0.72 \times 0.232 + 0.72^2 \times 0.2 + 0.72^3 \times 0 = 0.44432 $$

**One backward loop: each move's news, plus the next move's advantage, shrunk by gamma times lambda. That is GAE.**

## What a critic buys, and what it costs

**A critic buys generalization, less noise and learning before the end; it costs a second model, whose errors bias any advantage that leans on its forecasts.**

- **It can generalize.** A neural critic that learns about one position shifts its forecasts for similar positions, even ones it has not seen. Our toy run below uses tables, one number per square, which deliberately cannot.
- **It can lower noise**, by standing in for the luck of later moves. At $$\lambda = 0$$ the first step's advantage is its own news, 0.1736, whatever happens after it; at $$\lambda = 1$$ it swings with the rest of the game ([Going further](#the-dials-two-ends-on-two-games) runs it on two games).
- **It lets you learn before an episode ends.** PPO can collect a fixed number of steps per actor, $$T$$, "much less than the episode length", and update before the episode ends. At a real end the forecast after the last move is 0; at a cutoff, the critic's forecast of the last position stands in for the rest (PPO's equation 10). Cut our episode after move 1, on square 3, and move 0's return is completed with $$V(3)$$: $$0.2 + 0.9 \times 0 + 0.81 \times 1.2 = 1.172$$, against 1.334 for the full game. In `gae`, `next_v` would start from that forecast instead of 0. Using a learned estimate in place of the rewards still to come is called **bootstrapping**.

**The cost** is learning a forecaster: another model to train and run. When the advantage leans on its forecasts, their errors can bias the update. With complete episodes and $$\lambda = 1$$ only the forecast before the move remains, $$A_t = G_t - V(s_t)$$; fixed before the move is made, it changes the noise of the plain policy gradient, not its average. **And it is not the only way:** averaging several plays from the same position also gives the score to expect, like GRPO's group mean of eight answers to one prompt.

![What a critic buys: generalization (a neural critic shifts neighbours, our table does not), lower noise, and learning before the end (a rollout cut on square 3, completed with V(3) = 1.2 to 1.172); what it costs: bias when the advantage leans on its forecasts; and the critic-free alternative, the mean of eight plays.](/assets/images/rl-primer-3-from-games-to-agents/critic-costs.png)

_What a critic buys, what it costs, and the critic-free alternative._

## The loop, one line at a time

**For a game, only the three varying lines and the leash change: a reward per move, GAE with both knobs below 1, and a target that is no longer the return.**

The game loop is Part 2's PPO loop with these lines changed (ours, a sketch, for complete episodes); every other line is as above:

```python
rewards = env.rewards(prompts, answers) * mask  # [P, 1, T] one per move
adv = gae(rewards, values, gamma=0.9, lam=0.8)  # [P, 1, T]
targets = adv + values                    # [P, 1, T] the critic's target
for mini in split(prompts, answers, mask, targets, parts=4):  # critic
    ...
    err = v - mini.targets                           # [.., T] value error
    ...
for mini in split(prompts, answers, mask, adv, old_lp, parts=4):
    ...
    loss = masked_mean(pg, mini.mask)                # no leash in PPO
```

Removed: the `scores` line (there is no single score), the `ref_lp` line, the `kl` line and the `kl_to_reference` helper (no reference).

- **`sampler.generate`.** The sampler plays from each start square, the game's prompt; the answer is the list of moves of one play.
- **`rewards`. Changed.** The environment returns a reward for every move, not one score on the last token. The mask marks real moves, because games differ in length: a game that ends in four moves, padded to five, has mask 1 1 1 1 0, and the padding's reward becomes 0.
- **`values`.** The critic's forecast for every move, from the prompt and the moves before it: the forecast from the square before the move.
- **`adv`. Changed.** GAE with $$\gamma = 0.9$$ and $$\lambda = 0.8$$. It is not another learned model: plain code computes it from the recorded rewards and the critic's forecasts recorded before any update, and the result is held fixed while the two loops train on this batch.
- **`targets`. Renamed.** Part 2 called the critic's target `returns`, because with $$\lambda = 1$$ it is the return: $$A_t + V(s_t) = G_t - V(s_t) + V(s_t) = G_t$$. Below 1 it is a blended target, not the return, so here it gets its own name, $$Y_t$$:

$$ Y_t = A_t + V_{\text{old}}(s_t) \qquad L_{\text{critic}} = \frac{1}{N} \sum_{\text{real moves}} \tfrac{1}{2} \big( V_\phi(s_t) - Y_t \big)^2 $$

$$V_{\text{old}}$$ is the forecast recorded before the update (`values`), $$V_\phi$$ the critic being trained, with weights $$\phi$$ (`v`, recomputed with gradients for each mini-batch), and $$N$$ the number of real moves in the mini-batch, what `masked_mean` divides by. On our episode at $$\lambda = 0.8$$ the first target was 1.23392 (the function run above), not the return, 1.334; at $$\lambda = 0$$ it would be one real reward and then the critic's own forecast, $$r_t + \gamma V(s_{t+1})$$.

- **The two loops** are unchanged except for that rename and the leash: the original PPO objective has no term to a frozen reference (that leash comes from the language-model setups, InstructGPT among them; PPO's optional entropy bonus is left out of our run too). PPO optimizes on each batch for 10 epochs of mini-batch updates on its robot tasks and 3 on Atari; our run makes 4 passes per loop.
- **`sampler.load_weights(actor)`.** The last line still syncs the weights. In our runnable script the actor itself plays the games, so there is nothing to copy: 2 copies in memory (actor, critic), both trained.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-3-from-games-to-agents/game-loop-poster.png">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/game-loop.webm" type="video/webm">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/game-loop.mp4" type="video/mp4">
</video>

_Part 2's PPO loop becoming the game loop, one change at a time: rewards per move with a mask for shorter games, `gae` with gamma 0.9 and lambda 0.8, `returns` renamed `targets`, and the leash removed._

## The gradients, on the first update

Follow the first update on our episode, with a learned critic that starts at zero everywhere (not the exact forecasts). With zero forecasts each move's news is its reward, $$\delta_t = r_t$$, and the targets equal the advantages. The critic's gradient on one move is $$V - Y$$, as in [the critic's loss](#the-value-of-a-position-the-forecast). The actor's term on the unclipped branch is $$-\rho_t A_t$$, with $$\rho_t$$ the ratio; its derivative with respect to the log-probability is the term itself, and through the softmax over the two moves the logit of the move taken gets that times $$1 - \pi$$, the other's times $$-\pi$$. The first move was a step, taken with probability one half, at ratio 1 (ours, with the `gae` helper from above):

```python
rewards = torch.tensor([0.2, 0.0, 0.5, 1.0], dtype=torch.float64)
# the learned critic before its first update: 0 on every square
values = torch.zeros(4, dtype=torch.float64)
adv = gae(rewards, values, gamma=0.9, lam=0.8)
targets = adv + values
print("advantages", adv.numpy().round(6))
print("targets   ", targets.numpy().round(6))

# critic, move 0: its forecast for square 0, with gradient
v = torch.zeros((), dtype=torch.float64, requires_grad=True)
err = v - targets[0]                       # value error, V - Y
critic_loss = 0.5 * err ** 2               # L_critic on one move
critic_loss.backward()
print(f"critic: loss {critic_loss.item():.6f}  "
      f"dL/dV {v.grad.item():+.6f}")

# actor, move 0: the row of square 0, logits (step, jump), p = 0.5 each
logits = torch.zeros(2, dtype=torch.float64, requires_grad=True)
lp = torch.log_softmax(logits, -1)[0]      # log p(step), the move taken
old_lp = lp.detach()                       # recorded before the update
ratio = torch.exp(lp - old_lp)             # 1.0 at the first update
A = adv[0]
pg = -torch.minimum(ratio * A, torch.clip(ratio, 0.8, 1.2) * A)
g_lp, = torch.autograd.grad(pg, lp, retain_graph=True)
pg.backward()
print(f"actor: term {pg.item():+.6f}  d term / d log p {g_lp.item():+.6f}")
print(f"d term / d logit: step {logits.grad[0].item():+.6f}  "
      f"jump {logits.grad[1].item():+.6f}")
```

```text
advantages [0.832448 0.8784   1.22     1.      ]
targets    [0.832448 0.8784   1.22     1.      ]
critic: loss 0.346485  dL/dV -0.832448
actor: term -0.832448  d term / d log p -0.832448
d term / d logit: step -0.416224  jump +0.416224
```

The first target is 0.83, not the return of 1.334, because the blend leans on the critic's forecasts, still zero. The critic's gradient is negative, so a step of gradient descent raises the forecast for square 0; the step's logit gets $$-A_0 (1 - 0.5)$$ and the jump's $$+A_0 \times 0.5$$, so the step rises and the jump falls. These are single loss terms, before the averaging over a mini-batch.

## Training PPO on the hop game

Run it. The actor and the critic are tables, one row per square: the actor's row holds two logits (step, jump), the critic's row one forecast. Both start at zero, so the actor starts as the coin-flip policy. Settings: Adam, learning rates 0.02 (actor) and 0.05 (critic); clip 0.2; 32 games per round; each loop makes 4 passes over 4 disjoint mini-batches; 40 rounds; no entropy bonus, no whitening, no reference. The script is [`hop_game.py`](/assets/images/rl-primer-3-from-games-to-agents/hop_game.py) (ours, 590 lines, PyTorch on CPU, fixed seeds, about 6 seconds on one thread). It runs the game loop above with tables, and also prints the forecasts and the first update's numbers shown above.

The **score** of a game is its undiscounted total. Its expected value under the current policy, calculated exactly as in the forecast section with $$\gamma = 1$$, goes from 1.069 for the coin-flip policy to 1.694 after 40 rounds; the best possible is 1.7. The **best route** is step, jump, step, then either move from square 4; its chance under the coin-flip policy is $$0.5^3 = 0.125$$, and it rises to 0.990. Selected rows of the script's output (row $$k$$ is the policy after $$k$$ update rounds; the sampled score is the mean over that round's 32 games; the critic's forecast is the one recorded in that round before its update):

| row | sampled score | expected score (exact) | P(best route) | critic V(start) | exact V(start) |
|---|---|---|---|---|---|
| 0 | 1.053 | 1.069 | 0.125 | 0.000 | 0.790 |
| 2 | 1.297 | 1.254 | 0.289 | 0.819 | 0.960 |
| 10 | 1.637 | 1.620 | 0.857 | 1.265 | 1.268 |
| 40 | 1.700 | 1.694 | 0.990 | 1.335 | 1.329 |

The exact forecast for the start rises too, from 0.790 to 1.329, because the forecast belongs to the policy and the policy got better; the critic's learned forecast follows it. One square lags. After training the script prints the actor's probability of a step per square, 0.995, 0.003, 0.191, 0.997 and 0.447 for squares 0 to 4. On square 2 the jump is better: with the exact forecasts of the final policy it is worth $$0.5 + 0.9 \times V(4) = 1.400$$, against $$0 + 0.9 \times V(3) = 1.259$$ for a step. Yet the actor still steps there 19% of the time: the best route never visits square 2, so its row of the table receives almost no fresh gradient. (On square 4 both moves land on square 5, so 0.447 is as good as any number.) **In 40 rounds PPO with GAE learns the best route on this game, and the critic's forecasts follow the improving policy; only a square the policy stops visiting is left behind.**

![The run over 40 update rounds: the exact expected score rising from 1.069 to 1.694 under the best possible 1.7, P(best route) from 0.125 to 0.990, the critic's V(start) tracking the exact one to 1.335 against 1.329, and the final policy on the board with square 2 highlighted at P(step) = 0.191.](/assets/images/rl-primer-3-from-games-to-agents/training-run.png)

_Our run of `hop_game.py`: score, the best route's chance and the critic's forecast for the start; square 2 is left behind._

## GAE for a language model

**For a language model trained with PPO as in Part 2, with one score at a real end and both dials at 1, GAE waits until home: every token's advantage is the score minus its own forecast.**

Back to Part 2's answer, "48 + 24 = 72 #### 72", seven tokens in our toy tokenization, numbered 1 to 7. InstructGPT describes its RL stage as a bandit environment, one action (the whole response) followed by one reward: "Given the prompt and response, it produces a reward determined by the reward model and ends the episode." The trainer still treats each token as a move and runs GAE over the tokens. The one reward is the score $$S$$, the scorer's number for the finished answer, here 1, on the last token. The critic's forecasts, illustrative and from Part 2, rise from 0.40 at token 1 to 0.94 at token 7.

That is the special case $$\lambda = 1$$ of [the formula](#the-formula-complete), with $$\gamma = 1$$ and an episode played to its end. Before the last token every reward is 0, so a token's news is just the change in the critic's forecast, and the last token's news brings the score; added up with nothing fading, the forecasts in the middle cancel, as on the drive, and what is left is

$$ A_t = S - V_t $$

That is Part 2's line, `adv = scores[..., None] - values`. In code, the same [`gae` function](#the-function), called with both dials at 1 (ours, continuing):

```python
S = 1.0                          # the score, on token 7; other rewards 0
r = torch.tensor([0, 0, 0, 0, 0, 0, S])
v = torch.tensor([0.40, 0.42, 0.45, 0.47, 0.55, 0.90, 0.94])  # V_1 .. V_7
print("gae(1, 1)", [round(a, 2) for a in
                    gae(r, v, gamma=1.0, lam=1.0).tolist()])
print("S - V_t  ", [round(S - x, 2) for x in v.tolist()])
```

```text
gae(1, 1) [0.6, 0.58, 0.55, 0.53, 0.45, 0.1, 0.06]
S - V_t   [0.6, 0.58, 0.55, 0.53, 0.45, 0.1, 0.06]
```

Each advantage is 1 minus that token's forecast, raw, before any whitening; the targets, $$Y_t = A_t + V_t = S$$, are 1 on every token. Small rewards along the way, like RLHF's per-token leash, simply join the sum ([Going further](#a-reward-on-every-token) works it on the same answer). verl, an RL training library, defaults both dials to 1 (`algorithm.gamma: 1.0`, `algorithm.lam: 1.0`); Hugging Face's TRL, in v0.24.0, defaults its `PPOConfig` to $$\lambda = 0.95$$ with $$\gamma = 1$$. The InstructGPT paper does not state its $$\gamma$$ or $$\lambda$$.

![Part 2's answer as seven tokens along a road with the score chip S = 1 at the end; the teal forecasts rise, the middle ones cancel as on the drive, and token 1 gets 1 - 0.40 = +0.60; tags for RLHF's per-token KL term and the verl and TRL defaults.](/assets/images/rl-primer-3-from-games-to-agents/llm-score-minus-value.png)

_One score at a real end, both dials at 1: every token's advantage is the score minus its own forecast._

## Many turns, with tools

Now agents. A language model writes text and a tool call, the tool's output is appended to the text, and the model continues, turn after turn.

- In **Search-R1**, the model writes a search query between `<search>` and `</search>`, and the retrieved passages come back between `<information>` and `</information>`; in training it may act up to 4 times, with the top 3 passages per search.
- In **ReTool**, the model writes code between `<code>` and `</code>`, a sandbox runs it, and the interpreter's output comes back between `<interpreter>` and `</interpreter>`.
- One paper (GiGPO) reports that an episode in the agent benchmark ALFWorld, household tasks in a simulated home, "may include up to 50 steps and over 20k tokens".

So what is a move? For the environment, a turn. But these PPO setups still step token by token: in verl, GAE runs over the response's tokens (the generated ones only, as the next section shows), with a forecast per token; RAGEN says of its PPO runs that "a critic is trained to estimate token-level value and advantages". The tool's output sits between generated tokens in that same sequence.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-3-from-games-to-agents/agent-strips-poster.png">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/agent-strips.webm" type="video/webm">
  <source src="/assets/images/rl-primer-3-from-games-to-agents/agent-strips.mp4" type="video/mp4">
</video>

_Agents' answers as strips of model text (blue) and tool output (grey, hatched) for Search-R1, ReTool and ALFWorld; then one answer on two rulers, turns for the environment and tokens for the trainer._

## Text the model did not write

In the game, the environment's answer was the next position, kept apart from the list of moves. Here the tool's reply is spliced into the model's own token sequence: text inside the answer that the model did not write. The policy loss pushes up or down every token it covers; pushing on the tool's tokens would teach the model to predict search results or interpreter output.

So the tool's output is masked; the model's own tool calls are not. The query between `<search>` and `</search>`, or the code between `<code>` and `</code>`, is generated text, in the loss like any other: that is how the model learns when and how to call the tool. In verl the response mask is documented as "1 for LLM generated tokens, 0 for observation/padding tokens", for a multi-turn response laid out as below (simplified from its docstring):

```text
response:      LLM generation | tool output | LLM generation | padding
response_mask: 1, 1, ..., 1   | 0, ..., 0   | 1, 1, ..., 1   | 0, ..., 0
```

The tool's text stays in the context: the model reads it through the attention mask, and later generated tokens can depend on it. But no loss term asks the model to predict it. Search-R1 applies this mask and reports, for a 7B base model trained with PPO, an average exact match over seven question-answering datasets of 0.431 with the mask and 0.343 without it. ReTool masks the interpreter's output in the same way.

![An agent's answer on the token ruler, model text, tool output, model text, padding, with response_mask 1 1 1, 0 0 0, 1 1 1, 0 0; the tool block still in context but not a prediction target; Search-R1's ablation, 0.431 with the mask and 0.343 without.](/assets/images/rl-primer-3-from-games-to-agents/tool-mask.png)

_Tool output stays in the context but out of the loss._

GAE skips those tokens too. Part 2's `gae` helper needed no mask, because padding came only after the end; a tool block sits in the middle. Below is verl's backward loop over the response's tokens, from `compute_gae_advantage_return` ([`core_algos.py:216-262`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L216-L262), re-wrapped, with `gen_len` inlined), in a function of ours that leaves out verl's `no_grad` block and the whitening after the loop. `delta` is the news of token $$t$$ and `lastgaelam_` its candidate advantage, $$\delta_t + \gamma \lambda A_{t+1}$$. Where the mask is 1, `nextvalues` becomes this token's forecast and `lastgaelam`, verl's $$A_t$$, the candidate; where it is 0, the candidate is thrown away and both keep what they held. So the generated token just before a tool block sees the forecast and the advantage of the first generated token after it, one step away. The run: a toy row of two generated tokens, two tool tokens and two generated tokens, the score 1 on the last token, illustrative forecasts, $$\gamma = \lambda = 1$$; then the same row with 2 and with 100 tool tokens at $$\gamma = 0.99$$, $$\lambda = 0.95$$ (ours):

```python
import torch

def verl_gae(token_level_rewards, values, response_mask, gamma, lam):
    nextvalues = 0
    lastgaelam = 0
    advantages_reversed = []
    for t in reversed(range(token_level_rewards.shape[-1])):
        delta = token_level_rewards[:, t] + gamma * nextvalues \
            - values[:, t]
        lastgaelam_ = delta + gamma * lam * lastgaelam

        # skip values and TD-error on observation tokens
        nextvalues = values[:, t] * response_mask[:, t] \
            + (1 - response_mask[:, t]) * nextvalues
        lastgaelam = lastgaelam_ * response_mask[:, t] \
            + (1 - response_mask[:, t]) * lastgaelam

        advantages_reversed.append(lastgaelam)
    return torch.stack(advantages_reversed[::-1], dim=1)

# gen, gen, tool, tool, gen, gen; the score 1 on the last token
rew = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
val = torch.tensor([[0.3, 0.4, 0.9, 0.9, 0.6, 0.8]])  # illustrative
msk = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 1.0]])
A = verl_gae(rew, val, msk, gamma=1.0, lam=1.0)
print("advantages  ", [round(a, 4) for a in A[0].tolist()])
print("used in loss", [round(a, 4) for a in (A * msk)[0].tolist()])

for n_tool in (2, 100):            # gamma 0.99, lam 0.95: does length matter?
    v = torch.tensor([[0.3, 0.4] + [0.9] * n_tool + [0.6, 0.8]])
    m = torch.tensor([[1.0, 1.0] + [0.0] * n_tool + [1.0, 1.0]])
    r = torch.zeros_like(v)
    r[0, -1] = 1.0
    A = verl_gae(r, v, m, gamma=0.99, lam=0.95)
    print(f"{n_tool:3d} tool tokens: A_0 = {A[0, 0]:.4f}, A_1 = {A[0, 1]:.4f}")
```

```text
advantages   [0.7, 0.6, 0.4, 0.4, 0.4, 0.2]
used in loss [0.7, 0.6, 0.0, 0.0, 0.4, 0.2]
  2 tool tokens: A_0 = 0.6147, A_1 = 0.5515
100 tool tokens: A_0 = 0.6147, A_1 = 0.5515
```

Counting tokens from 0 here, token 1, the one before the tool output, takes its next forecast from token 4, the first generated token after it: news of $$0 + 0.6 - 0.4 = 0.2$$, and an advantage of $$0.2 + A_4 = 0.2 + 0.4 = 0.6$$. The tool tokens hold the carried 0.4, and the mask removes it from the loss; verl would then whiten the advantages over the batch. The last two lines show that $$\gamma$$ and $$\lambda$$ step once per generated token, not once per token of the response: 2 or 100 tool tokens give the same advantages.

## What each project does

So agents make episodes long and multi-step again. Beyond that, the cited projects choose differently:

| Project | Interaction | What is rewarded, and when (as the paper describes it) | Estimator |
|---|---|---|---|
| Search-R1 | search calls, up to 4 actions in training | one exact-match reward for the final answer, at the end | PPO with GAE, $$\gamma = 1$$, $$\lambda = 1$$ |
| ReTool | a code interpreter | one reward for the final answer: +1 if correct, -1 if not | PPO, in verl; the paper does not state its advantage estimator or $$\gamma$$, $$\lambda$$ |
| RAGEN, on Sokoban | a box-pushing puzzle, up to 5 turns and 10 actions | from the environment after each action: +1 for each box on a target, -1 for a box off a target, +10 when solved, -0.1 per action | PPO with GAE, $$\gamma = 1$$, $$\lambda = 1$$; a token-level critic |

Before GAE runs, each reward must sit at a token position, in verl's `token_level_rewards`, and the papers do not say at which. verl's agent loop at the pinned commit writes a final score on the last response token ([`agent_loop.py:1124-1130`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/experimental/agent_loop/agent_loop.py#L1124-L1130)), but neither Search-R1 nor ReTool says it uses that loop, and RAGEN, whose objective is $$R(\tau)$$, "the cumulative reward over the entire trajectory", does not say where its per-action rewards sit. Wherever a reward goes, it must sit on a generated token: in verl's loop above, a reward on a tool token (mask 0) is thrown away with that token's candidate advantage. **The clipped PPO objective is shared; each project chooses what it rewards and when.**

## The series on two cards

**Card one, the loop.** Generate, score, compute an advantage, take clipped updates, copy the weights back to the sampler. The reward comes from a rule, from a reward model trained on rankings, or from an environment that pays along the way. Beside the loop sits DPO: pairs and a frozen reference, no generation.

![Card 1, the loop: generate, score, advantage, clipped update, sync; the reward from a rule, a reward model or an environment; DPO beside it, pairs and a frozen reference.](/assets/images/rl-primer-3-from-games-to-agents/card-loop.png)

**Card two, the advantage.**

| Estimator | Advantage | Where it came in |
|---|---|---|
| GRPO | $$A_i = (R_i - \text{mean}) / (\text{std} + \epsilon)$$, the same on every token of answer $$i$$ | [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#that-is-grpo) |
| the simple critic case | $$A_t = S - V_t$$, the final score minus the critic's forecast | [Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/#the-critic-in-the-simple-case) |
| GAE, in general | $$A_t = \sum_k (\gamma \lambda)^k \delta_{t+k}$$, each move's news, discounted, blended by the dial $$\lambda$$ | [this post](#the-formula-complete) |

With one reward at a real end, both knobs at 1 and nothing else in the reward, the last two are the same. And agents bring back long episodes, with tool text that the loss skips.

![Card 2, the advantage: GRPO, the simple critic case and GAE with their code lines, an arrow from GAE to the simple case at gamma = lambda = 1 with one reward at a real end, and an agent strip with masked tool blocks.](/assets/images/rl-primer-3-from-games-to-agents/card-advantage.png)

_Card two shows GAE in its collapsed case, gamma = lam = 1, not the general call._

## Going further

**Each subsection calls the same `gae` function with other arguments (ours, continuing the snippet of [the function on the game](#the-function-on-the-game)).**

### The dial's two ends, on two games

Game 2 starts with the same step from square 0 to square 1, then steps onto square 2 and its -0.5, steps to square 3 and jumps to the end: rewards 0.2, -0.5, 0 and 1.0, forecasts those of squares 0, 1, 2 and 3. The last three lines call the function with every forecast at 0, where it returns the discounted return itself, and check the special case $$\lambda = 1$$:

```python
rewards = torch.tensor([0.2, 0.0, 0.5, 1.0])     # game 1, as above
values = torch.tensor([0.7896, 0.848, 1.2, 1.0])
# game 2 starts with the same step, then step, step, jump (squares 1, 2, 3)
games = {"game 1": (rewards, values),
         "game 2": (torch.tensor([0.2, -0.5, 0.0, 1.0]),
                    torch.tensor([0.7896, 0.848, 1.24, 1.2]))}
for lam in (0.0, 0.8, 1.0):
    a0 = [gae(r, v, gamma=0.9, lam=lam)[0].item() for r, v in games.values()]
    print(f"lam = {lam}: adv[0] in game 1 {a0[0]:+.4f}, game 2 {a0[1]:+.4f}")
# with every forecast 0 and lam = 1, gae returns the discounted return G_t
G = gae(rewards, zeros_like(values), gamma=0.9, lam=1.0)
print("G_t        ", [round(g, 4) for g in G.tolist()])
print("G_t - V_t  ", [round(a, 4) for a in (G - values).tolist()])
print("lam = 1.0  ", [round(a, 4) for a in
                      gae(rewards, values, gamma=0.9, lam=1.0).tolist()])
```

```text
lam = 0.0: adv[0] in game 1 +0.1736, game 2 +0.1736
lam = 0.8: adv[0] in game 1 +0.4443, game 2 -0.1510
lam = 1.0: adv[0] in game 1 +0.5444, game 2 -0.3106
G_t         [1.334, 1.26, 1.4, 1.0]
G_t - V_t   [0.5444, 0.412, 0.2, 0.0]
lam = 1.0   [0.5444, 0.412, 0.2, 0.0]
```

At $$\lambda = 0$$ the step's advantage is its own news, the same in both games, because it reads no later reward. At $$\lambda = 1$$ it is the discounted return minus the forecast, which swings from +0.5444 to -0.3106 with moves that came after the step; averaged over every way the game can go on, it is the same +0.1736 (with this exact critic).

### A wrong forecast

Give the critic one deliberate mistake: from square 1, 0.448 instead of 0.848.

```python
bad = torch.tensor([0.7896, 0.448, 1.2, 1.0])   # square 1: 0.448, not 0.848
for lam in (0.0, 0.8, 1.0):
    print(f"lam = {lam}:", [round(a, 5) for a in
                           gae(rewards, bad, gamma=0.9, lam=lam).tolist()])
```

```text
lam = 0.0: [-0.1864, 0.632, 0.2, 0.0]
lam = 0.8: [0.37232, 0.776, 0.2, 0.0]
lam = 1.0: [0.5444, 0.812, 0.2, 0.0]
```

At $$\lambda = 0$$ the first step's advantage is its news, now $$0.2 + 0.9 \times 0.448 - 0.7896 = -0.1864$$: one wrong forecast turns a good step into a bad one. At 0.8 part of the error remains (0.37232 against 0.44432). At 1 the first step gets 0.5444 as before, because the wrong forecast is added by its news and taken back by the next move's; move 1 still gets 0.812 instead of 0.412, because each move still subtracts its own forecast. The GAE paper puts it this way: $$\lambda < 1$$ "introduces bias only when the value function is inaccurate", while $$\gamma < 1$$ introduces bias "regardless of the value function's accuracy".

### A reward on every token

In Part 2's RLHF recipe, as in InstructGPT, the leash lives inside the rewards: a small KL adjustment on every token, plus the score on the last. With $$k_t = \log \pi(y_t \mid x, y_{<t}) - \log \pi_{\text{ref}}(y_t \mid x, y_{<t})$$ the per-token log-ratio of the policy to the reference and $$\beta$$ the leash's weight, the reward of token $$t$$ of a $$T$$-token answer is $$r_t = -\beta \, k_t$$, plus $$S$$ when $$t = T$$; with $$\gamma = \lambda = 1$$ the advantage is $$A_t = (r_t + r_{t+1} + \dots + r_T) - V_t$$. On the same seven tokens, with illustrative log-ratios and $$\beta = 0.02$$:

```python
S, beta = 1.0, 0.02              # the score; the leash's weight, as in Part 2
v = torch.tensor([0.40, 0.42, 0.45, 0.47, 0.55, 0.90, 0.94])  # illustrative
k = torch.tensor([0.2, -0.1, 0.4, 0.3, 0.5, 0.1, 0.4])  # log-ratios, ours
r = -beta * k                    # -beta k_t on every token
r[-1] += S                       # + S on the last token
to_come = gae(r, zeros_like(v), gamma=1.0, lam=1.0)   # r_t + ... + r_T
print("r_t          ", [round(x, 3) for x in r.tolist()])
print("to come - V_t", [round(x, 3) for x in (to_come - v).tolist()])
print("gae(1, 1)    ", [round(x, 3) for x in
                        gae(r, v, gamma=1.0, lam=1.0).tolist()])
```

```text
r_t           [-0.004, 0.002, -0.008, -0.006, -0.01, -0.002, 0.992]
to come - V_t [0.564, 0.548, 0.516, 0.504, 0.43, 0.09, 0.052]
gae(1, 1)     [0.564, 0.548, 0.516, 0.504, 0.43, 0.09, 0.052]
```

This reward-side leash replaces the KL term in the loss of the opening loop (a setup uses one or the other), and $$k_t$$ here is the signed log-ratio, not the never-negative k3 estimate: on a single token it can have either sign, and on average it penalizes moving away from the reference. Each target, $$Y_t = A_t + V_t$$, is now the sum of the adjusted rewards still to come, no longer the score.

## Sources

- PPO: [Proximal Policy Optimization Algorithms, arXiv 1707.06347](https://arxiv.org/abs/1707.06347) (v2): the clipped objective (section 3), Algorithm 1 and the truncated estimator (section 5, equations 10 and 11; the exponent of the last reward is printed as $$T - t + 1$$ and must be $$T - t - 1$$, as in the GAE paper's equation 14), the combined objective (equation 9), the 7 robot tasks and 49 Atari games (section 6), $$\gamma = 0.99$$, $$\lambda = 0.95$$, 10 and 3 epochs (appendix A)
- GAE: [High-Dimensional Continuous Control Using Generalized Advantage Estimation, arXiv 1506.02438](https://arxiv.org/abs/1506.02438) (v6): the TD residual, the telescoping sum, the estimator and its special cases, and the bias of $$\gamma$$ and $$\lambda$$ (sections 2 and 3)
- Sutton and Barto, [Reinforcement Learning: An Introduction, 2nd edition](http://incompleteideas.net/book/RLbook2020.pdf): the return, the discount and the finite sum (section 3.3), bootstrapping (chapter 6), generalization (section 9.1)
- InstructGPT: [arXiv 2203.02155](https://arxiv.org/abs/2203.02155), section 3.5: the bandit environment and the per-token KL penalty
- [verl](https://github.com/verl-project/verl), pinned at [`3fdf2b5488`](https://github.com/verl-project/verl/tree/3fdf2b5488): [`core_algos.py:216-262`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L216-L262) for GAE and the observation-token skip; [`ppo_trainer.yaml:71-78`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/config/ppo_trainer.yaml#L71-L78) for the defaults $$\gamma = \lambda = 1$$; [`agent_loop.py:605-616`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/experimental/agent_loop/agent_loop.py#L605-L616) for the response mask and [`agent_loop.py:1124-1130`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/experimental/agent_loop/agent_loop.py#L1124-L1130) for the score on the last response token; the [README](https://github.com/verl-project/verl/blob/3fdf2b5488/README.md)
- Search-R1: [arXiv 2503.09516](https://arxiv.org/abs/2503.09516) (v5): the search and information tags and the action budget (section 3.2), loss masking (section 3.1), the reward and the estimator settings (section 3.4 and appendix), the masking ablation (Table 4)
- ReTool: [arXiv 2504.11536](https://arxiv.org/abs/2504.11536) (v2), section 2.3
- RAGEN: [arXiv 2504.20073](https://arxiv.org/abs/2504.20073) (v2): the trajectory objective $$R(\tau)$$ (section 2.2), the environments, the token-level critic and the estimator settings (sections 3.1-3.2), the Sokoban rewards (appendix C.1)
- Hugging Face TRL: [`ppo_config.py`](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/ppo_config.py), v0.24.0, for the PPO defaults $$\gamma = 1$$, $$\lambda = 0.95$$
- GiGPO: [arXiv 2505.10978](https://arxiv.org/abs/2505.10978) (v3), section 1, for the ALFWorld episode lengths

The game, its numbers, $$\gamma = 0.9$$ and $$\lambda = 0.8$$ are ours, chosen so that the effects are visible in four moves. Every number of ours printed in this post (not the cited papers' results) comes from running [`hop_game.py`](/assets/images/rl-primer-3-from-games-to-agents/hop_game.py) or the snippets of our own in the post, with PyTorch 2.11 on CPU (Python 3.13); the run's rows come from the script's output. The critic's one error on square 1 (0.448 instead of 0.848) is ours, made on purpose. The drive's minutes and the critic values, log-ratios and KL adjustments in the language-model and tool examples are illustrative. The verl excerpts are from verl at commit `3fdf2b5488`.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
  .content .highlight .hll { background-color: rgba(240, 178, 74, 0.18); box-shadow: -6px 0 0 #F0B24A; }
</style>
