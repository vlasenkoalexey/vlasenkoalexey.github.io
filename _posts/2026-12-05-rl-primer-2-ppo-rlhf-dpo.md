---
title: "The RL Primer You'll Finally Understand, Part 2: PPO, RLHF, DPO"
list_title: "The RL Primer, Part 2: PPO, RLHF, DPO"
date: 2026-12-05 22:02:00 -0800
categories: [Machine Learning, Reinforcement Learning]
tags: [rl-primer, pytorch, reinforcement-learning, ppo, rlhf, dpo, verl, post-training]
math: true
image:
  path: /assets/images/rl-primer-2-ppo-rlhf-dpo/hero.png
  alt: "The RL Primer You'll Finally Understand, Part 2: PPO, RLHF, DPO. The sampling loop with a reward model as scorer, a critic for the advantage and a frozen reference on a KL leash, and DPO training on chosen and rejected pairs with no sampling"
---

> **The series**
> 1. [GRPO and DeepSeek-R1](/2026/12/rl-primer-1-grpo-deepseek-r1/)
> 2. PPO, RLHF, DPO (this post)
> 3. [GAE, from Games to Agents](/2026/12/rl-primer-3-from-games-to-agents/)
> 4. [Training an Agent with RL: ReTool and DeepSWE](/2026/12/rl-primer-4-training-an-agent-with-rl/)
> 5. [Scaling the Loop](/2026/12/rl-primer-5-scaling-the-loop/)
> 6. [How a Reasoning Model Is Trained: DeepSeek-R1 and On-Policy Distillation](/2026/12/rl-primer-6-reasoning-model-end-to-end/)
> 
> Videos: [the RL Primer playlist](https://www.youtube.com/playlist?list=PLeIRgjzoRB9k). All parts: [posts tagged rl-primer](/tags/rl-primer/).
{: .prompt-info }

{% include embed/youtube.html id='Lz7vKH0hf4M' %}

This post is about PPO, RLHF and DPO: how each one trains a language model, and why each one exists. [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/) built GRPO, the method behind DeepSeek-R1, one part at a time. As Part 1 ran it, it has no critic and no reward model: our example's score came from a short rule. The methods here add parts. PPO, as it is usually run, adds a network that predicts the score before the answer is finished. RLHF adds a network that gives the score when no rule can. And DPO takes the same human preferences and removes the sampling loop altogether. Each part fixes a problem you will have just seen, and each one has a price. We keep the same training loop the whole way and change only the lines each method changes, formula first and code after it.

That order is not the order of history. The setup that popularized RL for language models, in 2022, was the one with the most parts; later methods each dropped a different part. This series starts with the fewest parts and adds one at a time, and the [timeline](#the-timeline) near the end puts everything back in historical order.

## Recap of Part 1

Part 1 built one loop: a copy of the model set up for fast generation (the **sampler**) writes 8 answers to each prompt, a rule scores each answer 1 or 0, the copy being trained (the **actor**) is updated, and its new weights are copied back to the sampler. For our question, *Natalia sold clips to 48 of her friends in April, and then half as many in May. How many clips did she sell altogether?*, 3 of the 8 answers end in the correct 72.

The update is fine-tuning on the model's own answers, with four additions. Each links to its section in Part 1:

| Idea | Formula | In our example |
|---|---|---|
| [advantage](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage): the score minus the expected score | $$A_i = S_i - \text{mean}$$, the mean taken over the 8 answers to the same prompt | mean 0.375; right +0.625, wrong -0.375 |
| [the loss](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage): fine-tuning, weighted by the advantage | $$L_i = -A_i \, \frac{1}{T} \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$$ | positive pushes the answer's tokens up, negative down |
| [ratio and clip](/2026/12/rl-primer-1-grpo-deepseek-r1/#several-updates-from-one-batch-the-ratio-and-the-clip): one batch feeds four updates, one per disjoint mini-batch | $$\rho_t = \pi_\theta / \pi_{\text{old}}$$, term $$-\min(\rho_t A,\ \text{clip}(\rho_t, 0.8, 1.2)\, A)$$ | discourages large moves; PPO's contribution |
| [the leash](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-leash-a-frozen-reference): a penalty for leaving a frozen copy, the **reference** | $$+\ \beta \, k_t$$, with $$k_t$$ a sampled estimate of the KL divergence | $$\beta$$ = 0.001 |
| [GRPO's last step](/2026/12/rl-primer-1-grpo-deepseek-r1/#that-is-grpo): divide by the group's spread | $$A_i = (S_i - \text{mean}) / (\text{std} + 10^{-6})$$ | std 0.5175; right +1.21, wrong -0.72 |

In the first row, "expected score" is the part each method computes differently; this post changes it first. Together the five rows are group relative policy optimization, GRPO. Its code is the GRPO loop that Part 1 ended with, which this post keeps changing:

```python
answers = sampler.generate(prompts, n=8)  # [P, 8, T] padded to longest answer
mask = response_mask(answers)             # [P, 8, T] 1 = answer token, 0 = pad
scores = scorer(prompts, answers)         # [P, 8] 1 or 0
mean = scores.mean(dim=1, keepdim=True)   # [P, 1] one mean per prompt
std = scores.std(dim=1, keepdim=True)     # [P, 1] sample std: divides by 8 - 1
adv = ((scores - mean) / (std + 1e-6))[..., None]  # [P, 8, 1] same on all T
with no_grad():                           # recorded once, before any update
    old_lp = actor.log_prob(prompts, answers)      # [P, 8, T] answer tokens
    ref_lp = reference.log_prob(prompts, answers)  # [P, 8, T] frozen copy
for mini in split(prompts, answers, mask, adv, old_lp, ref_lp, parts=4):
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    ratio = exp(lp - mini.old_lp)                    # 1.0 at first update
    pg = -minimum(ratio * mini.adv, clip(ratio, 0.8, 1.2) * mini.adv)
    kl = kl_to_reference(lp, mini.ref_lp)            # per token
    loss = masked_mean(pg + beta * kl, mini.mask)    # beta = 0.001
    loss.backward(); optimizer.step(); optimizer.zero_grad()
sampler.load_weights(actor)

def masked_mean(x, mask):                 # mean over real answer tokens
    return (x * mask).sum() / mask.sum()

def kl_to_reference(lp, ref_lp):          # sampled KL estimate (k3)
    log_ref_over_actor = ref_lp - lp
    return exp(log_ref_over_actor) - log_ref_over_actor - 1
```

The loop listings are pseudocode. `P` is the number of prompts and `T` the tokens per answer; answers are padded to the longest one and `mask` marks the real tokens; `actor.log_prob(prompts, answers)` returns, per answer token, $$\log \pi_\theta$$, the log of the actor's (the policy's) probability for it. `adv` is $$A$$; `old_lp` and `ref_lp` are recorded from the actor before the update and from the reference; `ratio` is $$\rho_t$$; `pg` is the clipped term; `kl` is $$k_t$$; `loss` is the clipped term plus $$\beta$$ times the KL estimate, averaged over real tokens. Copies of the model in memory in this setup: 3 (sampler, actor, reference). Trained: 1.

Part 1 ended with two questions: why would anyone add a network that predicts the expected score, and what if no rule can check the answer?

## The critic, in the simple case

GRPO finds the expected score by writing eight answers and averaging. That has two limits. It costs several answers for every prompt, eight in our example. And it gives one expectation for the whole answer: it cannot say that an answer was on track after its first line and went wrong at the end.

The alternative is to predict the expected score with a second network, called the **critic**: a language model whose output layer is replaced by a head that returns one number. It reads the prompt and the answer so far, and predicts the final score; that prediction is called a **value**. At the first token it has seen only the prompt, so its value plays the role of the group's mean: the score this model usually gets on this question, say 0.4. Later in the answer the value can rise or fall. For our correct answer, `48 + 24 = 72 #### 72`, illustrative outputs of a critic partway through training:

| The critic has read | Its value |
|---|---|
| the prompt only | 0.40 |
| the prompt and `48 + 24` | 0.47 |
| the prompt and `48 + 24 = 72` | 0.90 |

The **advantage of a token** is then estimated as the final score minus the value just before that token, an estimate from this one sampled answer. The final score is the one number the scorer gives the finished answer, the same $$S_i$$ as in the recap: with our rule, 1 if the number after `####` is correct and 0 if not. That 1-or-0 form is common wherever a rule can check an answer, but it is a choice: a scorer can give partial credit, add up several rules, or, later in this post, be a network that returns any real number.

With $$S$$ the final score, $$x$$ the prompt, $$y_{<t}$$ the answer tokens before position $$t$$, $$\phi$$ (phi) the critic's weights, and $$V_t$$ the value computed from exactly those:

$$ V_t = V_\phi(x, y_{<t}) \qquad A_t = S - V_t $$

**Reading the formula.** This is the advantage of [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage) with one substitution: the expected score is the critic's value where it used to be the group's mean. Its meaning has not changed: a larger positive advantage is a stronger push up, a negative one a push down, and it measures surprise, not quality. So a higher value does not make the answer worse; it means more of the good outcome was already expected at that point, and less is left to push on. What is new is that the expectation can change from token to token as the answer is written.

The same score gives very different advantages, depending on what was expected at that point:

| What the critic expected here, $$V_t$$ | How the answer ended, $$S$$ | $$A_t = S - V_t$$ | Reading |
|---|---|---|---|
| 0.40: uncertain | 1: right | +0.60 | much better than expected: push these tokens up |
| 0.94: nearly sure it would be right | 1: right | +0.06 | as expected: almost nothing to learn |
| 0.90: nearly sure it would be right | 0: wrong | -0.90 | success was expected, then it went wrong: push down hard |
| 0.10: expected to fail | 0: wrong | -0.10 | as expected: almost nothing to learn |

Rows one and two are the same right answer at two points: at its first token, where the ending was still open, and just before its last token, where the ending was nearly certain.

In code, on our answer split into 7 tokens, `48`, `+`, `24`, `=`, `72`, `####`, `72` (a toy tokenization), with illustrative values that rise from 0.40 to 0.94 (ours):

```python
score = 1.0                       # S, the rule's score, on the last token
# V_t for each token of "48 + 24 = 72 #### 72" (illustrative); value t
# was computed from the prompt and the tokens before token t
values = torch.tensor([0.40, 0.42, 0.45, 0.47, 0.55, 0.90, 0.94])
adv = score - values              # A_t = S - V_t, stored, no gradient
print("advantages ", adv.numpy().round(2))
```

```text
advantages  [0.6  0.58 0.55 0.53 0.45 0.1  0.06]
```

![The critic's advantage on our answer. A_t = S - V_t above seven bars, one per token of 48 + 24 = 72 #### 72: the critic's value in teal, rising from 0.40 to 0.94, and the gap up to the score S = 1 in green, the advantage, falling from +0.60 to +0.06.](/assets/images/rl-primer-2-ppo-rlhf-dpo/critic-advantage.png){: width="590" }

_The critic gives one value before every token (teal). The advantage is what is left up to the score (green)._

The first token, read with nothing but the prompt, gets +0.6; the final `72`, read when the outcome was almost certain, gets +0.06.

Each value reads only the tokens before its own position, so it never sees the token it is judging, or anything after it. One answer per prompt is enough, and each token is compared with what was expected at its point in the answer; that is a comparison, not a verdict on which token caused the result.

Why not read the whole answer? Then the critic could see the outcome; asked for the expected score, it would learn to repeat the actual score, and the advantage would be zero for every answer. And why not average across the batch instead, with one answer per prompt? Because different prompts have different usual scores, so one mean for the whole batch is a poor stand-in for any of them. Take an easy prompt where this model usually scores 0.9 and a hard one where it usually scores 0.1, and one correct answer to each: the batch mean of the two scores is 1, which gives both answers a zero, while the critic gives +0.1 to the easy one and +0.9 to the hard one.

In the loop, the line that changes is the one [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage) marked as the line each algorithm computes differently, the expected score: the critic's values take the place of the group's mean. `n=1`: one answer per prompt. The mean and std lines are gone; the critic's values, `values` ($$V_t$$), are recorded in the no-gradient block, and `adv` is $$A_t = S - V_t$$ on every token. The rest of the loop is unchanged:

```python
answers = sampler.generate(prompts, n=1)  # [P, 1, T] 1 answer per prompt
mask = response_mask(answers)             # [P, 1, T] 1 = answer token, 0 = pad
scores = scorer(prompts, answers)         # [P, 1] 1 or 0
with no_grad():                           # recorded once, before any update
    old_lp = actor.log_prob(prompts, answers)      # [P, 1, T] answer tokens
    ref_lp = reference.log_prob(prompts, answers)  # [P, 1, T] frozen copy
    values = critic.values(prompts, answers)       # [P, 1, T] tokens < t
adv = scores[..., None] - values          # [P, 1, T] one score, at the end
for mini in split(prompts, answers, mask, adv, old_lp, ref_lp, parts=4):
    ...                                   # the actor's loop, as before
sampler.load_weights(actor)
```

`critic.values(prompts, answers)` is one forward pass over the prompt and the whole answer, but the model is causal, and the value for token $$t$$ is read from the position before it, as verl does. This is the simple case: one score at the end, no discount, and two refinements of real implementations left out, value clipping (a limit on how far a value may move from the one recorded before the update) and advantage whitening (shown below).

### Training the critic

By regression, in a step of its own. First its values are computed once, with no gradients, and the advantages are computed from them; to the actor they are fixed numbers, just as the group's mean was. Then the critic trains separately. Each token's term, $$L_{\text{critic},t}$$, is half the squared difference between its value and the score the answer actually got; the critic's loss, $$L_{\text{critic}}$$, is the mean of these terms over the real answer tokens:

$$ L_{\text{critic},t} = \frac{1}{2} \big(V_t - S\big)^2 $$

The per-token terms on the seven values above (continuing the snippet with `score` and `values`):

```python
critic_loss = 0.5 * (values - score) ** 2     # 1/2 (V_t - S)^2, per token
print("critic_loss", critic_loss.numpy().round(2))
```

```text
critic_loss [0.18 0.17 0.15 0.14 0.1  0.01 0.  ]
```

The first value, 0.40 against a score of 1, contributes the most to the critic's loss, 0.18. In the loop, the critic gets its own update, a separate loop before the actor's, right after the advantage line:

```python
adv = scores[..., None] - values          # [P, 1, T] one score, at the end
for mini in split(prompts, answers, mask, scores, parts=4):  # critic
    v = critic.values(mini.prompts, mini.answers)    # [.., T] with grad
    err = v - mini.scores[..., None]                 # [.., T] value error
    critic_loss = masked_mean(0.5 * err ** 2, mini.mask)  # L_critic
    critic_loss.backward(); critic_opt.step(); critic_opt.zero_grad()
for mini in split(prompts, answers, mask, adv, old_lp, ref_lp, parts=4):
    ...                                   # the actor's loop, as before
```

In the critic's loop, `v` is $$V_t$$, computed again with gradients on; `err` is $$V_t$$ minus the score; and `critic_loss` is $$L_{\text{critic}}$$. `critic_opt` is the critic's own optimizer, so this step changes only the critic. It runs on every rollout batch, so the critic's predictions follow the policy as the policy improves. So there are two numbers, and they answer different questions. The score says how this answer turned out. The value says what this policy usually gets from here. GRPO measured the second number by writing eight answers. The critic learns to predict it.

The price is a second network to train and to hold in memory. And when the only score arrives at the very end, training it well can be hard: early in the answer it has to guess an outcome that is still hundreds of tokens away, and a study of reasoning tasks ([VinePPO, arXiv 2410.01679](https://arxiv.org/abs/2410.01679)) reports that value networks "often produce poor estimate of expected return". So for a math answer checked by a rule, the group's mean is a strong alternative, paid for with more answers per prompt.

This is also where the critic comes from. PPO ([arXiv 1707.06347](https://arxiv.org/abs/1707.06347)) was published in 2017 for games and simulated robots. Its own contribution is the clipped update, and it was run with a critic, because a learned value was already the standard way to estimate the expected outcome; the paper's algorithm is titled "PPO, Actor-Critic Style". So PPO, as it is usually run, means the clipped update with a critic. Copies in memory: 4 (sampler, actor, reference, critic). Trained: 2 (actor, critic). (A critic can also share a backbone with the actor, which changes training, because the critic's loss then updates weights the policy uses.)

### A name in real code: GAE

Real training code calls the advantage step GAE, the generalized advantage estimator ([arXiv 1506.02438](https://arxiv.org/abs/1506.02438); in verl, `compute_gae_advantage_return` in [`core_algos.py`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L244-L263)). In the loops below it is the call `gae(rewards, values, gamma=1.0, lam=1.0)`. With one score at the end and both settings at 1, as here, it is exactly the subtraction above: the score minus the value, $$A_t = S - V_t$$, which on our seven values gave +0.6 down to +0.06.

That is all this part needs. What the function is in general, what its two settings do when they are below 1, and its code run line by line are in [Part 3](/2026/12/rl-primer-3-from-games-to-agents/#the-generalized-advantage-estimator). One note for readers of verl: its function also whitens the advantages it hands back, a rescaling over the batch that comes up in the PPO iteration below; the loops of this section stop before that step.

**The return.** The same code trains the critic on the **return**. The return of a token is the rewards from that token to the end, added up. With $$r_t$$ the reward on token $$t$$ and $$T$$ the last token of the answer:

$$ G_t = r_t + r_{t+1} + \dots + r_T \qquad A_t = G_t - V_t $$

With one score at the end, every reward is 0 except $$S$$ on the last token, so the return of every token is that score, $$G_t = S$$. So nothing changes here: the critic still learns to predict the score, and the advantage is the return minus the value.

![The critic's target, the return: G_t, the rewards from a token to the end added up, is S here, and A_t = G_t - V_t; beside it the training loop with the GAE call and the lines returns = adv + values and err = v - mini.returns lit](/assets/images/rl-primer-2-ppo-rlhf-dpo/critic-return.png)

_Follow `returns = adv + values`: the advantage plus the value gives each token's return, and the critic's loss compares its new value `v` with that return._

In the loop, `rewards` ($$r_t$$) puts the score on the last real answer token with `last_token(mask)`; the values on pads are set to 0, so padding adds nothing; `adv` is the output of `gae`, here $$S - V_t$$; `returns` is the advantage plus the value, $$A_t + V_t = G_t$$, the critic's target; and in the critic's loop `err` is now `v` minus `returns`. These are the lines that change:

```python
with no_grad():                           # recorded once, before any update
    ...
    values = critic.values(prompts, answers) * mask  # [P, 1, T] 0 on pads
rewards = scores[..., None] * last_token(mask)  # [P, 1, T] score on last
adv = gae(rewards, values, gamma=1.0, lam=1.0)  # [P, 1, T] not whitened
returns = adv + values                    # [P, 1, T] the critic's target
for mini in split(prompts, answers, mask, returns, parts=4):  # critic
    v = critic.values(mini.prompts, mini.answers)    # [.., T] with grad
    err = v - mini.returns                           # [.., T] value error
```

On our answer, the return added up from the rewards, and the advantage (ours; `flip`, a running sum, and `flip` back give, for each token, the sum of the rewards from it to the end):

```python
# ours: "48 + 24 = 72 #### 72", 7 tokens, score 1 on the last one
values = torch.tensor([0.40, 0.42, 0.45, 0.47, 0.55, 0.90, 0.94])
rewards = torch.tensor([0, 0, 0, 0, 0, 0, 1.0])  # r_t: S on the last token
returns = rewards.flip(0).cumsum(0).flip(0)  # G_t: from t to the end
adv = returns - values                       # A_t = G_t - V_t
print("returns   ", returns.numpy().round(2))
print("advantages", adv.numpy().round(2))
```

```text
returns    [1. 1. 1. 1. 1. 1. 1.]
advantages [0.6  0.58 0.55 0.53 0.45 0.1  0.06]
```

A return of 1 on every token of a correct answer (0 on every token of a wrong one), and the same advantages as the simple case.

## One PPO iteration, with numbers

Now trace one PPO iteration with numbers: one rollout batch, from sampling to the weight copy, with one answer as the example and the rule as the scorer; there is still no reward model. In this setup there are four large models in memory: three copies of the policy (the rollout copy, the actor and the frozen reference) and the critic. Between them sits the controller: ordinary Python code that holds the batch and moves it from one copy to the next (verl calls it the driver). The PPO loop, which this walk-through follows, is the loop of the sections above put together, with one more line after `returns`: the whitening (verl's `masked_whiten`), which subtracts the batch mean from the advantages and divides by their standard deviation, commented out because our numbers leave it off. Every line names the copy it runs on: the sampler generates, the actor, the reference and the critic record, the critic and the actor train, and the last line copies the actor's weights to the sampler:

![One PPO iteration as a diagram of models and variables. 1, write and score: the rollout copy (the sampler) writes answers, and a rule scores them. 2, three forward passes over the answers with no gradients: the actor gives old_lp, the frozen reference gives ref_lp, the critic gives values. 3, the controller, plain Python: rewards are the score on the last token and 0 elsewhere; adv comes from rewards and values; returns are adv plus values. 4, two updates: the critic moves its values toward the returns; the actor uses the clipped ratio times adv plus beta times the KL to the reference. 5, the actor's new weights are copied to the rollout copy with sampler.load_weights(actor).](/assets/images/rl-primer-2-ppo-rlhf-dpo/ppo-flow.png)

_The boxes are the four models and the controller; the labels on the arrows are the variables of the loop below. The five numbers are the five stages this section walks through._

```python
answers = sampler.generate(prompts, n=1)  # [P, 1, T] 1 answer per prompt
mask = response_mask(answers)             # [P, 1, T] 1 = answer token, 0 = pad
scores = scorer(prompts, answers)         # [P, 1] 1 or 0
with no_grad():                           # recorded once, before any update
    old_lp = actor.log_prob(prompts, answers)      # [P, 1, T] answer tokens
    ref_lp = reference.log_prob(prompts, answers)  # [P, 1, T] frozen copy
    values = critic.values(prompts, answers) * mask  # [P, 1, T] 0 on pads
rewards = scores[..., None] * last_token(mask)  # [P, 1, T] score on last
adv = gae(rewards, values, gamma=1.0, lam=1.0)  # [P, 1, T] not whitened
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
sampler.load_weights(actor)
```

**Stage 1, the first lines.** The rollout copy generates the answers. Ours reasons `48 + 24 = 72` and ends with `#### 72`. The reward function compares that number with the ground truth stored with the question, which the model never sees, and scores it 1. That score is placed on the last token; every other token gets 0.

**Stage 2, the no-gradient block.** The token ids of the whole sequence, not the sampler's probabilities, go to three forward passes. The actor recomputes the log-probability of every sampled token (for the final `72`, log 0.50, about -0.7): the old log-probabilities for the ratio. The frozen reference computes its own (log 0.30, about -1.2) for the leash. The critic predicts a value at every token, rising from 0.40 at the start to 0.94 near the end.

**Stage 3, the advantage lines.** All of that comes back to the controller. The GAE step, with one score at the end, is the score minus the value: +0.6 on the first token, shrinking to almost nothing on the last. The returns, advantages plus values, are exactly 1 on every token here (0 for a wrong answer). verl would now also whiten the advantages; our numbers keep the raw +0.6. This is where the reward splits in two. The actor never sees the raw reward: it gets the advantages, the surprise relative to what the critic expected. The critic gets the returns as its target.

**Stage 4, the two loops.** Two models train, each with a second forward pass over the same token ids, gradients on; the old log-probabilities, advantages and returns enter only as fixed numbers. First the critic's loop: on the first token it predicted 0.4 against a return of 1, so its loss is $$\tfrac{1}{2}(0.4 - 1)^2 = 0.18$$, with gradient $$V_1 - G_1 = -0.6$$, which pushes the value up, toward 1. Then the actor's loop, one clipped update per mini-batch. Say our answer sits in a later mini-batch, and the update on an earlier one has already raised the probability of its first token, `48`, from 0.40 to 0.44. Leaving out the small leash term, the derivative of $$-\rho_t A_t$$ with respect to the log-probability is the term itself, and through the softmax the token's own logit gets that times $$1 - \pi_\theta$$ while every other logit $$j$$ gets minus that times $$\pi_\theta(j)$$ (ours):

```python
# 1.0 and 0.6, from the run above
ret0, adv0 = returns[0].item(), adv[0].item()

# critic: half the squared error to the return
v = torch.tensor(0.40, requires_grad=True)
err = v - ret0
critic_loss = 0.5 * err ** 2
critic_loss.backward()
print(f"critic_loss {critic_loss.item():.2f}  d/dV {v.grad.item():.2f}")

# actor: "48" was sampled at 0.40, an update has raised it to 0.44;
# one position's logits, "48" first
logits = torch.tensor([0.44, 0.30, 0.16, 0.10]).log().requires_grad_()
logp = torch.log_softmax(logits, -1)[0]
ratio = torch.exp(logp - torch.tensor(0.40).log())      # inside the band
term = -ratio * adv0
term.backward()
print(f"ratio {ratio.item():.2f}  term {term.item():.2f}")
print("d term / d logits", logits.grad.numpy().round(2))
```

```text
critic_loss 0.18  d/dV -0.60
ratio 1.10  term -0.66
d term / d logits [-0.37  0.2   0.11  0.07]
```

The ratio is 0.44 / 0.40 = 1.10, inside the band; the term is -1.1 x 0.6 = -0.66. The logit of `48` gets -0.66 x (1 - 0.44), about -0.37, so this term pushes it up, and every other logit at that position down. The masked mean averages these over the mini-batch; backpropagation carries them into the actor's weights, and one optimizer update per mini-batch applies them.

**Stage 5.** Only after all the updates are the actor's weights copied to the rollout copy, and the next rollout batch is sampled from them. Copies in memory: 4. Trained during this iteration: 2, each with its own weights, gradients and optimizer state.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-2-ppo-rlhf-dpo/ppo-step-poster.png">
  <source src="/assets/images/rl-primer-2-ppo-rlhf-dpo/ppo-step.webm" type="video/webm">
  <source src="/assets/images/rl-primer-2-ppo-rlhf-dpo/ppo-step.mp4" type="video/mp4">
</video>

_One PPO iteration on our answer, stage by stage: the score of 1 on the last token; the actor, reference and critic rows back at the controller; advantages from +0.60 down to +0.06 and returns of 1, split between the actor and the critic; the two updates; then the weight copy to the rollout copy. (2x speed)_

On a rule-checked task both recipes work. verl publishes GSM8K test scores for a small model trained on these ones and zeros ([`docs/algo/baseline.md`](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/baseline.md)); the 49.6 is from the model's own release report, and the PPO and GRPO runs differ in setup (the GRPO one trains only a small adapter), so these are separately reported scores, not a controlled comparison:

| Qwen2.5-0.5B-Instruct, GSM8K test | Questions solved |
|---|---|
| as released | 49.6% |
| after PPO, trained with verl | 56.7% |
| after GRPO, a LoRA adapter of rank 32, trained with verl | 54.3% |

So far every score has come from a rule that checks the answer. Next, a different source of reward, for the questions no rule can check.

## When no rule can check the answer

Many requests cannot be checked by a rule. *Explain to a five-year-old why the sky is blue.* There is no final number to compare.

So separate two questions that every setup answers. Where does the feedback come from? And how does the feedback become a weight update? PPO and GRPO are answers to the second question, and so is DPO, which comes last and works from pairs instead of a score.

Look at the sampling loop again. The model writes an answer, a scorer turns it into one number, and the update uses that number. The scorer is a slot. In our example it held a rule: a short function compares the final number with the stored answer, 1 if they agree and 0 if not. It checks only that, not the reasoning, and it needs a right answer to check.

For the sky question the slot needs judgment, and the classic source of judgment is people. Scoring every answer by hand would cost far too much, so people rank the answers to a few thousand prompts, a network is trained on those rankings to approximate their preferences, and from then on the network gives the number. That network is the **reward model**: a scorer produced by people ranking answers, where the rule was written by hand. It measures preference, it is a matter of degree, and it can be fooled. A third thing fits the slot: an existing model used as a judge, asked to grade an answer or to pick the better of two; it does not have to be stronger than the policy. Its picks can train a reward model in place of people's, or its grades can go straight into the loop ([RLAIF, arXiv 2309.00267](https://arxiv.org/abs/2309.00267)). Swap one scorer for another, and nothing after the slot changes: the update never sees the person, the rule or the judge. It only sees the number. Training a reward model on human rankings and then running RL against it has a name: **RLHF**, reinforcement learning from human feedback. It is how ChatGPT was trained, and the next sections build it on the sky question.

![The sampling loop with a socket for the scorer, tagged unchanged whatever is in the socket. Three things that fit it: human judgment through a reward model trained on people's rankings (S = r_phi(x, y), a real number); a rule for the clips question (1 or 0); a stronger model as a judge. Above, the two questions: where the feedback comes from, and how it becomes an update](/assets/images/rl-primer-2-ppo-rlhf-dpo/scorer-slot.png)

_Swap what sits in the socket and the update after it stays the same. In the figure, phi in r_phi names the reward model's own weights, not the critic's phi above: they are separate networks._

## The reward model: one training step

The **reward model** is a language model with its output layer swapped: where a language model turns the last hidden state into one score per vocabulary entry, the reward model replaces that layer with a head that outputs a single number. It reads a prompt and a finished answer in one forward pass and returns one scalar. That is the same kind of network as the critic of the earlier sections: a language model with a one-number head. The two differ in everything else:

| | Reward model | Critic |
|---|---|---|
| reads | the prompt and the finished answer | the prompt and the answer so far |
| its number means | how much people would like this answer | what score this policy usually gets from here |
| trained on | people's rankings of answers | the scores its own policy's answers received |
| trained when | once, before the RL loop; then frozen | during the RL loop, on every batch |

So they share a shape, not a job; [the RLHF step](#rlhf-the-ppo-step-with-a-reward-model) puts them side by side in one loop. In InstructGPT ([arXiv 2203.02155](https://arxiv.org/abs/2203.02155)), the 2022 paper that made this recipe famous, the reward model had 6B parameters and started from a fine-tuned language model with its output layer removed (the method section names the supervised fine-tuned model; the appendix, a 6B GPT-3 fine-tuned on public NLP datasets), so it already understood the text it judged.

InstructGPT did not ask people for that number; it asked them to put a few answers in order. So the data is built in three moves, and it matters who does each:

- **A person gives an order.** The labeler sorts the answers to one prompt from best to worst. They assign no numbers.
- **A script turns the order into pairs.** Every two answers from the order form a pair: the one higher in the order, and the one lower.
- **The model learns from the pairs.** It is trained to give the higher answer of each pair the higher score. The numbers come only from the model.

Follow one training update of the reward model on the sky question, in five stages: the answers, their order, the pairs, the scores, and the loss; then the same update as code.

**1. A model writes the answers.** A language model fine-tuned on demonstrations writes three answers to the sky question (ours, for illustration):

| | Answer |
|---|---|
| A | Sunlight has every colour in it. The air bounces the blue light around the most, so blue comes at you from all over the sky. |
| B | Rayleigh scattering: scattered intensity is proportional to the inverse fourth power of the wavelength. |
| C | The sky is a mirror of the ocean. |

**2. A labeler puts them in order.** A is right and a child can follow it: rank 1. B is right but not for a five-year-old: rank 2. C is wrong: rank 3. The order A > B > C is everything the person contributes: no scores, only which answer goes above which.

**3. The order becomes pairs.** No person and no model is involved; it is data preparation. Take any two answers; the one further left in the order is the better one of that pair:

```python
order = ["A", "B", "C"]                    # best first, from the labeler
pairs = [(order[i], order[j])              # (better, worse)
         for i in range(len(order)) for j in range(i + 1, len(order))]
print(pairs)
```

```text
[('A', 'B'), ('A', 'C'), ('B', 'C')]
```

B is the better answer in (B, C) and the worse one in (A, B): "better" and "worse" belong to a pair, not to an answer. With $$K$$ answers each is paired with each of the $$K - 1$$ others, and that counts every pair twice, so there are $$K(K-1)/2$$ pairs: three answers give three, four give six, and nine give thirty-six. InstructGPT ranked 4 to 9 answers per prompt.

**4. The reward model scores each answer.** This is the first place a number appears. The model reads the prompt followed by one answer and returns one number: one forward pass per answer, three here (they can run as one batch). Early in training the scores are poor:

| | A | B | C |
|---|---|---|---|
| score $$r$$ | 0.2 | 0.9 | -0.5 |

![The sky question's three answers ranked 1 (A), 2 (B) and 3 (C); the reward model, a language-model body under a one-number head, reads the prompt and one answer and returns one score, so 3 answers take 3 forward passes; on the left the data path from the labeler's order to the pairs](/assets/images/rl-primer-2-ppo-rlhf-dpo/reward-model.png)

These are learned relative scores, not ratings on a fixed scale. Zero means nothing special; only the differences between scores enter the loss.

**5. The loss: one term per pair.** The sigmoid, $$\sigma(z) = 1 / (1 + e^{-z})$$, turns any number into a probability between 0 and 1. The model's prediction for a pair is the sigmoid of the difference of the two scores, and the loss is minus its log. With $$x$$ the prompt, $$y_w$$ the better answer of the pair, $$y_l$$ the worse one, and $$r(x, y)$$ the score:

$$ P(y_w \text{ preferred to } y_l) = \sigma\big(r(x, y_w) - r(x, y_l)\big) \qquad L = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big) $$

It is the cross-entropy loss of a two-way classifier on a score difference. Modelling a preference as the sigmoid of a score difference is an assumption (the Bradley-Terry model), and DPO below rests on it. In code, for the pair A over B, one line per piece (ours):

```python
r_w, r_l = torch.tensor(0.2), torch.tensor(0.9)  # r(x, y_w), r(x, y_l)
gap = r_w - r_l                       # the score difference
p = 1 / (1 + torch.exp(-gap))         # sigma(gap): P(y_w preferred)
loss = -torch.log(p)                  # L for this pair
print(f"P {p.item():.3f}  torch.sigmoid {torch.sigmoid(gap).item():.3f}  "
      f"L {loss.item():.3f}")
```

```text
P 0.332  torch.sigmoid 0.332  L 1.103
```

`torch.sigmoid` is the same $$1 / (1 + e^{-z})$$ in one call.

**The loss on all three pairs, and its gradients, as code.** The code has exactly two inputs, from different places: `order` from the labeler, no numbers; `score` from the reward model, one number per answer (ours):

```python
def ranking_loss(order, score):
    # the script: pairs (better, worse), read off the labeler's order
    pairs = [(order[i], order[j])
             for i in range(len(order)) for j in range(i + 1, len(order))]
    losses = []
    for better, worse in pairs:
        gap = score[better] - score[worse]  # two model scores, subtracted
        p = torch.sigmoid(gap)              # model: P(labeler prefers better)
        losses.append(-torch.log(p))        # low if the model agrees
        print(f"{better} over {worse}: gap {gap.item():+.1f}  "
              f"model says {p.item():.0%}  loss {losses[-1].item():.2f}")
    return torch.stack(losses).mean()

# INPUT 1, from the labeler: the order, best first. No numbers.
order = ["A", "B", "C"]

# INPUT 2, from the reward model: one score per answer. In real
# training score[a] = reward_model(prompt, answer_a); here we type them in.
score = {"A": torch.tensor(0.2, requires_grad=True),
         "B": torch.tensor(0.9, requires_grad=True),
         "C": torch.tensor(-0.5, requires_grad=True)}

loss = ranking_loss(order, score)
loss.backward()
print(f"loss {loss.item():.2f}")
for a in order:
    print(f"gradient on the score of {a}: {score[a].grad.item():+.2f}")
```

```text
A over B: gap -0.7  model says 33%  loss 1.10
A over C: gap +0.7  model says 67%  loss 0.40
B over C: gap +1.4  model says 80%  loss 0.22
loss 0.58
gradient on the score of A: -0.33
gradient on the score of B: +0.16
gradient on the score of C: +0.18
```

The labeler said A beats B and the model gave that 33%, so that pair has the largest loss; the loss for the prompt is the mean of the three, 0.58. The training is on pairs in one precise sense: the loss has one term per pair. The network itself never sees a pair; its input is always one prompt and one answer, and the pairing happens afterwards, on the scores. That is deliberate: a network that read two answers and said which is better could not score a single new answer, and a single score is what the RL loop needs.

![The ranking_loss listing next to its data path: the labeler's order (no numbers), the reward model's scores (one per answer), and the three pairs read off A > B > C, with B ringed as the worse answer in A over B and the better one in B over C](/assets/images/rl-primer-2-ppo-rlhf-dpo/reward-model-code.png)

_Follow B in both pairs: the worse answer in A over B, the better one in B over C. Its two pushes point opposite ways, and together they give its net gradient of +0.16._

For one pair, the derivative of the loss with respect to the better score is $$-(1 - P)$$ and with respect to the worse score $$+(1 - P)$$. Averaged over the three pairs, A's score gets -0.33, so this loss pushes it up; B's and C's are positive, so it pushes those down. B is pushed down although it beats C, because its excess lead over A outweighs its correct lead over C. In real training each score comes from `reward_model(prompt, answer)`, so the same `backward()` carries these gradients into the reward model's weights and its optimizer takes a step; here the scores are typed in, so the code stops at their gradients. This is ordinary supervised training on a fixed dataset: no sampling, no RL.

**After training** the same three answers might score 1.6, 0.3 and -1.9:

```python
trained = {"A": torch.tensor(1.6), "B": torch.tensor(0.3),
           "C": torch.tensor(-1.9)}
print(f"loss {ranking_loss(order, trained).item():.2f}")
```

```text
A over B: gap +1.3  model says 79%  loss 0.24
A over C: gap +3.5  model says 97%  loss 0.03
B over C: gap +2.2  model says 90%  loss 0.11
loss 0.13
```

Here is the same loss in an open-source reward-model trainer, Hugging Face's TRL ([`trl/trainer/reward_trainer.py:238-252`](https://github.com/huggingface/trl/blob/v0.11.4/trl/trainer/reward_trainer.py#L238-L252), the optional margin branch trimmed and re-wrapped to fit the page). The dataset is already stored as pairs:

```python
        rewards_chosen = model(
            input_ids=inputs["input_ids_chosen"],
            attention_mask=inputs["attention_mask_chosen"],
            return_dict=True,
        )["logits"]
        rewards_rejected = model(
            input_ids=inputs["input_ids_rejected"],
            attention_mask=inputs["attention_mask_rejected"],
            return_dict=True,
        )["logits"]
        ...
            loss = -nn.functional.logsigmoid(
                rewards_chosen - rewards_rejected
            ).mean()
```

`rewards_chosen` is our `score[better]` for a batch of pairs, and the last line is our `-torch.log(torch.sigmoid(gap))`, averaged. The labeler's order was used earlier, when the dataset was built: it decided which answer went into the `chosen` column.

Repeat this over many prompts, about 33,000 in InstructGPT, and the network can score an answer no person has seen. Then it is frozen. The reward model is trained first, in its own supervised run; only then does the policy's RL loop start. Keep this pair loss in mind; it comes back in DPO.

## RLHF: the PPO step with a reward model

Now the second half: RL against that reward model. It is the PPO step from before, with the rule replaced by the frozen reward model. In the code that is the `scorer` line, the line [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#produce-get-judged-adjust-and-the-loop-in-four-lines) named as the first that changes between methods. The expected score stays the critic's values, as in PPO; the leash will move from the loss into the rewards, below:

![One RLHF iteration as the same diagram. The scorer box is now the reward model, frozen and trained before on people's rankings. In the controller the reward of a token is minus beta times (old_lp - ref_lp), the leash on every token, plus the score on the last token. The actor update has no KL term, because the leash is in the reward. Everything else is as in the PPO diagram: three forward passes giving old_lp, ref_lp and values; adv and returns; the critic update; the weight copy.](/assets/images/rl-primer-2-ppo-rlhf-dpo/rlhf-flow.png)

_The same loop as [the PPO diagram](#one-ppo-iteration-with-numbers), with two changes, both in colour: the scorer is the reward model (pink), and the leash moves from the actor's loss into the reward (amber)._

```python
scores = reward_model(prompts, answers)   # [P, 1] frozen, trained before
```

This setup now has two networks that output one number each, with the different jobs in [the table above](#the-reward-model-one-training-step): the reward model reads the finished answer, was trained before this loop on people's rankings and stays frozen; the critic reads the answer only up to each token and trains during the loop on returns computed from the reward model's scores.

**So the reward model says how good this answer is, and the critic says what this policy usually gets from here: different inputs, targets and update schedules, which is why this setup keeps them as two networks.** A grader and a record of your marks make the same pair. The grader reads your essay and gives it 70. Whether 70 is good for you depends on your usual mark: great if you usually get 50, poor if you usually get 90. The grader is the reward model; it never changes during the loop. The record of your usual mark, updated after every essay, is the critic.

Follow the sky question through one iteration, in five stages.

**Stage 1.** The rollout copy writes answer A (sunlight has every colour in it, and the air bounces the blue around the most). The frozen reward model reads the prompt and the answer and returns one number, say 1.3 (illustrative; early in its training it gave this answer 0.2). As with the rule, that score sits on the last token.

**Stage 2.** The same three forward passes, with no gradients. The actor and the reference return their log-probabilities; the critic, at the first token, has read only the prompt and predicts 0.4: the return this policy usually gets on this question.

**Stage 3.** The controller computes the advantages. Leave the leash out for a moment: the only reward is the score of 1.3 on the last token, so the first token's return is 1.3 and its advantage 1.3 - 0.4 = +0.9.

Now put the leash back. A learned scorer can be fooled, so a leash matters more here; InstructGPT's recipe puts it in the reward, not the loss, a choice rather than a requirement. Every token's reward gets a signed adjustment: minus $$\beta$$ times its sampled log-ratio of actor to reference, which is usually a penalty but can come out positive. The last token also gets the score. With $$k_t = \log \pi_{\text{old}}(y_t \mid x, y_{<t}) - \log \pi_{\text{ref}}(y_t \mid x, y_{<t})$$ (a sampled KL estimate that verl calls k1; unlike Part 1's k3, it can be negative), and $$\beta = 0.02$$ in InstructGPT:

$$ r_t = -\beta k_t + \begin{cases} S & t = T \\ 0 & t < T \end{cases} \qquad G_t = S - \beta \sum_{u=t}^{T} k_u \qquad A_t = G_t - V_t $$

So a token's return $$G_t$$ is the score plus the adjustments from that token on, and the critic's target is that return, not 1.3 exactly. In verl this is one line of `apply_kl_penalty` ([`ray_trainer.py:78-117`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/ray_trainer.py#L78-L117)):

```python
    token_level_rewards = token_level_scores - beta * kld
```

Say answer A is 25 tokens long and its per-token estimates add up to 5.0, so the adjustments add up to -0.1. Keep the critic's illustrative 0.4 fixed (ours):

```python
R, V0, beta = 1.3, 0.4, 0.02      # reward model's score; critic; KL weight
# illustrative per-token KL estimates (log actor over reference, k1) for
# a 25-token answer; a sampled estimate can be negative
k = torch.tensor([0.3, -0.1, 0.3, 0.4, 0.1] * 5)
rewards = -beta * k               # every token's signed adjustment
rewards[-1] += R                  # the score sits on the last token
ret = rewards.flip(0).cumsum(0).flip(0)    # rewards from each token on
print(f"summed adjustments {rewards.sum() - R:+.3f}")
for name, G in (("without the leash", torch.tensor(R)),
                ("with the leash", ret[0])):
    A = G - V0
    print(f"{name:17s}  return {G:.3f}  A {A:+.3f}  "
          f"critic_loss {0.5 * A ** 2:.3f}  d/dV {-A:+.3f}")
```

```text
summed adjustments -0.100
without the leash  return 1.300  A +0.900  critic_loss 0.405  d/dV -0.900
with the leash     return 1.200  A +0.800  critic_loss 0.320  d/dV -0.800
```

With the leash, the first token's return is 1.3 - 0.1 = 1.2, and its advantage 1.2 - 0.4 = +0.8.

In the RLHF loop, which changes the PPO loop above, the actor's loss has no KL term, and the reference's log-probabilities are used only to build the rewards. The leash also changes form: Part 1's k3 was recomputed inside the loss, with its own gradient and $$\beta = 0.001$$; here k1 is computed once from the recorded log-probabilities, is a fixed number with no gradient, uses $$\beta = 0.02$$, and reaches the actor only through the returns and advantages. In the code, `old_lp - ref_lp` is $$k_t$$ and the `rewards` lines are $$r_t$$; the changed lines:

```python
rewards = -beta * (old_lp - ref_lp) * mask  # [P, 1, T] beta = 0.02
rewards += scores[..., None] * last_token(mask)  # + score on last token
...                                       # adv, returns, critic as before
for mini in split(prompts, answers, mask, adv, old_lp, parts=4):
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    ratio = exp(lp - mini.old_lp)                    # 1.0 at first update
    pg = -minimum(ratio * mini.adv, clip(ratio, 0.8, 1.2) * mini.adv)
    loss = masked_mean(pg, mini.mask)                # leash is in rewards
    loss.backward(); optimizer.step(); optimizer.zero_grad()
```

**Stage 4.** Two models train, exactly as before. The critic regresses onto the returns, so its value at the first token is pushed from 0.4 toward 1.2, not 1.3. The actor takes its clipped steps, weighted by the advantages. InstructGPT even started the critic from the reward model's weights: the same starting point, then different targets. Both had 6B parameters, for policies of every size up to 175B.

**Stage 5.** After all the updates, the weights are copied to the rollout copy; the prompts of this stage carry no human rankings. The reward model is called once, with no gradient: no gradient flows through it into the policy, and it does not learn during this stage. Copies in memory in this setup: 5 (sampler, actor, reference, critic, reward model). Trained during this iteration: 2 (actor, critic). The reward model was trained before, and stays frozen.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-2-ppo-rlhf-dpo/rlhf-step-poster.png">
  <source src="/assets/images/rl-primer-2-ppo-rlhf-dpo/rlhf-step.webm" type="video/webm">
  <source src="/assets/images/rl-primer-2-ppo-rlhf-dpo/rlhf-step.mp4" type="video/mp4">
</video>

_One RLHF iteration on the sky question: the reward model's 1.3 on the last token, the critic's first value 0.4, the advantage +0.9 without the leash and +0.8 with it, and the leash moving from the actor's loss into the two `rewards` lines. (1.5x speed)_

## The RLHF recipe and ChatGPT

Put the two halves together and you have the recipe as InstructGPT published it in 2022, here in simplified form, in three steps:

1. **Demonstrations, then supervised fine-tuning.** About 13k prompts with answers written by people. Ordinary fine-tuning; it gives the starting policy.
2. **Comparisons, then a reward model.** For about 33k prompts, a labeler ranks 4 to 9 answers, and the reward model learns from the pairs: the training step above. The reward model now approximates the rankings that about 40 labelers made under the paper's labeling instructions.
3. **PPO against the reward model.** The policy answers prompts with no human in the loop: the step above. The paper trains for 256k episodes, drawn from about 31k unique prompts. The paper's main models also mixed ordinary pretraining gradients into this step, which our sketch leaves out.

PPO, built in 2017 for robots and games, was not designed for language; its clip discourages any one update from moving the policy far. The result got attention: on the paper's own prompts, human raters preferred the answers of a 1.3B-parameter model trained this way over those of the 175B GPT-3, more than a hundred times larger. Later that year ChatGPT was trained, in the words of its [launch post](https://openai.com/index/chatgpt/), "using the same methods as InstructGPT, but with slight differences in the data collection setup".

![The RLHF recipe of InstructGPT (2022), simplified: 1, about 13k demonstrations and supervised fine-tuning; 2, about 33k prompts with 4 to 9 answers ranked, and a reward model trained with L = -log sigma(r(x, y_w) - r(x, y_l)); 3, PPO against the reward model on about 31k prompts; below, PPO (2017), the 1.3B model preferred over the 175B one, and ChatGPT (Nov 2022)](/assets/images/rl-primer-2-ppo-rlhf-dpo/rlhf-recipe.png)

The recipe has a known limit besides a scorer that can be fooled. People tend to prefer answers that agree with them, and a reward model learns that too ([arXiv 2310.13548](https://arxiv.org/abs/2310.13548)). A policy trained on that preference can learn to please, flattery included.

## DPO: why

That is a lot of machinery: people to rank answers, five large models in the setup shown, and a loop that generates text at every step. And it all starts from pairs: a person, or another model, compares two answers and picks one. RLHF turns those pairs into a reward model, then runs the whole loop against it.

In 2023 a paper on direct preference optimization, DPO ([arXiv 2305.18290](https://arxiv.org/abs/2305.18290)), asked whether all of that was necessary. If you already have pairs, a chosen answer and a rejected one, can you train on them directly? Yes: no separate reward model, no sampling during training and no RL loop, though it keeps a frozen reference. Zephyr-7B ([arXiv 2310.16944](https://arxiv.org/abs/2310.16944)) was aligned this way from 64k prompts with 4 answers each, scored by GPT-4, with no human labels, typically in two to four hours on 16 A100s.

![DPO, May 2023: a chosen and a rejected answer to the sky question go straight into the policy, while the reward model, the sampling loop, PPO and the critic are greyed out; a frozen reference stays. Below, Zephyr-7B: 64k prompts, 4 answers each scored by a stronger model, 16 GPUs, 2 to 4 hours](/assets/images/rl-primer-2-ppo-rlhf-dpo/dpo-why.png)

To see how, we go back to the clips question, now as a pair: chosen `48 + 24 = 72 #### 72`, rejected `48 + 24 = 96 #### 96`.

## DPO: the loss, and one update

Start from what RLHF is chasing: maximize the expected reward of answers sampled from the policy, while a KL penalty, weighted by $$\beta$$, keeps the policy close to the reference. Here $$\pi$$ is the policy, $$\pi_{\text{ref}}$$ the frozen reference, $$r$$ the reward, and $$\pi(y \mid x)$$ the probability of a whole answer $$y$$, the product of its token probabilities:

$$ \max_{\pi} \ \mathbb{E}_{y \sim \pi}\big[r(x, y)\big] - \beta \, \text{KL}\big(\pi \,\Vert\, \pi_{\text{ref}}\big) \tag{1} $$

Over all possible answer distributions, that objective has an exact best policy, written in closed form. It is a distribution, not a formula for network weights. Take the reference's probability of each answer and multiply it by $$e^{r/\beta}$$; then divide by a normalizer $$Z(x)$$, so that the probabilities add up to one. $$Z$$ depends only on the prompt:

$$ \pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \, \exp\big(r(x, y) / \beta\big) \tag{2} $$

Now turn that equation around: take the log of both sides and solve for the reward:

$$ r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) \tag{3} $$

In code, on a toy prompt with only three possible answers, so that every sum over answers is explicit (ours): one line for the objective (1), two for the best policy (2), and one for turning it around (3):

```python
# ours: one prompt with only 3 possible answers, so every sum is explicit
beta = 0.5
pi_ref = torch.tensor([0.5, 0.3, 0.2])    # pi_ref(y | x)
r = torch.tensor([1.0, 0.0, -1.0])        # r(x, y)

def objective(pi):                        # (1): E[r] - beta * KL(pi || ref)
    return (pi * r).sum() - beta * (pi * (pi / pi_ref).log()).sum()

w = pi_ref * torch.exp(r / beta)          # (2): reweight the reference
Z = w.sum()                               # Z(x), the normalizer
pi_star = w / Z                           # (2): the best policy
r_back = beta * (pi_star / pi_ref).log() + beta * Z.log()      # (3)

print("pi*      ", pi_star.numpy().round(3))
print("(1) at pi_ref, pi*, uniform:", [round(objective(q).item(), 3)
      for q in (pi_ref, pi_star, torch.full((3,), 1 / 3))])
print("(3) gives back r:", r_back.numpy().round(3))
```

```text
pi*       [0.919 0.075 0.007]
(1) at pi_ref, pi*, uniform: [0.3, 0.696, -0.035]
(3) gives back r: [ 1.  0. -1.]
```

Why (2) is the best: up to a term that does not depend on $$\pi$$, objective (1) equals $$-\beta \, \text{KL}(\pi \,\Vert\, \pi^*)$$, which is largest, zero, at $$\pi = \pi^*$$. The run illustrates it (the best policy scores higher than the reference or a uniform guess), and equation (3) recovers the reward exactly. With a real model the answers cannot be listed, so $$Z(x)$$ cannot be computed; the next step makes it cancel.

Recall the reward model's pair loss, with $$y_w$$ the chosen and $$y_l$$ the rejected answer:

$$ L = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big) \tag{4} $$

Put (3) into (4). In the difference, $$\beta \log Z(x)$$ appears twice and cancels. We do not know the best policy, so replace it with the policy we are training, $$\pi_\theta$$, and fit the preferences it implies to the observed pairs:

$$ L_{\text{DPO}} = -\log \sigma\Big(\beta \Big[\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big]\Big) \tag{5} $$

What is left is the reward model's pair loss, with each reward replaced by $$\beta$$ times the log-ratio of policy to reference. Nothing in it needs a reward model or a sample from the policy. So the policy is its own reward model: its implicit reward for an answer is $$\beta$$ times the log of how much more likely it makes that answer than the reference does, up to a term that depends only on the prompt.

![Equation (3) above the reward model's pair loss; each score replaced by beta log(pi_theta / pi_ref) of its answer gives L_DPO; below, the implicit reward and the policy labelled as its own reward model](/assets/images/rl-primer-2-ppo-rlhf-dpo/dpo-derivation.png)

### DPO in code

In code, an answer's log-probability is the sum of its real tokens' log-probabilities given its prompt (`seq_lp`). `ref_w` and `ref_l` are the reference's $$\log \pi_{\text{ref}}(y_w \mid x)$$ and $$\log \pi_{\text{ref}}(y_l \mid x)$$, computed once and cached; `lw` and `ll` the actor's $$\log \pi_\theta$$ of the same two answers; `m` the margin inside the sigmoid of (5); `N` the number of pairs. `beta` is the KL weight of (1): a larger one keeps the policy closer to the reference. The actor starts as a copy of the reference. It is DPO's own training loop, over a fixed dataset of pairs, with no generate, no scorer, no advantage and no sync (`logsigmoid(m)` is a numerically safer $$\log \sigma(m)$$):

```python
mask_w = response_mask(chosen)            # [N, T] 1 = answer token, 0 = pad
mask_l = response_mask(rejected)          # [N, T]
with no_grad():                           # cached once; pairs never change
    ref_w = seq_lp(reference, prompts, chosen, mask_w)    # [N] summed
    ref_l = seq_lp(reference, prompts, rejected, mask_l)  # [N] summed
for mini in split(prompts, chosen, rejected, mask_w, mask_l, ref_w, ref_l,
                  parts=4):               # a fixed dataset; no generation
    lw = seq_lp(actor, mini.prompts, mini.chosen, mini.mask_w)  # with grad
    ll = seq_lp(actor, mini.prompts, mini.rejected, mini.mask_l)
    m = beta * ((lw - mini.ref_w) - (ll - mini.ref_l))  # [..] margins
    loss = -logsigmoid(m).mean()          # beta = 0.1 in our example
    loss.backward(); optimizer.step(); optimizer.zero_grad()

def seq_lp(model, prompts, answers, mask):  # log p(answer | prompt)
    return (model.log_prob(prompts, answers) * mask).sum(-1)
```

The loss in verl's ecosystem lives in the SPIN recipe of the separate [verl-recipe](https://github.com/verl-project/verl-recipe) repository ([`spin/core_algos.py:131-158`](https://github.com/verl-project/verl-recipe/blob/21892b92/spin/core_algos.py#L131-L158), trimmed and re-wrapped to fit the page):

```python
def compute_online_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
    reference_free: bool = False,
) -> torch.Tensor:
    ...
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    ...
    logits = pi_logratios - ref_logratios

    if loss_type == "sigmoid":
        losses = -F.logsigmoid(beta * logits) * (1 - label_smoothing) \
            - F.logsigmoid(-beta * logits) * label_smoothing
    ...
    return losses.mean()
```

With the defaults the loss is one line, `-F.logsigmoid(beta * logits)`, where `logits` is the margin before the factor $$\beta$$, grouped per model instead of per answer. It is called online because its recipe makes its own pairs during training, sampling two answers from the current policy and scoring both ([`spin/core_algos.py:59-128`](https://github.com/verl-project/verl-recipe/blob/21892b92/spin/core_algos.py#L59-L128)); the loss is the same for a fixed dataset.

**One DPO update, in five stages.**

1. **No rollout, no reward function.** The batch comes straight from a fixed dataset of pairs: chosen `48 + 24 = 72 #### 72`, rejected `48 + 24 = 96 #### 96`.
2. **The frozen reference** reads both answers, with no gradients, and adds up the log-probabilities of their tokens. Say the shared start `48 + 24 =` sums to -1.8 in both; the rest adds -1.4 (chosen, total -3.2) and -2.3 (rejected, total -4.1). They never change, so they are computed once.
3. **The policy** reads the same answers, gradients on. On the very first step it is still a copy of the reference, both log-ratios are zero, and the loss is log 2, about 0.69. A few hundred steps later, say the shared start is -1.7 and the rests -1.1 and -3.0: totals -2.8 (0.4 above the reference) and -4.7 (0.6 below).
4. **Loss and gradient.** The margin is $$m = \beta \,[(+0.4) - (-0.6)] = 0.1$$, with $$\beta = 0.1$$ for this toy example. The derivative of $$-\log \sigma(m)$$ with respect to $$m$$ is $$-\sigma(-m)$$, and $$m$$ contains the chosen answer's log-probability times $$+\beta$$ and the rejected one's times $$-\beta$$:

```python
# -3.2, -4.1
ref_c, ref_r = torch.tensor([-1.8 - 1.4]), torch.tensor([-1.8 - 2.3])
beta = 0.1
loss = compute_online_dpo_loss(ref_c, ref_r, ref_c, ref_r, beta)
print(f"step 0 loss {loss.item():.4f}  log 2 = {math.log(2):.4f}")

pol_c = torch.tensor([-1.7 - 1.1], requires_grad=True)  # -2.8
pol_r = torch.tensor([-1.7 - 3.0], requires_grad=True)  # -4.7
loss = compute_online_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta)
loss.backward()
m = beta * ((pol_c - ref_c) - (pol_r - ref_r))
print(f"margin {m.item():.2f}  sigmoid {torch.sigmoid(m).item():.3f}  "
      f"loss {loss.item():.3f}")
print(f"d loss / d logp chosen {pol_c.grad.item():+.4f}  "
      f"rejected {pol_r.grad.item():+.4f}")
print(f"implicit rewards: chosen {beta * (pol_c - ref_c).item():+.2f}  "
      f"rejected {beta * (pol_r - ref_r).item():+.2f}")
```

```text
step 0 loss 0.6931  log 2 = 0.6931
margin 0.10  sigmoid 0.525  loss 0.644
d loss / d logp chosen -0.0475  rejected +0.0475
implicit rewards: chosen +0.04  rejected -0.06
```

$$\sigma(-0.1) = 0.475$$, so the chosen answer's summed log-probability gets $$-0.1 \times 0.475 \approx -0.048$$, and each of its tokens the same: a push up. Each token of the rejected answer gets +0.048, a push down. The shared start `48 + 24 =` gets both, so its direct pushes cancel; the direct push lands only on the tokens after it. The implicit rewards, $$\beta$$ times each log-ratio, are +0.04 and -0.06; their difference is the margin.

Stage 5 has **no sync**: there is no sampler. The next batch is simply the next pairs from the dataset.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-2-ppo-rlhf-dpo/dpo-step-poster.png">
  <source src="/assets/images/rl-primer-2-ppo-rlhf-dpo/dpo-step.webm" type="video/webm">
  <source src="/assets/images/rl-primer-2-ppo-rlhf-dpo/dpo-step.mp4" type="video/mp4">
</video>

_One DPO update: no rollout copy, reward function or critic; the pair goes from the dataset to the frozen reference (sums -3.2 and -4.1, cached) and to the policy (-2.8 and -4.7); margin 0.1, loss 0.64; no weight sync, only the next pairs. (1.25x speed)_

What DPO removes: the sampler and the generation it does, the scorer, the reward model, the critic, the advantage and the sync. What it keeps: the pairs, the trainable policy and a frozen reference. Copies in memory: 2 (actor, reference, whose numbers can even be precomputed). Trained: 1. What it costs: with no sampling during training, it cannot explore beyond its data. Where it is used: preference tuning on a small budget. An online variant, such as the recipe above, samples two answers from the current policy, scores them with a reward function or a judge, calls the better one chosen and applies the same loss, which brings back the rollout copy, a scorer and the sync.

## The timeline

Now the history, in the order it happened:

| Year | What appeared | Where the feedback comes from | How it becomes an update |
|---|---|---|---|
| 2017 | PPO | a game or a simulated robot | the clipped update, run with a critic |
| 2019-2020 | language models trained with PPO against a reward model learned from people, on style continuation and summarization ([Ziegler et al.](https://arxiv.org/abs/1909.08593), [Stiennon et al.](https://arxiv.org/abs/2009.01325)) | a reward model | PPO with a critic |
| 2022 | RLHF at scale: InstructGPT, then ChatGPT | a reward model learned from rankings | PPO with a critic |
| 2023 | DPO | ranked pairs, used directly | a pair loss; dropped the reward model and the sampling loop |
| 2024 | GRPO (DeepSeekMath) | a reward model | the clipped update with the group mean; kept the sampling loop, dropped the critic |
| 2025 | DeepSeek-R1-Zero | rules | GRPO |
| 2025 | the released DeepSeek-R1 | rules for reasoning prompts, learned reward models for general ones, in its final stage | GRPO |

RLHF with PPO, the recipe behind InstructGPT and ChatGPT, needs people to write demonstrations and to rank answers, five large models in memory in the setup this post showed, and a loop that generates text at every step. **So the 2022 setup had the most parts, and each later method dropped a different one: DPO the reward model and the sampling loop, GRPO the critic.**

This series did not follow those dates. [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/) started with the fewest parts, a group and a rule, and this part added one part at a time, the critic and then the reward model, because each part is easiest to understand right after you have seen the problem it fixes. Then DPO showed a different way out: no sampling loop at all.

![A timeline from 2017 to 2025: PPO; PPO on language models with a learned reward model; RLHF with PPO (InstructGPT, ChatGPT), tagged the most parts, with five models in memory; DPO, with the reward model and the sampling loop struck out; GRPO, with the critic struck out; R1-Zero with two rules and the released R1. Under it, the order of this series](/assets/images/rl-primer-2-ppo-rlhf-dpo/timeline.png)

## Comparison and cheat sheet

Every method in this series makes three choices.

**Where the feedback comes from:** a rule, which checks exactly what it tests and nothing else; a reward model, which learns to approximate people's preferences; or a judge model.

**How the score becomes an update.** GRPO compares each answer with its group; PPO, as it is usually run, compares each token's outcome with a critic's prediction. Both use PPO's clipped step and a reference, in the loss (Part 1's GRPO loop) or in the reward (the RLHF loop). These choices are independent of the feedback: GRPO was first published with a learned reward model, and RLHF does not have to use PPO. DPO needs no separately supplied score and computes no advantages.

**The cost.** Sampling during training adds substantial cost at every step. DPO avoids generation and scoring during optimization, but its pairs still have to be produced and labelled.

| Recipe in this series | Feedback | Expected score | Networks besides the policy | Copies in memory / trained |
|---|---|---|---|---|
| GRPO, as in DeepSeek-R1-Zero | a rule | the group's mean, one value per answer (the advantage, score minus mean, is then divided by the group's std) | none | 3 / 1 |
| PPO, as usually run (the math example) | a rule | the critic's value, per token | critic | 4 / 2 |
| RLHF, as in InstructGPT | a reward model | the critic's value, per token | critic, reward model | 5 / 2 |
| DPO | pairs, labelled before training | none: no score, no advantage | none (a frozen reference) | 2 / 1 |

The counts are for the setups shown, with a separate sampler and reference; a sampler can share weights with the actor, a reference can be dropped, and a critic can share a backbone with the actor, which also changes how both train.

**So GRPO, PPO and RLHF are one loop whose main differences are two lines, where the score comes from and where the expected score comes from (PPO and RLHF also train the critic, and RLHF moves the leash into the rewards); DPO is a different loop with no score and no expected score at all.**

**How to choose**, as a starting point to be checked by measuring. If a program can check the answer, try GRPO, on prompts where the sampled answers get different scores. If you can afford only one answer per prompt, a critic is the usual way to get an expected score. If all you have is pairs, try DPO. And if no rule can check the quality you care about and you want to train on the model's own samples, you need a scorer: a learned reward model, or a judge model. Real systems mix them: in the final stage of the released DeepSeek-R1, rules scored reasoning prompts and learned reward models scored general ones.

**The cheat sheet**: for each part, the problem it solves, its price, and where it is used.

| Part | Problem it solves | What you pay | Where it is used |
|---|---|---|---|
| group mean (GRPO) | an expected score with no extra network | several answers per prompt; with one score per answer, one advantage for every token of it | reasoning models on tasks a rule can check |
| critic (PPO as usually run) | one answer per prompt; an expectation that changes along the answer; predictions from any point when rewards arrive along the way | a second network, which can be hard to train when the score comes only at the end | RLHF as run in 2022; long multi-step tasks |
| reward model (RLHF) | scores for answers no rule can check | people to rank; a scorer that can be fooled; a policy that can learn to please | general quality: helpful, clear, polite |
| DPO | the same pairs with no sampling loop and no reward model | no online exploration | preference tuning on a small budget |

In our examples the task's score came only at the end, apart from RLHF's small per-token adjustments. [Part 3](/2026/12/rl-primer-3-from-games-to-agents/), GAE, from Games to Agents, turns on rewards along the way, explains GAE in its general form, and follows PPO to where it came from, games and robots, and then to agents.

## Sources

- [verl](https://github.com/verl-project/verl), pinned here at [`3fdf2b5488`](https://github.com/verl-project/verl/tree/3fdf2b5488): [`core_algos.py`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py) for GAE; [verl-recipe](https://github.com/verl-project/verl-recipe) for the online DPO loss
- [PPO, arXiv 1707.06347](https://arxiv.org/abs/1707.06347); [GAE, arXiv 1506.02438](https://arxiv.org/abs/1506.02438); [VinePPO, arXiv 2410.01679](https://arxiv.org/abs/2410.01679)
- RLHF: [InstructGPT, arXiv 2203.02155](https://arxiv.org/abs/2203.02155); [TRL reward trainer, v0.11.4](https://github.com/huggingface/trl/blob/v0.11.4/trl/trainer/reward_trainer.py); [RLAIF, arXiv 2309.00267](https://arxiv.org/abs/2309.00267); [sycophancy, arXiv 2310.13548](https://arxiv.org/abs/2310.13548)
- DPO: [Direct Preference Optimization, arXiv 2305.18290](https://arxiv.org/abs/2305.18290); [Zephyr, arXiv 2310.16944](https://arxiv.org/abs/2310.16944)
- GRPO and R1: [DeepSeekMath, arXiv 2402.03300](https://arxiv.org/abs/2402.03300); [DeepSeek-R1, arXiv 2501.12948](https://arxiv.org/abs/2501.12948)

The numbers printed in this post (the critic's advantages and losses, the returns and advantages of the PPO example, the critic's loss 0.18 and the logit gradient -0.37, the reward-model losses 1.10, 0.40, 0.22 and 0.58 and score gradients -0.33, +0.16 and +0.18, the RLHF returns 1.3 and 1.2 and advantages +0.9 and +0.8, and the DPO margin 0.1, sigmoid 0.525 and loss 0.644) come from running the snippets with PyTorch 2.11 on CPU. Their inputs (the critic values, the probabilities, the reward-model scores, the KL estimates and the DPO log-probabilities) are illustrative. The loop listings are pseudocode. The verl excerpt is from verl at commit `3fdf2b5488`; the online DPO loss is from verl-recipe's `spin/core_algos.py` at commit `21892b92`; the reward-model trainer is from TRL v0.11.4.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
