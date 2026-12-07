---
title: "The RL Primer You'll Finally Understand, Part 1: GRPO and DeepSeek-R1"
list_title: "The RL Primer, Part 1: GRPO and DeepSeek-R1"
date: 2026-12-05 22:01:00 -0800
categories: [Machine Learning, Reinforcement Learning]
tags: [rl-primer, pytorch, reinforcement-learning, grpo, deepseek-r1, verl, post-training]
math: true
image:
  path: /assets/images/rl-primer-1-grpo-deepseek-r1/hero.png
  alt: "The RL Primer You'll Finally Understand, Part 1: GRPO and DeepSeek-R1. The loop: eight sampled answers scored 1 0 0 1 0 0 1 0, advantages around the group mean 0.375, the trained actor, a frozen reference on a KL leash, and the weight sync to the sampler."
---

> **The series**
> 1. GRPO and DeepSeek-R1 (this post)
> 2. [PPO, RLHF, DPO](/2026/12/rl-primer-2-ppo-rlhf-dpo/)
> 3. [GAE, from Games to Agents](/2026/12/rl-primer-3-from-games-to-agents/)
> 4. [Training an Agent with RL: ReTool and DeepSWE](/2026/12/rl-primer-4-training-an-agent-with-rl/)
> 5. [Scaling the Loop](/2026/12/rl-primer-5-scaling-the-loop/)
> 6. [How a Reasoning Model Is Trained: DeepSeek-R1 and On-Policy Distillation](/2026/12/rl-primer-6-reasoning-model-end-to-end/)
> 
> Videos: [the RL Primer playlist](https://www.youtube.com/playlist?list=PLeIRgjzoRB9k). All parts: [posts tagged rl-primer](/tags/rl-primer/).
{: .prompt-info }

{% include embed/youtube.html id='SFqPPQ7K-Sg' %}

RL papers read like another language to me. I can read a PyTorch training loop without thinking about it, but a page of policy-gradient notation takes me a long time, and most of it turns out to be a few dozen lines of code once you find them. So this series translates: it takes one question, how can a language model learn from a score instead of from an answer to copy, and builds the answer one line of code at a time. This first part builds GRPO, the training loop behind DeepSeek-R1. Every formula is stated once with its symbols named, and the code that implements it follows. You only need to know how a language model is trained and what fine-tuning is.

We will not take the methods in the order they were invented. The setup that popularized reinforcement learning for language models, in 2022, was the one with the most parts: the recipe behind ChatGPT. That recipe is RLHF, reinforcement learning from human feedback. Later methods each dropped a different part: DPO, direct preference optimization, dropped the reward model (a network trained to score answers) and the sampling loop; GRPO dropped the critic (a second network that predicts the expected score). This series starts with the fewest parts and adds one at a time, so that every part arrives as the answer to a problem you have just seen. [Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/) adds the critic, the reward model and DPO, and its [timeline](/2026/12/rl-primer-2-ppo-rlhf-dpo/#the-timeline) puts everything back in historical order.

Where real code helps, I point at [verl](https://github.com/verl-project/verl), an open-source framework that runs this loop at scale, pinned at commit [`3fdf2b5488`](https://github.com/verl-project/verl/tree/3fdf2b5488); other frameworks have the same steps. Code labelled "ours" is a sketch written for this post.

## Eight answers, one number each

We follow one prompt the whole way, a math question from the GSM8K dataset: *Natalia sold clips to 48 of her friends in April, and then half as many in May. How many clips did she sell altogether?* Forty-eight plus twenty-four: 72.

Say a language model answers it eight times (an illustrative group, ours). Three answers say 72; five say something else. The prompt asks the model to finish with `####` and the final number, and a short Python function compares that number with the right answer, which is stored with the question and never shown to the model. It returns 1 if they match and 0 if not. This is verl's scorer ([`verl/utils/reward_score/gsm8k.py:20-72`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/utils/reward_score/gsm8k.py#L20-L72), trimmed to the strict path and re-wrapped to fit the page):

```python
def extract_solution(solution_str, method="strict"):
    ...
        solutions = re.findall("#### (\\-?[0-9\\.\\,]+)", solution_str)
        ...
            final_answer = solutions[-1].replace(",", "").replace("$", "")
    ...
    return final_answer

def compute_score(solution_str, ground_truth, method="strict",
                  format_score=0.0, score=1.0):
    answer = extract_solution(solution_str=solution_str, method=method)
    if answer is None:
        return 0
    else:
        if answer == ground_truth:
            return score
        else:
            return format_score
```

```python
# right
print(compute_score("48 / 2 = 24 in May. 48 + 24 = 72 #### 72", "72"))
# wrong
print(compute_score("48 + 24 = 96 #### 96", "72"))
# no '####': no answer found
print(compute_score("She sold 72 clips.", "72"))
```

```text
1.0
0.0
0
```

Eight answers, one number each. That is all the signal there is. The rest of this post is how those numbers become a weight update.

## Why fine-tuning is not enough

Start with what you already know. A language model is pretrained on a large part of the internet, so it learns to continue text. Then it is fine-tuned on examples: a prompt, and a target answer to imitate. This supervised fine-tuning (SFT) is imitation; in this post "fine-tuning" means SFT.

In symbols: $$x$$ is the prompt, $$y_t$$ the token at position $$t$$ of the written target answer, $$y_{<t}$$ the tokens before it, and $$T$$ the number of answer tokens. $$\pi_\theta(y_t \mid x, y_{<t})$$, pi with the model's weights theta, is the probability the model gives token $$y_t$$, given the prompt and the tokens before it. Supervised fine-tuning minimizes minus the log-probability of each target token, averaged over the answer's tokens:

$$ L_{\text{SFT}} = -\frac{1}{T} \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}) \qquad y \text{ the written target} $$

In code you know this loss as one call, `F.cross_entropy(logits, target)`; the formula is that call written out. A loss compares a prediction with a training target, and both are in this formula. The prediction is $$\pi_\theta(\cdot \mid x, y_{<t})$$: the model's probability for every token of the vocabulary at position $$t$$. The target is $$y_t$$: the token the written answer has there. $$\pi_\theta(y_t \mid x, y_{<t})$$ puts the two together: the one probability, out of the whole prediction, that belongs to the target token. For the clips question the example might be `48 / 2 = 24, 48 + 24 = 72 #### 72`, and every one of its tokens is a target.

![One fine-tuning example: the clips question and its written target as tokens. At the last position the model predicts a probability for every token (illustrative: 72 at 0.62, 24 at 0.18, 96 at 0.12, other 0.08); the loss picks the one for the written token, 72. Beside it the loss formula and loss = F.cross_entropy(logits, target).](/assets/images/rl-primer-1-grpo-deepseek-r1/imitation.png)

_The bar chart is the prediction at the last position: of its four probabilities, the loss uses only the one for the written token, 72._

The formula hides two steps. The model does not output probabilities: at each position it outputs one raw score per vocabulary token, a **logit**, and a **softmax** turns those into probabilities that sum to 1; that is the $$\pi_\theta$$ of the formula. Then the formula applies: pick the probability of the written token, take its log, and take minus the mean over the positions (ours, with numbers small enough to read):

```python
import torch
import torch.nn.functional as F

# One answer of 3 tokens and a vocabulary of 4 tokens (ours, tiny on
# purpose). At each position the model reads the prompt x and the tokens
# before it, and outputs one raw score per vocabulary token: the logits.
logits = torch.tensor([[2.0, 0.5, 0.1, -1.0],   # position t = 1
                       [0.2, 1.5, 0.3, 0.0],    # position t = 2
                       [0.0, 0.1, 0.2, 2.5]])   # position t = 3    [T, V]
# The actual training values: the id of the written token at each position.
target = torch.tensor([0, 1, 3])                # y_t                [T]

# 1. softmax turns each row of logits into probabilities. This is the
#    prediction: one probability for every vocabulary token, per position.
probs = F.softmax(logits, dim=-1)               # [T, V], each row sums to 1
# 2. This line connects prediction and target: from row t of the
#    prediction, take the entry at column target[t]. It is the probability
#    the model predicted for the token that was actually written.
p_target = probs[torch.arange(3), target]       # [T] pi(y_t | x, y_<t)
# 3. log, then minus the mean over the T positions: the formula
loss = -torch.log(p_target).mean()

for t in range(3):
    row = "  ".join(f"{v:.3f}" for v in probs[t].tolist())
    print(f"t={t + 1}  prediction [{row}]  target id {target[t].item()}"
          f"  -> picked {p_target[t].item():.3f}")
print("log pi(y_t)", [round(v, 3) for v in torch.log(p_target).tolist()])
print(f"L_SFT           {loss.item():.4f}")
# steps 1 to 3 in one call: this is all that "cross-entropy" is
print(f"F.cross_entropy {F.cross_entropy(logits, target).item():.4f}")
```

```text
t=1  prediction [0.703  0.157  0.105  0.035]  target id 0  -> picked 0.703
t=2  prediction [0.152  0.557  0.168  0.124]  target id 1  -> picked 0.557
t=3  prediction [0.064  0.071  0.079  0.786]  target id 3  -> picked 0.786
log pi(y_t) [-0.352, -0.586, -0.241]
L_SFT           0.3933
F.cross_entropy 0.3933
```

At position 1 the written answer has token 0, so the loss uses 0.703 and ignores the other three. **The line `p_target = probs[torch.arange(3), target]` is the only place where the prediction and the training target meet: for every position it looks up the probability the model predicted for the token that was actually written.** The log and the mean only reduce those picked probabilities to one number. Each piece of the formula is one line of the code:

| In the formula | In the code | What it is |
|---|---|---|
| $$\pi_\theta(\cdot \mid x, y_{<t})$$ | `probs = F.softmax(logits, dim=-1)` | the model's probabilities for every vocabulary token at position $$t$$ |
| $$\pi_\theta(y_t \mid x, y_{<t})$$ | `p_target = probs[torch.arange(3), target]` | prediction meets target: the one probability that belongs to the written token |
| $$\log$$ | `torch.log(p_target)` | 0 when the model was certain of the written token, very negative when it gave it little probability |
| $$-\frac{1}{T} \sum_t$$ | `-(...).mean()` | minus the mean over the answer's positions |

**Where cross-entropy comes in.** It is not a second loss: cross-entropy is the name of exactly this quantity, and `F.cross_entropy(logits, target)` does the softmax, the pick, the log and the mean in one call, which is why the last two printed numbers agree. It takes logits because doing the softmax and the log together is numerically safer.

**Why a masked mean.** A training batch holds answers of different lengths in one rectangular tensor, the shorter ones filled up with padding tokens, which must not count. A mask marks real tokens with 1 and padding with 0, and the masked mean divides the sum of the real entries by their number (ours):

```python
import torch

# log pi(y_t) for two answers in one batch. The second answer has only
# 2 tokens, so it is padded to length 3; the pad's entry is a filler.
lp = torch.tensor([[-0.3, -0.5, -0.1],
                   [-0.4, -0.2, -9.0]])        # [2, T], -9.0 sits on a pad
mask = torch.tensor([[1., 1., 1.],
                     [1., 1., 0.]])            # 1 = answer token, 0 = pad

def masked_mean(x, mask):                      # mean over real tokens only
    return (x * mask).sum() / mask.sum()

print(f"plain mean  {-lp.mean().item():.3f}   the pad counts as a token")
print(f"masked mean {-masked_mean(lp, mask).item():.3f}   5 real tokens")
```

```text
plain mean  1.750   the pad counts as a token
masked mean 0.300   5 real tokens
```

The rest of this post uses a compact batch form: `F.log_softmax` is the softmax and the log in one step, and `.gather` is the pick. Together they give `lp`, the $$\log \pi_\theta(y_t \mid x, y_{<t})$$ per answer token that `log_prob(prompts, answers)` returns in the training loop below. On one made-up answer of 4 positions, the last one padding (ours):

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
# ours: the model's logits at 4 answer positions, each computed from the
# prompt x and the tokens before it; vocabulary of 10
logits = torch.randn(1, 4, 10, requires_grad=True)  # [1, T, V]
answers = torch.tensor([[3, 1, 4, 0]])     # [1, T] y_t, the written target
mask = torch.tensor([[1., 1, 1, 0]])       # 1 = answer token, 0 = pad

def masked_mean(x, mask):                  # mean over real answer tokens
    return (x * mask).sum() / mask.sum()

# what log_prob(prompts, answers) returns: log pi(y_t | x, y_<t)
lp = F.log_softmax(logits, -1).gather(-1, answers[..., None])[..., 0]
loss = -masked_mean(lp, mask)              # L_SFT
real = mask.bool()                         # the same loss, as you know it
ce = F.cross_entropy(logits[real], answers[real])
print(f"L_SFT {loss.item():.4f}   cross_entropy {ce.item():.4f}")
```

```text
L_SFT 2.6572   cross_entropy 2.6572
```

That loss has three limits.

**1. It needs a written target for everything you want to teach.** For step-by-step reasoning that means thousands of solutions written out, in whatever style their writers happened to use. Checking is far cheaper than writing: our checker is the short function above.

**2. The loss never looks at what the model itself would write.** It asks one thing: how much probability did you put on these exact tokens? Take three answers to the clips question:

| Answer | Correct? | Does the fine-tuning loss see it? |
|---|---|---|
| the example: `48 / 2 = 24, 48 + 24 = 72 #### 72` | yes | yes: the loss is computed on its tokens |
| the model's own, in other words: `half of 48 is 24; 48 + 24 = 72 #### 72` | yes | no: training on the example pulls the model toward the example's wording instead |
| the model's own, wrong: `48 x 2 = 96 #### 96` | no | no: nothing pushes on it directly |

The model's own wrong answers lose probability only as a side effect: the probabilities at a position sum to 1, so where the example's token differs from theirs, raising the example's token lowers theirs.

**3. It can only show the model solutions someone already wrote.** A check can reward any solution that works, including reasoning nobody wrote down. The model at the end of this post, [DeepSeek-R1-Zero](#deepseek-r1-and-the-switches), had no fine-tuning on reasoning examples: its RL started directly from the pretrained model.

A halfway step fine-tunes on the model's own answers that pass the check. It works, but the check only chooses targets, and the wrong answers still teach nothing.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-1-grpo-deepseek-r1/three-limits-poster.png">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/three-limits.webm" type="video/webm">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/three-limits.mp4" type="video/mp4">
</video>

_The three limits in turn, then the halfway step, where the checker only chooses targets and the wrong answers fall into "not learned from". (1.25x speed)_

**In short: the training signal of fine-tuning is "match these tokens", never "was your answer right?". From the example the model learns to write `72` at that place after this prompt. Whether the model's own answer to the question would be right or wrong never enters the gradient: getting it right earns no extra push, and getting it wrong earns no penalty.**

What would it take to learn from the check itself?

## Produce, get judged, adjust, and the loop in four lines

A check is not a target to copy. It is a judgment about something the model itself produced. To learn from it, the model has to produce answers, have them judged, and shift toward the ones that were judged better.

Produce, get judged, adjust: that is reinforcement learning (RL). It answers all three limits: the model learns from its own answers, any wording that passes the check counts, and wrong answers get pushed too. RL is best known from games: an agent makes a move, the game gives points, and the agent shifts toward the moves that scored. Here the agent is the language model, a move is the next token, and the points come once, at the end of the answer.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-1-grpo-deepseek-r1/rl-loop-poster.png">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/rl-loop.webm" type="video/webm">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/rl-loop.mp4" type="video/mp4">
</video>

_Produce, judge, adjust: eight answers scored 1 0 0 1 0 0 1 0. For a language model the move is the next token and the points are one score at the end of the answer, applied to every token of the answer and none of the prompt, up for a right answer, down for a wrong one. (1.25x speed)_

In code, the loop is four lines. Generate several answers to each prompt, sampled at temperature 1: each token is drawn from the model's own probabilities, so the attempts differ and there is something to compare (temperature 0 would always pick the most likely token). Score them. Update the model. And copy the new weights to the copy of the model that generates (ours):

```python
answers = sampler.generate(prompts, n=8)  # [P, 8, T] 8 answers per prompt
scores = scorer(prompts, answers)         # [P, 8] one number each: 1 or 0
update(actor, prompts, answers, scores)   # how? the next sections
sampler.load_weights(actor)               # the sampler gets the new weights
```

`P` is the number of prompts in the batch, 8 the answers per prompt and `T` the tokens per answer. `scorer` runs a check like `compute_score` on each answer. There are two copies of the same network, starting from the same weights. `sampler` only generates text, so it can run on an inference engine such as vLLM, which is built for fast generation. `actor` is the copy that is trained (verl's name): it holds the gradients and the optimizer state. The update never touches the sampler, so after it the two copies disagree until the last line copies the actor's weights across.

Two counts come back in every section: the copies of the model held in memory in the setup shown, and the copies trained, meaning the ones that get gradients. Here they are 2 (sampler, actor) and 1 (actor). The sampler's weights change too, but it is never trained: at the sync it receives a copy of the actor's weights.

The loop listings in this post are pseudocode: `exp`, `minimum` and `clip` act element by element, `no_grad` turns gradients off as `torch.no_grad` does, and verl's extra safeguards are left out. The second line, `scorer`, is the first of the lines that change from method to method: in [Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/) a trained reward model takes its place. The third line is the subject of this whole part: how does a 1 or a 0 become an update?

## The vocabulary

RL has its own words for these things, and they map onto a language model in a slightly surprising way:

| RL term | In a language model | In our code |
|---|---|---|
| policy | the model being trained; its probability for a token is written $$\pi_\theta$$ (pi, with weights theta) | `actor`, the copy of the policy we train |
| state | the prompt plus every token generated so far | |
| action | the next token | |
| episode | one complete answer | one answer in `answers` |
| trajectory, or rollout | the record of one answer: the prompt, the sampled tokens, the reward | `answers` and what we compute from them |
| reward | one number for the whole answer; verl stores it on the answer's last token and 0 on every other token | `scores` |

Storing the reward on the last token is only where it is kept: when we form the loss, the whole answer receives it. In this part the reward is always one number for a whole answer; other setups also give rewards along the way. verl calls the sampler's copy the rollout.

## From fine-tuning to the advantage

So how does one number become an update? The score cannot be the loss itself. The path from the weights to the score goes through sampling, a discrete choice with no derivative, and through a Python function, so `score.backward()` has nothing to flow through. What we can differentiate is the probability the model gave to the tokens it wrote. So start from the fine-tuning loss $$L_{\text{SFT}}$$ above and make two changes. The text is the model's own sampled answer. And each answer's term is multiplied by its score $$S$$:

$$ L = -S \, \frac{1}{T} \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}) \qquad y \text{ sampled from the model} $$

For our eight answers: the three correct ones have score 1, so the model is fine-tuned on them. The five wrong ones have score 0, so they are ignored. That is a valid way to learn: it is the classic score-weighted method known as REINFORCE, published in 1992, except that REINFORCE adds up the answer's log-probabilities instead of averaging them. Why it works, which you can skip: the goal is to raise the expected score of sampled answers, and although sampling cannot be differentiated, the gradient of that expectation equals the expected score times the gradient of the answer's log-probability,

$$ \nabla_\theta \, \mathbb{E}_{y \sim \pi_\theta}\big[S(y)\big] = \mathbb{E}_{y \sim \pi_\theta}\big[S(y) \, \nabla_\theta \log \pi_\theta(y \mid x)\big] $$

with $$\log \pi_\theta(y \mid x)$$ the sum of the answer's token log-probabilities. The loss above is a sample of the right-hand side, written so that autograd computes it. In code, with the mask and the score-weighted loss (ours):

```python
answers = sampler.generate(prompts, n=8)  # [P, 8, T] padded to longest answer
mask = response_mask(answers)             # [P, 8, T] 1 = answer token, 0 = pad
scores = scorer(prompts, answers)         # [P, 8] 1 or 0
lp = actor.log_prob(prompts, answers)     # [P, 8, T] answer tokens only
loss = -masked_mean(scores[..., None] * lp, mask)  # score on all its tokens
loss.backward(); optimizer.step(); optimizer.zero_grad()
sampler.load_weights(actor)

def masked_mean(x, mask):                 # mean over real answer tokens
    return (x * mask).sum() / mask.sum()
```

`actor.log_prob` runs one forward pass of the actor over each prompt and its answer and returns `lp`, the $$\log \pi_\theta(y_t \mid x, y_{<t})$$ of every written token. `scores[..., None]` turns `[P, 8]` into `[P, 8, 1]`, so an answer's one score multiplies each of its `T` tokens. `masked_mean` plays the part of $$\frac{1}{T} \sum_t$$, but averages over every real token of the whole batch at once, so a long answer weighs more in total than a short one; this is verl's default, and [the switches](#the-switches-one-line-each) come back to it. `backward` computes gradients for the actor's weights only, `optimizer.step()` changes them, and the last line copies them to the sampler.

Its weakness is noise. Part of the score is about the question: on an easy question most answers score high, whatever the model wrote. Only the rest is about this particular answer. If we weight by the whole score, the easy-question part pushes up everything the model happened to write, and the useful part is hard to see under it.

So remove the shared part. Take the eight scores for this question. Their mean is 3/8 = 0.375, an estimate from eight samples of the score this model usually gets here. Subtract it: a correct answer gets 1 - 0.375 = +0.625, a wrong answer 0 - 0.375 = -0.375. That number is called the **advantage**, and the mean we subtracted is called the **baseline**. With $$S_i$$ the score of answer $$i$$ and $$G$$ the number of answers to the prompt (8 here):

$$ \text{mean} = \frac{1}{G} \sum_{j=1}^{G} S_j \qquad A_i = S_i - \text{mean} $$

**How to read the three numbers.** They answer three different questions:

| Number | Question it answers | In our example |
|---|---|---|
| the score $$S_i$$ | how good was this answer? | 1 or 0 |
| the expected score (here the mean) | how good do answers to this question usually come out? | 0.375 |
| the advantage $$A_i$$ | how hard, and in which direction, should the update push this answer? | +0.625 or -0.375 |

The advantage is the training signal: positive pushes the answer's tokens to become more likely, negative less likely, zero means no push. It is not a measure of how good the answer is. It is the score with the expectation taken out, so it measures surprise: **the same score gives a small advantage where it was expected and a large one where it was not.**

| Question | Answers that are right | Expected score (mean) | Advantage of a right answer | Advantage of a wrong answer |
|---|---|---|---|---|
| easy | 7 of 8 | 0.875 | 1 - 0.875 = +0.125 | 0 - 0.875 = -0.875 |
| ours | 3 of 8 | 0.375 | 1 - 0.375 = +0.625 | 0 - 0.375 = -0.375 |
| hard | 1 of 8 | 0.125 | 1 - 0.125 = +0.875 | 0 - 0.125 = -0.125 |

A right answer scores 1 in all three rows. On the easy question it was expected, so the push is small, and the one wrong answer is the surprise that gets the strong push, downward. On the hard question it is the other way round.

Why does that help? Subtracting what all eight share leaves mostly how each answer differed, so the update is usually less noisy, and it still points toward the correct answers, the ones above the mean. (Because the mean includes the answer's own score, it shrinks the expected gradient by $$(G - 1) / G$$, 7/8 here, without changing its direction, for the summed log-probability of the identity above; ours, checked by simulation.) When all eight answers score the same, every advantage is zero and this term asks for no change. In code, with one row per prompt:

```python
scores = torch.tensor([[1., 0, 0, 1, 0, 0, 1, 0]])  # [P=1, G=8]
expected = scores.mean(dim=1, keepdim=True)        # [1, 1]: per prompt
adv = scores - expected                            # [1, 8]
print("expected  ", expected.item())
print("advantages", adv.numpy())
ones = torch.ones(1, 8)                            # all eight correct
print("all right ", (ones - ones.mean(dim=1, keepdim=True)).numpy())
```

```text
expected   0.375
advantages [[ 0.625 -0.375 -0.375  0.625 -0.375 -0.375  0.625 -0.375]]
all right  [[0. 0. 0. 0. 0. 0. 0. 0.]]
```

`dim=1` takes the mean over the eight answers of each prompt separately, never across different questions.

**This `expected` line is the one that each of these algorithms computes differently.** The methods in this series that sample answers and push on them subtract an expected score from the score; they differ in where the expected score comes from:

| Method | Where `expected` comes from |
|---|---|
| GRPO (this post) | the mean of the group: the scores of all the answers to the same prompt, this one included, as in the line above |
| PPO (proximal policy optimization), as it is usually run ([Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/)) | a second network, the critic, trained to predict the score, with one prediction per token position |
| RLHF with PPO, as in InstructGPT ([Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/)) | the same critic as PPO; what changes there is where the score itself comes from |

DPO, also in Part 2, is the exception: it samples nothing and has no expected score. So when a new method appears, the first thing to ask is: what does it use for `expected`?

The loss is fine-tuning on your own answers, weighted by the advantage. Here it is with its gradient ($$\nabla_\theta$$, nabla theta, is the gradient with respect to the model's weights):

$$ L_{\text{RL}} = -A \, \frac{1}{T} \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}) \qquad \nabla_\theta L_{\text{RL}} = -A \, \frac{1}{T} \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) $$

| | Fine-tuning | RL |
|---|---|---|
| which tokens | a target answer | the answer the model sampled itself |
| weight on each token | 1 | $$A$$: the advantage of the whole answer, the same on every one of its tokens |
| as cross-entropy | `F.cross_entropy(logits, target)` | `F.cross_entropy(logits, sampled, reduction="none")` per token, times $$A$$, then the mean |

`lp` is minus the per-token cross-entropy with the sampled token as the label; verl computes it that way ([`logprobs_from_logits`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/utils/torch_functional.py#L73-L107)). $$A$$ is a plain number with no gradient, so the gradient is the advantage times the gradient of the fine-tuning loss: the advantage sets both the direction and the size of the push. **RL here is fine-tuning on the model's own answers, with each answer weighted by its advantage.**

In code it is the compact fine-tuning snippet above, changed in the two places the table names: the answer is one the model sampled itself (`sampled` in place of `answers`; `Categorical(...).sample()` draws one token per position from these fixed logits), and each token's log-probability is multiplied by `adv` (ours, continuing that snippet). The same sampled tokens are weighted once as if the answer were right (+0.625) and once as if it were wrong (-0.375), and the last line checks that the RL gradient is $$A$$ times the fine-tuning gradient on the same tokens:

```python
# the snippet above, changed in two places: whose answer, and the weight
torch.manual_seed(1)
sampled = torch.distributions.Categorical(logits=logits).sample()  # own
lp = F.log_softmax(logits, -1).gather(-1, sampled[..., None])[..., 0]
# the fine-tuning loss's gradient on these same tokens, to compare with
g_ft, = torch.autograd.grad(-masked_mean(lp, mask), logits,
                            retain_graph=True)
for adv in (0.625, -0.375):                # a correct and a wrong answer
    loss = -masked_mean(adv * lp, mask)    # L_RL
    g, = torch.autograd.grad(loss, logits, retain_graph=True)
    tok = sampled[0, 0]
    print(f"A = {adv:+.3f}: dL/d sampled logit at t=1 "
          f"{g[0, 0, tok]:+.3f}  "
          f"= A x fine-tuning grad: {torch.allclose(g, adv * g_ft)}")
```

```text
A = +0.625: dL/d sampled logit at t=1 -0.162  = A x fine-tuning grad: True
A = -0.375: dL/d sampled logit at t=1 +0.097  = A x fine-tuning grad: True
```

For a correct answer the gradient on the sampled token's logit is negative; gradient descent moves against the gradient, so this term pushes that logit up. For a wrong answer the sign flips and the term pushes it down.

![The eight answers' advantages as bars around the mean, +0.625 for the three right answers and -0.375 for the five wrong ones; each answer strip carries its one advantage on every token, up arrows on the right answers and down arrows on the wrong ones. Beside it the RL loss, its gradient and the loop's advantage lines.](/assets/images/rl-primer-1-grpo-deepseek-r1/rl-loss-push.png)

_Every token of an answer carries that answer's one advantage: pushed up on the three right answers, down on the five wrong ones, harder the larger the advantage._

In the loop, two new lines compute the mean per prompt and the advantage, and the loss uses `adv` in place of the score; the other lines stay as they were:

```python
scores = scorer(prompts, answers)         # [P, 8] 1 or 0
expected = scores.mean(dim=1, keepdim=True)  # [P, 1] one mean per prompt
adv = (scores - expected)[..., None]      # [P, 8, 1] +0.625 or -0.375
lp = actor.log_prob(prompts, answers)     # [P, 8, T] answer tokens only
loss = -masked_mean(adv * lp, mask)       # one advantage on all its tokens
```

What it costs: several answers for every prompt, because a mean needs a group. The critic in Part 2 trades that for a second network.

## Several updates from one batch: the ratio and the clip

Generating the answers is often the most expensive part of the loop, so we want as many updates as is safe from every rollout batch the sampler produces. verl's GSM8K GRPO example ([`run_qwen3_8b_fsdp.sh:28-40`](https://github.com/verl-project/verl/blob/3fdf2b5488/examples/grpo_trainer/run_qwen3_8b_fsdp.sh#L28-L40)) samples 1024 questions with 5 answers each (8 in ours) and splits them into mini-batches of 256 questions, each question with all its answers, with one optimizer update on each: four updates per rollout batch, in one pass, so every answer is used in exactly one update.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-1-grpo-deepseek-r1/minibatches-poster.png">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/minibatches.webm" type="video/webm">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/minibatches.mp4" type="video/mp4">
</video>

_One rollout batch of 1024 prompts splits into mini-batches A to D of 256 prompts, each prompt with all its answers: 1024 / 256 = 4 optimizer updates on the actor, in one pass (`ppo_epochs = 1` by default). (1.5x speed)_

In the loop, `split` cuts the batch into four disjoint parts, by prompt, and hands each part its slice of every tensor as `mini.prompts`, `mini.answers` and so on; the loss and the update move inside it:

```python
for mini in split(prompts, answers, mask, adv, parts=4):  # disjoint, by prompt
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    loss = -masked_mean(mini.adv * lp, mini.mask)
    loss.backward(); optimizer.step(); optimizer.zero_grad()
```

There is a catch. The loss assumes the answers came from the model being trained; that is called **on-policy**. The first update is on-policy. From the second update on, the weights have already moved: the update on A has already changed the probabilities in B, C and D, which were sampled by the old weights.

So record the log-probabilities once, before the first update, in a pass with no gradients. In this setup the actor computes them itself (verl does this by default); the sampler runs different kernels, and its own numbers can differ slightly. Then, in each token's term, replace the log-probability by a ratio: the token's probability now over its probability then. With $$\pi_{\text{old}}$$ the recorded probability:

$$ \rho_t = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{old}}(y_t \mid x, y_{<t})} = \exp\big(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\text{old}}(y_t \mid x, y_{<t})\big) \qquad L_t = -\rho_t A $$

$$\rho_t$$ (rho) is `ratio` in the code, and $$\log \pi_{\text{old}}$$ is `old_lp`, a constant. Every update compares against that one record, never against the previous update. Why is the swap allowed? The gradient of the ratio is the ratio times the gradient of the log-probability:

$$ \nabla_\theta \big(-\rho_t A\big) = -\rho_t A \, \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) $$

At the weights that sampled the batch the ratio is 1, so there the two losses give the same gradient. After that, the ratio weights each recorded token by how much more or less likely it has become. It does not correct for the earlier tokens of the answer having become more or less likely too, so it is an approximation that holds only while the model stays close to the weights that wrote the answers. Take the 72 at the end of a correct answer, sampled at probability 0.50 and sitting in mini-batch B. After the update on A, the actor gives it 0.58: the ratio is 0.58 / 0.50 = 1.16.

The ratio has no brake: a token that keeps gaining probability keeps asking for more. So the term is **clipped**: compute the ordinary term, the ratio times the advantage; compute a second term with the ratio clipped into a band from $$1 - \epsilon$$ to $$1 + \epsilon$$, with $$\epsilon$$ (epsilon) 0.2, so 0.8 to 1.2; keep the smaller of the two and negate it:

$$ L_t = -\min\big(\rho_t A,\ \text{clip}(\rho_t,\, 1 - \epsilon,\, 1 + \epsilon)\, A\big) $$

For a positive advantage, once the ratio rises past 1.2 the clipped term is the smaller one; it no longer depends on the weights, so the push up stops. For a negative advantage it mirrors: below 0.8 the push down stops. A ratio that has moved the wrong way keeps its full gradient. In code (ours), `term1` is $$\rho_t A$$, `term2` is $$\text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon) A$$ (`clamp` is PyTorch's clip), and the return value is minus the smaller. Run on our 72 with the advantage +0.625, at 0.58, at 0.65 after more updates, and at 0.35 after moving the wrong way:

```python
def clipped_term(lp, old_lp, adv, eps=0.2):
    ratio = torch.exp(lp - old_lp)
    term1 = ratio * adv                               # the ordinary term
    term2 = ratio.clamp(1 - eps, 1 + eps) * adv       # the clipped term
    return -torch.minimum(term1, term2), ratio        # smaller, negated

old = torch.tensor([0.50, 0.50, 0.50]).log()          # when sampled
new = torch.tensor([0.58, 0.65, 0.35]).log().requires_grad_()  # now
loss, ratio = clipped_term(new, old, torch.tensor(0.625))
grad, = torch.autograd.grad(loss.sum(), new)
print("ratio", ratio.detach().numpy().round(2))
print("loss ", loss.detach().numpy().round(3))
print("grad ", grad.numpy().round(3))           # d loss / d log-prob
```

```text
ratio [1.16 1.3  0.7 ]
loss  [-0.725 -0.75  -0.438]
grad  [-0.725  0.    -0.438]
```

At 1.16 the token is inside the band: the term is -1.16 x 0.625 = -0.725, and its gradient still pushes up. At 1.30 the clipped term, 1.2 x 0.625 = 0.75, is the smaller one, a constant, and the push stops. At 0.70 the token moved the wrong way and keeps its full gradient. The clip discourages large moves but does not limit them: a clipped token can still be moved by the updates on other tokens, which share the weights. What it costs: a token past the band in the advantage's direction adds nothing to this term's gradient, so with too many updates per batch the extra updates learn less and less.

**So the clip only stops a push that has already gone far enough: up past 1.2 for a positive advantage, down below 0.8 for a negative one. A token that moved the wrong way keeps its full gradient, and nothing is forbidden outright.**

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-1-grpo-deepseek-r1/clip-band-poster.png">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/clip-band.webm" type="video/webm">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/clip-band.mp4" type="video/mp4">
</video>

_The term that is kept, min(rho A, clip(rho, 0.8, 1.2) A), plotted over rho, with our 72 at 1.16 and 1.30. (1.5x speed)_

This clipped update is the contribution of PPO, proximal policy optimization ([arXiv 1707.06347](https://arxiv.org/abs/1707.06347), 2017), which [Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/) covers in full. This is verl's version ([`verl/trainer/ppo/core_algos.py:1336-1361`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L1336-L1361), trimmed and re-wrapped to fit the page), which writes the minimum of the objective as a maximum of losses:

```python
    negative_approx_kl = log_prob - old_log_prob
    # Clamp negative_approx_kl for stability
    negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    pg_losses1 = -advantages * ratio
    ...
    pg_losses2 = -advantages * torch.clamp(
        ratio, 1 - cliprange_low, 1 + cliprange_high
    )  # - clip(ratio, 1-cliprange, 1+cliprange) * A
    clip_pg_losses1 = torch.maximum(
        pg_losses1, pg_losses2
    )  # max(-ratio * A, -clip(ratio, 1-cliprange, 1+cliprange) * A)
    pg_clipfrac = verl_F.masked_mean(
        torch.gt(pg_losses2, pg_losses1).float(), response_mask
    )
```

`response_mask` is our loop's `mask`. `pg_clipfrac` is the share of tokens whose clipped term was the one taken, and `ppo_kl` estimates how far the actor has moved from the weights that sampled the batch; both come back when we check whether a run is working. The lines after the excerpt add a second cap for negative advantages that our listings leave out. In the loop, the recorded log-probabilities, the ratio and the clip replace the old loss line:

```python
with no_grad():                           # recorded once, before any update
    old_lp = actor.log_prob(prompts, answers)      # [P, 8, T] answer tokens
for mini in split(prompts, answers, mask, adv, old_lp, parts=4):
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    ratio = exp(lp - mini.old_lp)                    # 1.0 at first update
    pg = -minimum(ratio * mini.adv, clip(ratio, 0.8, 1.2) * mini.adv)
    loss = masked_mean(pg, mini.mask)
    loss.backward(); optimizer.step(); optimizer.zero_grad()
```

`pg` is the policy-gradient term of one token. `mini.adv` is `[p, 8, 1]` and `ratio` is `[p, 8, T]`, so the same advantage multiplies the ratio of every token of an answer. Copies in memory: 2 (sampler, actor). Trained: 1.

## The leash: a frozen reference

The clip works within one batch. Over thousands of updates the actor can still drift far from where it started, into odd language, or find ways to raise the score that are not real improvements, which is called **reward hacking**. The part that holds this back is the **reference model**: a frozen copy of the starting model. It discourages drift; it does not rule out reward hacking.

How far has the policy wandered? That is what the KL divergence measures. KL, short for Kullback-Leibler, compares two probability distributions: here the policy's next-token probabilities and the reference's, at the same position in the same answer. With $$v$$ a token of the vocabulary and $$s_t$$ the prompt plus the tokens before position $$t$$, it sums over the whole vocabulary:

$$ \text{KL}\big(\pi_\theta \,\Vert\, \pi_{\text{ref}}\big) = \sum_{v} \pi_\theta(v \mid s_t) \log \frac{\pi_\theta(v \mid s_t)}{\pi_{\text{ref}}(v \mid s_t)} $$

It is zero when the two agree and grows as the policy moves probability to places the reference would not. In code the formula is one line; here it is on two made-up distributions over a vocabulary of four tokens (ours):

```python
import torch

# next-token probabilities at one position, over a vocabulary of 4 tokens
# (ours; the first entry is the token 72 of the worked example)
actor = torch.tensor([0.58, 0.20, 0.12, 0.10])  # pi_theta(v | s_t)
ref = torch.tensor([0.30, 0.30, 0.25, 0.15])    # pi_ref(v | s_t)

def kl(p, q):                                   # the formula, term by term
    return (p * (p.log() - q.log())).sum()      # sum_v p(v) log(p(v)/q(v))

print("terms             ",
      [round(v, 3) for v in (actor * (actor.log() - ref.log())).tolist()])
print(f"KL(actor || ref)   {kl(actor, ref).item():.3f}")
print(f"KL(actor || actor) {kl(actor, actor).item():.3f}")
```

```text
terms              [0.382, -0.081, -0.088, -0.041]
KL(actor || ref)   0.173
KL(actor || actor) 0.000
```

The first term is large because the actor gives `72` much more probability (0.58) than the reference does (0.30); the others are small and negative, and the sum is never negative.

![The frozen reference and the actor joined by the KL. Their next-token probabilities after "####" at the same position (illustrative): 72 at 0.58 under the actor and 0.30 under the reference; the KL formula, and the one number the code keeps for the sampled token, log_ref_over_actor = log(0.30 / 0.58) = -0.66.](/assets/images/rl-primer-1-grpo-deepseek-r1/kl-leash.png)

_Compare the two bars for 72 at the same position, 0.58 under the actor and 0.30 under the reference: the training code keeps only these two numbers, not the whole distributions._

That sum needs both models' probabilities for every token of the vocabulary at every position. The training loop keeps only one number per position: the log-probability of the token that was actually sampled. So the KL is estimated from those. With

$$ r_t = \log \pi_{\text{ref}}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t}) $$

the log of the reference's probability over the actor's (`log_ref_over_actor` in the code), the estimate used here, called k3, and the full loss of one token are

$$ k_t = e^{r_t} - r_t - 1 \qquad L_t = -\min\big(\rho_t A,\ \text{clip}(\rho_t,\, 1 - \epsilon,\, 1 + \epsilon)\, A\big) + \beta \, k_t $$

$$k_t$$ is never negative and is zero when the two log-probabilities agree. It is added to every token's loss, weighted by a small coefficient $$\beta$$ (beta): 0.001 here, which is also verl's default when the term is switched on. verl calls the estimate `k3` or `low_var_kl` ([`core_algos.py:2228-2245`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L2228-L2245), the k3 branch only), with `logprob` for $$\log \pi_\theta$$ and `ref_logprob` for $$\log \pi_{\text{ref}}$$, and `ratio` here meaning $$e^{r_t}$$:

```python
    if kl_penalty in ("low_var_kl", "k3"):
        kl = ref_logprob - logprob
        # For numerical stability
        kl = torch.clamp(kl, min=-20, max=20)
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return torch.clamp(kld, min=-10, max=10)
```

For our 72, which the actor gives 0.58 and the reference 0.30 (a batch late in training, after earlier batches have moved the actor), $$r_t = \log(0.30 / 0.58) = -0.659$$, and $$k_t = e^{-0.659} + 0.659 - 1 = 0.52 + 0.66 - 1$$, about 0.18. To see why k3 estimates the KL, compute it for each of the four tokens of the earlier example and average, weighting each token by how often the actor would sample it (ours):

```python
# continuing the KL snippet above: k3 for each of the 4 possible tokens
r = ref.log() - actor.log()                     # log_ref_over_actor
k3 = r.exp() - r - 1
print("k3 per token       ", [round(v, 3) for v in k3.tolist()])
# average k3 over tokens drawn from the actor: weight each by pi_theta
print(f"average under actor {(actor * k3).sum().item():.3f}")
```

```text
k3 per token        [0.176, 0.095, 0.349, 0.095]
average under actor 0.173
```

The first entry is our 72's 0.176. The average is 0.173, the KL from the full formula above: averaged over tokens drawn from the actor, k3 gives the KL, and one sampled token gives a rough estimate of it. Two caveats for training: the tokens were drawn by the sampler before the first update, not by the current actor, so after that update the match is approximate; and the gradient of k3 follows the KL measured from the reference's side, which is close to this one while the actor stays near the reference (ours, checked numerically on these four tokens). Note the difference from the ratio: the ratio compares the actor with the weights that sampled the batch; the KL term compares it with the reference.

In the loop, `ref_lp` is the reference's $$\log \pi_{\text{ref}}$$, recorded once with no gradient like `old_lp`; `kl_to_reference` computes $$k_t$$; `beta` is $$\beta$$:

```python
with no_grad():                           # recorded once, before any update
    old_lp = actor.log_prob(prompts, answers)      # [P, 8, T] answer tokens
    ref_lp = reference.log_prob(prompts, answers)  # [P, 8, T] frozen copy
for mini in split(prompts, answers, mask, adv, old_lp, ref_lp, parts=4):
    ...                                              # lp, ratio, pg as before
    kl = kl_to_reference(lp, mini.ref_lp)            # per token
    loss = masked_mean(pg + beta * kl, mini.mask)    # beta = 0.001
    loss.backward(); optimizer.step(); optimizer.zero_grad()

def kl_to_reference(lp, ref_lp):          # sampled KL estimate (k3)
    log_ref_over_actor = ref_lp - lp
    return exp(log_ref_over_actor) - log_ref_over_actor - 1
```

Where the leash enters is another piece that changes between methods: here it is a term in the loss; RLHF in [Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/) moves it into the per-token rewards instead. What it costs: a third copy of the model in memory, and one more forward pass over each rollout batch. Copies in memory: 3 (sampler, actor, reference); trained: still 1. And it holds back moves you may want; some recipes keep it, others drop it.

## That is GRPO

Put the parts together. A group of answers for each prompt. The group's mean as the baseline. The clipped update, so one batch can feed several updates. And the leash. That is a complete algorithm: group relative policy optimization, GRPO, from the DeepSeekMath paper ([arXiv 2402.03300](https://arxiv.org/abs/2402.03300), 2024). What we built is a simplified version of how verl runs it.

It adds one detail. After subtracting the group's mean, it divides by the group's standard deviation, so that advantages have a similar size on every prompt. It is the sample standard deviation, the convention `torch.std` uses, so the average of squared distances divides by $$G - 1 = 7$$. A tiny constant, $$10^{-6}$$, is added to the divisor, so a group where every score is the same gives zero, not a division by zero:

$$ A_i = \frac{S_i - \text{mean}(S_1, \dots, S_G)}{\text{std}(S_1, \dots, S_G) + 10^{-6}} \qquad \text{std} = \sqrt{\frac{3 \times 0.625^2 + 5 \times 0.375^2}{7}} = \sqrt{\frac{1.875}{7}} = 0.5175 $$

A correct answer goes from +0.625 to +1.21, and a wrong one from -0.375 to -0.72. This is verl's estimator, where `torch.mean`, `torch.std` and the division by `std + epsilon` are the three pieces of the formula ([`core_algos.py:304-331`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L304-L331), re-wrapped to fit the page). verl stores each answer's score on its last token, so the first line sums over tokens to get one score per answer, and `index` holds a prompt id per answer:

```python
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                scores_tensor = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(scores_tensor)
                id2std[idx] = torch.std(scores_tensor)
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if norm_adv_by_std_in_grpo:
                scores[i] = (scores[i] - id2mean[index[i]]) \
                    / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]
        scores = scores.unsqueeze(-1) * response_mask

    return scores, scores
```

We ran the excerpt under the header `def grpo_advantage(token_level_rewards, response_mask, index, epsilon=1e-6, norm_adv_by_std_in_grpo=True):`, with `from collections import defaultdict`, on our eight answers:

```python
# ours: eight answers to the clips question, 7 tokens each,
# the score on the last token
R = torch.tensor([1., 0, 0, 1, 0, 0, 1, 0])
def as_tokens(R):
    r = torch.zeros(8, 7); r[:, -1] = R
    return r
mask, uid = torch.ones(8, 7), ["clips"] * 8

print(f"mean {R.mean():.3f}  std {R.std():.4f}  (divides by n - 1 = 7)")
adv, _ = grpo_advantage(as_tokens(R), mask, uid)
print("advantages per answer", adv[:, 0].numpy().round(2))
print("answer 0, every token", adv[0].numpy().round(2))
adv, _ = grpo_advantage(as_tokens(torch.ones(8)), mask, uid)  # all right
print("all correct          ", adv[:, 0].numpy().round(2))
```

```text
mean 0.375  std 0.5175  (divides by n - 1 = 7)
advantages per answer [ 1.21 -0.72 -0.72  1.21 -0.72 -0.72  1.21 -0.72]
answer 0, every token [1.21 1.21 1.21 1.21 1.21 1.21 1.21]
all correct           [0. 0. 0. 0. 0. 0. 0. 0.]
```

A prompt with only one answer has no group, so the estimator gives it mean 0 and std 1. The last line of the excerpt writes each answer's one value onto every one of its tokens.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-1-grpo-deepseek-r1/group-baseline-poster.png">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/group-baseline.webm" type="video/webm">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/group-baseline.mp4" type="video/mp4">
</video>

_The eight scores around their mean; each advantage is (score - mean) / (std + 1e-6), +1.21 for the three correct answers and -0.72 for the five wrong ones, the same value on every token of an answer. (1.5x speed)_

What it costs: several answers for every prompt, and every token of an answer gets the same advantage, because the group only says how good the whole answer was. The ratio and the clip still act token by token. Where it is used: on tasks a rule can check, like math and code, which is how DeepSeek-R1 used it. It was first published with a trained scorer, though: the group works with any score.

The GRPO loop as this post runs it: verl's default form, simplified, with token losses averaged over the whole batch. `mean` is the `expected` of the earlier listings, under the name the formula uses; the `std` line is new. Every line names the copy it runs on: the sampler generates, the actor and the frozen reference record, only the actor is trained, and the last line copies its weights to the sampler. This is the loop Part 2 starts from:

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

## One GRPO step with numbers

Now trace one iteration of the GRPO loop with numbers. We follow one answer, `48 + 24 = 72 #### 72`, split into 7 units for display: `48`, `+`, `24`, `=`, `72`, `####`, `72` (a toy tokenization). Three copies of the model take part: the rollout copy (the sampler), the actor and the frozen reference. Between them sits the controller: ordinary Python code that holds the batch and moves it from one copy to the next (verl calls it the driver).

**Stage 1, the first three lines.** The rollout copy writes eight answers to our prompt, all tagged with the same prompt id, and the scorer gives them 1, 0, 0, 1, 0, 0, 1, 0. Ours scores 1.

**Stage 2, the no-gradient block.** The token ids go to the actor and the reference, and each returns one log-probability per answer token. For our final `72`: log 0.50 from the actor and log 0.30 from the reference (a batch late in training).

**Stage 3, the advantage lines.** The controller groups the eight answers by prompt id: mean 0.375, standard deviation 0.5175. Our answer's advantage is +1.21, copied onto each of its seven tokens.

**Stage 4, the loop.** Only the actor trains, with a fresh forward pass and gradients on; everything recorded so far is a constant. Update one trains on mini-batch A, on the weights that sampled the batch, call them W0, so every ratio there is 1. The optimizer turns W0 into W1. Our answer sits in mini-batch B, trained second, on W1. Its `72` went from 0.50 to 0.58: ratio 1.16, inside the band. The policy-gradient term is -1.16 x 1.21, about -1.40. The leash term is the k3 we computed for this token, 0.18, times $$\beta = 0.001$$.

Now the gradient. Because $$\rho_t = \exp(\log \pi_\theta - \log \pi_{\text{old}})$$, the derivative of $$-\rho_t A$$ with respect to the log-probability is the term itself, -1.40; the leash adds $$\beta (1 - \pi_{\text{ref}} / \pi_\theta) = 0.001 \times (1 - 0.30 / 0.58)$$, about +0.0005. Through the softmax, the derivative of a log-probability with respect to its own logit is $$1 - \pi_\theta$$, so the logit of `72` gets about -1.40 x (1 - 0.58) = -0.59: gradient descent pushes it up, and every other logit at that position down, in proportion to its probability. The masked mean averages these per-token gradients over the mini-batch, backpropagation carries them into the actor's weights, and one optimizer update applies them. Then mini-batches C and D get their updates, the same way.

**Stage 5.** Only after all four updates are the actor's weights copied to the rollout copy, and the next rollout batch is sampled from them. Copies in memory: 3. Trained: 1.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-1-grpo-deepseek-r1/grpo-step-poster.png">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/grpo-step.webm" type="video/webm">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/grpo-step.mp4" type="video/mp4">
</video>

_One GRPO iteration between the rollout copy, the actor, the frozen reference and the controller, stage by stage: scoring, recording, grouping (+1.21 on all seven tokens), our answer in mini-batch B (ratio 1.16, gradient -0.59 on the logit of 72), and the copy of the weights to the rollout copy after A to D. (1.5x speed)_

### The whole loop, runnable

Here is the GRPO loop as one script you can run (ours, PyTorch on CPU, a few seconds). The task is a toy version of the clips question: the prompt is two digits `a` and `b`, each from 0 to 4; the model writes three tokens from a vocabulary of the ten digits, and the rule looks only at the last one: 1 if it equals `a + b`, else 0. The first two tokens still receive their answer's advantage, as the reasoning before `####` does. The model is a tiny recurrent language model: an embedding, a GRU and a linear head. The first lines alias `exp`, `minimum`, `clip` and `no_grad` to their PyTorch functions, so that the body of the training loop matches the GRPO loop above line for line:

```python
import copy
from types import SimpleNamespace
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(1)
exp, minimum, clip = torch.exp, torch.minimum, torch.clamp
no_grad = torch.no_grad
V, T, P = 10, 3, 32       # digits 0-9; tokens per answer; prompts per batch
beta, STEPS = 0.001, 150

class TinyLM(nn.Module):  # embedding -> GRU -> next-token logits
    def __init__(self, d=64):
        super().__init__()
        self.emb, self.head = nn.Embedding(V, d), nn.Linear(d, V)
        self.rnn = nn.GRU(d, d, batch_first=True)

    def forward(self, seq):                       # [N, L] -> [N, L, V]
        return self.head(self.rnn(self.emb(seq))[0])

    @no_grad()
    def generate(self, prompts, n):               # [P, 2] -> [P, n, T]
        seq = prompts.repeat_interleave(n, 0)     # each prompt n times
        for _ in range(T):                        # sample one token at a time
            probs = F.softmax(self(seq)[:, -1], -1)
            seq = torch.cat([seq, torch.multinomial(probs, 1)], 1)
        return seq[:, 2:].view(len(prompts), n, T)

    def log_prob(self, prompts, answers):         # [P, n, T] answer tokens
        p, n = answers.shape[:2]                  # given the prompt and the
        seq = torch.cat([prompts.repeat_interleave(n, 0),   # tokens before
                         answers.reshape(p * n, T)], 1)
        logp = F.log_softmax(self(seq[:, :-1])[:, 1:], -1)
        return logp.gather(2, answers.reshape(p * n, T, 1)).view(p, n, T)

def scorer(prompts, answers):                     # 1 if the last token
    return (answers[..., -1] == prompts.sum(1, keepdim=True)).float()

def response_mask(answers):                       # fixed length: no padding
    return torch.ones(answers.shape)

def split(prompts, answers, mask, adv, old_lp, ref_lp, parts):
    for idx in torch.randperm(len(prompts)).view(parts, -1):   # by prompt
        yield SimpleNamespace(prompts=prompts[idx], answers=answers[idx],
                              mask=mask[idx], adv=adv[idx],
                              old_lp=old_lp[idx], ref_lp=ref_lp[idx])

def masked_mean(x, mask):                 # mean over real answer tokens
    return (x * mask).sum() / mask.sum()

def kl_to_reference(lp, ref_lp):          # sampled KL estimate (k3)
    log_ref_over_actor = ref_lp - lp
    return exp(log_ref_over_actor) - log_ref_over_actor - 1

actor = TinyLM()                                  # the copy we train
sampler = copy.deepcopy(actor)                    # the copy that generates
reference = copy.deepcopy(actor).requires_grad_(False)   # frozen start
optimizer = torch.optim.Adam(actor.parameters(), lr=3e-3)

for step in range(STEPS + 1):
    prompts = torch.randint(0, 5, (P, 2))         # two digits a, b
    answers = sampler.generate(prompts, n=8)  # [P, 8, T]
    mask = response_mask(answers)             # [P, 8, T] all 1 here
    scores = scorer(prompts, answers)         # [P, 8] 1 or 0
    mean = scores.mean(dim=1, keepdim=True)   # [P, 1] one mean per prompt
    std = scores.std(dim=1, keepdim=True)     # [P, 1] sample std (8 - 1)
    adv = ((scores - mean) / (std + 1e-6))[..., None]  # [P, 8, 1]
    with no_grad():                           # recorded once, before updates
        old_lp = actor.log_prob(prompts, answers)      # [P, 8, T]
        ref_lp = reference.log_prob(prompts, answers)  # frozen copy
    kls, clipped = [], []
    for mini in split(prompts, answers, mask, adv, old_lp, ref_lp, parts=4):
        lp = actor.log_prob(mini.prompts, mini.answers)  # with grad
        ratio = exp(lp - mini.old_lp)                # 1.0 at first update
        pg = -minimum(ratio * mini.adv, clip(ratio, 0.8, 1.2) * mini.adv)
        kl = kl_to_reference(lp, mini.ref_lp)        # per token
        loss = masked_mean(pg + beta * kl, mini.mask)
        loss.backward(); optimizer.step(); optimizer.zero_grad()
        kls.append(masked_mean(kl, mini.mask).item())
        clipped.append(masked_mean((pg > -ratio * mini.adv).float(),
                                   mini.mask).item())
    sampler.load_state_dict(actor.state_dict())   # sync: actor -> sampler
    if step % 15 == 0:
        print(f"step {step:3d}  reward {scores.mean():.2f}  "
              f"kl {sum(kls) / 4:.3f}  clip active {sum(clipped) / 4:.3f}")
```

`log_prob` reads, at each answer position, the log-probability of the written token: `seq[:, :-1]` feeds every token but the last, and `[:, 1:]` drops the output after the first prompt digit, so the `T` rows left predict the `T` answer tokens. `split` shuffles the prompts into four parts of 8 prompts, each with all 8 of its answers. The last lines of the inner loop only record the KL estimate and the share of clipped tokens. The output, from one run with PyTorch 2.11 on CPU:

```text
step   0  reward 0.10  kl 0.008  clip active 0.022
step  15  reward 0.23  kl 0.568  clip active 0.017
step  30  reward 0.46  kl 1.419  clip active 0.026
step  45  reward 0.61  kl 1.319  clip active 0.012
step  60  reward 0.87  kl 1.992  clip active 0.001
step  75  reward 0.89  kl 1.347  clip active 0.003
step  90  reward 0.86  kl 2.469  clip active 0.000
step 105  reward 0.93  kl 1.555  clip active 0.000
step 120  reward 0.92  kl 1.627  clip active 0.000
step 135  reward 0.82  kl 1.434  clip active 0.009
step 150  reward 0.94  kl 1.342  clip active 0.000
```

The reward is the fraction of the 256 sampled answers that were right, measured before that batch's updates. It starts at 0.10, about what guessing among the ten digits gives, and ends near 0.9. The KL column is averaged over the four updates, each measured just before its optimizer step, which is why it is not zero at step 0. The curve is noisy and depends on the seed: with seeds 0, 2 and 3 the same script ended at 0.81, 0.98 and 0.66. Compared with a real run, the script starts from random weights instead of a pretrained model, has fixed-length answers (so the mask is all ones, kept only to match the GRPO loop), uses a plain copy of the module as the sampler instead of an inference engine, and is tiny: 25 possible prompts, 32 per rollout batch, no held-out evaluation.

## DeepSeek-R1, and the switches

On January 20, 2025, DeepSeek released R1 ([arXiv 2501.12948](https://arxiv.org/abs/2501.12948)), a model that reasons step by step before it answers. The version that matters here is its research sibling, **R1-Zero**. It started from the pretrained DeepSeek-V3-Base and was trained with RL only, using GRPO, with no supervised fine-tuning on reasoning examples first.

The reward was not a network. It was two rules, added with equal weight:

- **accuracy:** for a math problem, is the final answer in the box correct; for a coding problem, do the test cases pass
- **format:** is the reasoning between `<think>` and `</think>` tags

Our scorer for the clips question is the same kind of rule. With this loop and these two rules, R1-Zero's score on AIME 2024, a set of competition math problems, rose from 15.6% to 77.9% (pass@1, the later version of the paper).

![R1-Zero as a pipeline: DeepSeek-V3-Base, a crossed-out supervised fine-tuning step, RL only (GRPO), R1-Zero. Below, "reward = two rules", accuracy plus format with the same weight, next to our clips scorer, marked "same kind of rule".](/assets/images/rl-primer-1-grpo-deepseek-r1/r1-zero.png)

_The supervised fine-tuning box is crossed out: RL starts from the base model, and the reward is two rules added together, the same kind of check as our scorer._

R1-Zero is not the model people chat with: the released R1 adds fine-tuning stages and a final RL stage with learned reward models. Why a rule and not a reward model, the run's settings, what the released R1 adds and what each stage scores are in [Part 6](/2026/12/rl-primer-6-reasoning-model-end-to-end/), which follows the whole pipeline; learned judges are where [Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/) begins.

### The switches {#the-switches-one-line-each}

Papers and configs name several variants of what we just built. Each switch below is one small, separate change to the GRPO loop, mostly a single line; published recipes combine several of them (Dr. GRPO makes the first two, DAPO the last two along with other changes such as the dynamic sampling described [below](#is-the-run-working)):

| Switch | The line it changes in the GRPO loop | The problem it addresses | Who uses it |
|---|---|---|---|
| drop the division by the group's spread | `adv` becomes `(scores - mean)[..., None]` | prompts almost always or almost never solved get too much weight | Dr. GRPO ([arXiv 2503.20783](https://arxiv.org/abs/2503.20783)) |
| where token losses are averaged | `masked_mean`: within each answer first, or each answer's token sum divided by one constant | how much a long answer counts; averaged within each answer, a long wrong answer is pushed down less per token than a short one | the original GRPO paper (per answer); Dr. GRPO (a constant); in verl, `actor.loss_agg_mode` |
| a higher upper clip | `clip(ratio, 0.8, 1.2)` becomes `clip(ratio, 0.8, 1.28)` | unlikely tokens, the ones a model explores with, stop rising too early | DAPO ([arXiv 2503.14476](https://arxiv.org/abs/2503.14476)); in verl, `actor.clip_ratio_high` |
| no reference | the `ref_lp` and `kl` lines, the `beta * kl` term and the KL helper go | saves the third copy of the model and one forward pass per rollout batch | DAPO; R1-Zero kept the reference |

The one worth a number is the division by the group's spread. In our group it turned +0.625 into +1.21. On a hard prompt, where one answer in eight is right, the spread is small (with `grpo_advantage`, `as_tokens`, `mask` and `uid` from the GRPO section):

```python
R1 = torch.tensor([1., 0, 0, 0, 0, 0, 0, 0])        # 1 of 8 right
print(f"std {R1.std():.3f}")
for norm in (True, False):
    adv, _ = grpo_advantage(as_tokens(R1), mask, uid,
                            norm_adv_by_std_in_grpo=norm)
    print(f"divide by std: {norm!s:5}  right {adv[0, 0]:+.3f}  "
          f"wrong {adv[1, 0]:+.3f}")
```

```text
std 0.354
divide by std: True   right +2.475  wrong -0.354
divide by std: False  right +0.875  wrong -0.125
```

The rare right answer gets +2.47, about twice what a right answer gets on our prompt. A 2025 analysis argued that this gives too much weight to prompts that are almost always or almost never solved; its variant, Dr. GRPO, drops the division.

Running without a reference removes the leash and the third copy of the model: DAPO argues that a model learning long chains of thought is expected to move far from where it started, and in verl the reference model is then never set up. Without it, nothing in the loss remembers where training started, so the reward has to be hard to fool and the run needs watching.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-1-grpo-deepseek-r1/switches-poster.png">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/switches.webm" type="video/webm">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/switches.mp4" type="video/mp4">
</video>

_Four switches beside the GRPO loop, each shown on its own: no std division (on the hard prompt +0.875 instead of +2.47), per-answer averaging, DAPO's upper clip at 1.28, and no reference, which leaves two copies of the model in memory. (1.5x speed)_

**So a new variant name usually means one of these lines.**

## Is the run working?

You have started a run. How do you know it is working? A few numbers are logged once per rollout batch, and each one checks a different line of the code. Read them as patterns to check, not as shapes every healthy run must have.

**The reward curve.** The mean score of all answers in a rollout batch, plotted over training. With $$N$$ answers in the batch and $$S_i$$ the score of answer $$i$$:

$$ \bar{S} = \frac{1}{N} \sum_{i=1}^{N} S_i $$

For our math task it is the fraction of answers that were correct. verl sums each answer's per-token scores (only the last is non-zero) and takes the mean ([`verl/trainer/ppo/metric_utils.py:453-475`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/metric_utils.py#L453-L475), the lines in between trimmed; they drop aborted generations). On our eight answers:

```python
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    ...
        score_mean = torch.mean(non_aborted_sequence_score).detach().item()
```

```python
# ours: the eight answers to the clips question, 7 tokens each;
# the score sits on the last token, every other position is 0
token_level_scores = torch.zeros(8, 7)
token_level_scores[:, -1] = torch.tensor([1., 0, 0, 1, 0, 0, 1, 0])
sequence_score = token_level_scores.sum(-1)       # one score per answer
print(sequence_score.numpy(), f"mean {torch.mean(sequence_score).item():.3f}")
```

```text
[1. 0. 0. 1. 0. 0. 1. 0.] mean 0.375
```

When training works, the curve often climbs and then levels off. If it stays flat, the model may not be learning. One thing to check: groups where every answer gets the same score give every advantage zero, so they carry no policy-gradient signal. DAPO's dynamic sampling filters such groups out and keeps sampling until the batch is full of groups with mixed scores (in verl, `algorithm.filter_groups.enable=True`, [`docs/algo/dapo.md`](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/dapo.md)).

**The held-out score.** The reward is measured on the training prompts. A second score matters more: the same check on held-out questions the model never trains on, answered at temperature 0. That is the kind of number verl publishes ([`docs/algo/baseline.md`](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/baseline.md)): on GSM8K, Qwen2.5-0.5B-Instruct is listed at 49.6% as released, from its own release report, and at 54.3% after a GRPO run in verl that trained a rank-32 LoRA adapter (two separate reports, not one controlled experiment). Reward going up while the held-out score stays flat may mean the model is getting better at the training prompts, or at the scorer's blind spots, rather than at the task; with a trained scorer, which Part 2 builds, this check matters even more.

**Entropy.** How spread out the model's next-token distribution is at a position. With $$p(v)$$ the probability of vocabulary entry $$v$$:

$$ H = -\sum_{v} p(v) \log p(v) $$

It is near zero when the model puts almost all its probability on one token, and grows as it spreads probability out. verl logs the average over the tokens the model wrote ([`verl/utils/torch_functional.py:231-245`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/utils/torch_functional.py#L231-L245), docstring trimmed). Since $$\log p(v)$$ is the logit minus `logsumexp` of the logits, the formula equals `logsumexp(logits) - sum(p * logits)`, which is numerically safer; the last line computes the formula directly for comparison:

```python
def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    pd = torch.nn.functional.softmax(logits, dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)
    return entropy

# ours: a fair choice between two tokens, and one token at 0.99
fair = torch.tensor([0.5, 0.5]).log()
sure = torch.tensor([0.99, 0.01]).log()
print(*[f"{entropy_from_logits(x).item():.3f}" for x in (fair, sure)])
# the formula itself, H = -sum_v p(v) log p(v): log 2, and near zero
p_fair, p_sure = torch.softmax(fair, -1), torch.softmax(sure, -1)  # p(v)
print(*[f"{-(p * p.log()).sum().item():.3f}" for p in (p_fair, p_sure)])
```

```text
0.693 0.056
0.693 0.056
```

Entropy falling fast can mean the answers in a group are becoming alike, so more groups score all the same and carry no policy-gradient signal. Entropy that keeps climbing can be a warning too: the text may be turning into noise.

**Response length.** Generation is often where the time goes, so length is also your cost. Read it next to the held-out score, and watch how many answers hit the length limit and get cut off.

**Two distances, both estimates.** The KL estimate says how far the actor has moved from the reference (none is logged when the leash is off). `ppo_kl`, from the clip excerpt, says how far it has moved from the weights that sampled the rollout batch; as an average over sampled tokens it can even come out slightly negative.

**The clip fraction.** `pg_clipfrac`, the share of tokens whose clipped term was taken. If it keeps climbing, more and more of the policy-gradient signal is being dropped.

Our toy run printed two of these. Its KL estimate rose from 0.008 to between 1.3 and 2.5: the policy moved far from its random start, and at $$\beta = 0.001$$ the leash pulls very lightly. The clip fraction fell from 1 to 3% to near zero once nearly all answers were right, because a group with all eight right has zero advantage everywhere.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-1-grpo-deepseek-r1/dashboard-poster.png">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/dashboard.webm" type="video/webm">
  <source src="/assets/images/rl-primer-1-grpo-deepseek-r1/dashboard.mp4" type="video/mp4">
</video>

_The signals one at a time, each tied to the line of the GRPO loop it watches; every curve is an illustrative pattern, not a target shape. verl logs the reward as `critic/score/mean`, a historical name: no critic is used. (1.5x speed)_

### What Part 1 built

Four pieces, written out as code. A loss built from fine-tuning on your own answers, weighted by the advantage. The group's mean as the expected score, and its spread to set the scale. A ratio and a clip, so one batch feeds several updates. A leash to a frozen reference. Together, that is GRPO, the method behind DeepSeek-R1. And our clips question: the update on its mini-batch pushed its three 72 answers up, and the five others down; where their probabilities end up also depends on the rest of the batch.

[Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/) starts from two questions. What if no simple rule can check the answer, like a request to explain to a five-year-old why the sky is blue? And why would anyone add another network, one that learns to predict the expected score?

![The GRPO loop with two brackets: slot 1, the scorer line, leads to "Explain to a five-year-old why the sky is blue." and a crossed-out "answer == ?"; slot 2, the mean, std and adv lines, leads to an empty box: a network that predicts the expected score?](/assets/images/rl-primer-1-grpo-deepseek-r1/part2-questions.png)

_The two lines of the loop that Part 2 changes: where the score comes from, and where the expected score comes from._

## Sources

- [verl](https://github.com/verl-project/verl), pinned here at [`3fdf2b5488`](https://github.com/verl-project/verl/tree/3fdf2b5488): [`core_algos.py`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py) for the estimators and losses, the [GRPO](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/grpo.md) and [DAPO](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/dapo.md) docs
- [REINFORCE, Williams 1992](https://link.springer.com/article/10.1007/BF00992696); [PPO, arXiv 1707.06347](https://arxiv.org/abs/1707.06347), for the clipped update
- [DeepSeekMath (GRPO), arXiv 2402.03300](https://arxiv.org/abs/2402.03300); [DeepSeek-R1, arXiv 2501.12948](https://arxiv.org/abs/2501.12948)
- [Dr. GRPO, arXiv 2503.20783](https://arxiv.org/abs/2503.20783); [DAPO, arXiv 2503.14476](https://arxiv.org/abs/2503.14476)

The numbers printed in this post (the fine-tuning losses 0.3933 and 2.6572, 0.375, +0.625 and -0.375, the gradients -0.162 and +0.097, the clipped terms -0.725 and 0.75, the KL 0.173 and k3 0.176, the group statistics 0.5175, +1.21 and -0.72, the hard-prompt advantages, the entropy values and the toy run) come from running the snippets with PyTorch 2.11 on CPU; the GRPO step's -1.40, +0.0005 and -0.59 are worked from them in the text. Their inputs (the probabilities 0.50, 0.58, 0.65, 0.35 and 0.30, the logits of the toy positions) are illustrative. The verl excerpts are from verl at commit `3fdf2b5488`. The loop listings are pseudocode.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
