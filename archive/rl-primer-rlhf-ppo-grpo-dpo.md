---
title: "The RL Primer You'll Finally Understand: RLHF, PPO, GRPO, DPO"
date: 2026-11-15
description: "Superseded by the RL Primer series (December 2026); kept for existing links."
layout: post
permalink: /2026/11/rl-primer-rlhf-ppo-grpo-dpo/
toc: true
comments: false
# Deprecated: kept at its address, but not a post any more, so it is in no list, tag or feed.
math: true
image:
  path: /assets/images/rl-primer-rlhf-ppo-grpo-dpo/hero.png
  alt: "The RL Primer You'll Finally Understand: PPO, GRPO and DPO, one prompt followed through the training loop"
---

> **This post is superseded by a new series (December 2026).** It is kept here for existing links, but it is no longer maintained. The series covers the same material step by step, with more code and worked examples, and adds GAE, agents, scaling and a full reasoning-model pipeline. Start with Part 1.
>
> 1. [GRPO and DeepSeek-R1](/2026/12/rl-primer-1-grpo-deepseek-r1/)
> 2. [PPO, RLHF, DPO](/2026/12/rl-primer-2-ppo-rlhf-dpo/)
> 3. [GAE, from Games to Agents](/2026/12/rl-primer-3-from-games-to-agents/)
> 4. [Training an Agent with RL: ReTool and DeepSWE](/2026/12/rl-primer-4-training-an-agent-with-rl/)
> 5. [Scaling the Loop](/2026/12/rl-primer-5-scaling-the-loop/)
> 6. [How a Reasoning Model Is Trained: DeepSeek-R1 and On-Policy Distillation](/2026/12/rl-primer-6-reasoning-model-end-to-end/)
>
> Videos: [the RL Primer playlist](https://www.youtube.com/playlist?list=PLeIRgjzoRB9k). All parts: [posts tagged rl-primer](/tags/rl-primer/).
{: .prompt-warning }

RL papers read like another language to me. I can read a PyTorch training loop without thinking about it, but a page of policy-gradient notation takes me a long time, and most of it turns out to be a few dozen lines of code once you find them. So I took one math question, followed it through the training loop of an open-source RL framework, and wrote down every model in the loop, what it computes, and every number that moves between them. This post is that walk-through: each formula is stated once with its symbols named, and the code that implements it follows.

If you would rather watch than read, the same material is a 58-minute video. The animations in this post are taken from it, so you can skip the video and keep reading.

{% include embed/youtube.html id='ih3ilunuQgU' %}

## Eight answers, one number each

The prompt we will follow all the way through is a GSM8K math question: *Natalia sold clips to 48 of her friends in April, and then half as many in May. How many clips did she sell altogether?*

A language model answers it eight times. Three answers say 72; five say something else. A short Python function gives each answer one number, 1 if it is right and 0 if it is not. This is the scorer from [verl](https://github.com/verl-project/verl), the framework we use as a reference implementation throughout ([`verl/utils/reward_score/gsm8k.py:20-72`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/utils/reward_score/gsm8k.py#L20-L72), trimmed to the strict path and re-wrapped to fit the page):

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

Eight answers, one number each. The rest of the post is how those numbers become a weight update. This is the whole loop, and every section below fills in one line of it (a sketch, ours):

```python
# sampler: a copy of the model inside a fast inference engine, no gradients
answers = sampler.generate(prompt, n=8)
scores = [score(a) for a in answers]       # the scorer, a slot
adv = to_advantages(scores)                # score minus the expected score

# model: the copy being trained. It reads the same answers again with
# gradients on, so the loss is a function of model's weights
loss = -(adv * model.log_prob(answers)).mean()  # plus a ratio, a clip, a KL
loss.backward()                            # gradients for model's weights
optimizer.step()                           # model's weights change

# the sampler still holds the weights it generated with; copy model's new
# weights into it, so the next batch is sampled by the updated model
sampler.load_weights(model)                # sync
```

`adv` is the **advantage**: how much better an answer scored than expected. An answer that beat the expectation gets a positive number and its tokens are made more likely; one that fell short gets a negative number and its tokens are made less likely. Where the expectation comes from is the difference between PPO (a second network predicts it) and GRPO (the average of the group). There are two copies of the same network. `sampler` only generates text; `model` is the one the optimizer updates. The loss never touches the sampler, so after the update the two copies disagree until the last line copies the new weights across. DPO keeps only the loss, `backward` and the optimizer step: it trains on pairs of answers somebody already ranked, so it has no sampler and nothing to sync. verl is just a concrete place to point at; the same steps exist in every RL framework. You only need to know how a model is trained and what fine-tuning is.

## Why fine-tuning was not enough

By 2022 the recipe for a useful language model was: pretrain on a large part of the internet, then fine-tune on examples of the behaviour you want, a prompt and an answer a person wrote. Fine-tuning is imitation; the loss pays only for probability on the reference tokens. With $$x$$ the prompt, $$y_t$$ the reference token at position $$t$$, $$T$$ the number of reference tokens and $$p_\theta$$ the model's probability for that token:

$$ L_{\text{SFT}} = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(y_t \mid x, y_{<t}) $$

In code it is one call (a sketch, ours):

```python
# -log p(reference token), averaged over positions
loss = F.cross_entropy(logits.view(-1, vocab), reference_tokens.view(-1))
```

Imitation has a ceiling: the model can only be as good as the answers someone wrote, and for most of what we want from an assistant nobody can write the ideal answer. But show a person two replies and they can tell you which is better in seconds. Ranking is easy where writing is hard.

A ranking is not a target to copy; it is a judgment about something the model produced. To learn from it the model has to produce answers, have them judged, and shift toward the better ones. Produce, get judged, adjust: that is reinforcement learning.

![Fine-tuning copies tokens given in advance; RL learns from a judgment of tokens the model sampled](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/imitation.png)

## The vocabulary

Reinforcement learning has its own vocabulary, and the rest of the post uses it. The names map onto a language model in a slightly surprising way:

| RL term | In a language model | In verl | Used by |
|---|---|---|---|
| policy | the model being trained | the actor | all three |
| state | the prompt plus every token generated so far | | all three |
| action | the next token | | all three |
| episode | one complete response | | all three |
| environment | append the token (almost trivial) | | PPO, GRPO |
| trajectory | prompt, sampled tokens, their log-probs, and the reward | rollout, or sample | PPO, GRPO |
| reward | one scalar on the last token of the response: the score of the whole answer | `token_level_scores` | PPO, GRPO |
| baseline | the score that was expected for this prompt | the critic's value, one per token (PPO); the group's mean, one per prompt (GRPO) | PPO, GRPO |
| advantage | reward minus baseline: how much better the answer was than expected. It is the weight on the answer's tokens in the loss | `advantages` | PPO, GRPO |

The last three rows hold for PPO and GRPO, with one refinement each: PPO's baseline differs from token to token, so its advantage does too, and GRPO also divides the difference by the group's standard deviation. They do not apply to DPO. DPO samples nothing and scores nothing during training, so it has no reward, no baseline and no advantage; it learns from pairs of answers that were ranked beforehand.

In multi-turn agent training a trajectory also includes tool calls and their outputs, but only the model's own tokens are trained on. The reward is sparse: one number on the last token, zero on every other, whatever produced the score. The baseline and advantage rows are the ones to remember: in PPO and GRPO the policy is never trained on the reward directly, only on the advantage. A positive advantage makes the answer's tokens more likely, a negative one less likely.

## Advantage: RL is weighted fine-tuning

This section explains two lines of the loop from the top of the post, in this order:

```python
adv = to_advantages(scores)
loss = -(adv * model.log_prob(answers)).mean()
```

### Why the score cannot be the loss

The goal is to raise the average score of the answers the model writes. In fine-tuning the thing we want to improve is itself the loss, a smooth function of the weights, and we call `backward` on it. Here that fails. The path from the weights to the score is

```text
weights -> token probabilities -> sampled tokens -> scorer -> score
```

and it is broken in two places. Sampling a token is a discrete choice with no derivative, and the scorer is a Python function, or a frozen network we do not differentiate through. `score.backward()` has nothing to flow through.

One thing on that path is a smooth function of the weights: the probability the model assigns to the answer it wrote. So the score is used only as a number that tells us which way to move that probability. If an answer did well, make its tokens more likely; if it did badly, make them less likely. That needs a number per answer that is positive for "did well" and negative for "did badly", and the raw score is not that number.

### What `to_advantages` does

With our rule, a correct answer scores 1 and a wrong one 0. Used directly, wrong answers would never be pushed down, and if all eight answers to an easy question are correct, all eight would be pushed up, which moves the weights and teaches nothing.

The fix is to subtract a **baseline**, the score that was expected for this prompt. The difference is the **advantage**: how much better this answer did than expected. That definition is the same for every algorithm that uses an advantage:

```python
def to_advantages(scores, expected):
    # the definition, the same for every algorithm that uses an advantage
    return scores - expected
```

What is not the same is where `expected` comes from. This is the one real choice in the function, and PPO and GRPO make it differently:

| | Where `expected` comes from | Extra network | Granularity |
|---|---|---|---|
| GRPO | the mean score of the group of answers to the same prompt (GRPO then also divides the result by the group's standard deviation) | none | one value per prompt |
| PPO, and so RLHF as it was deployed | the **critic**, a second trained network that predicts the expected score; **GAE** is the formula that does the subtraction | the critic | one value per token |

To have numbers to look at now, we use the choice that needs nothing but the scores, the group mean. Keep in mind that this is GRPO's choice, not PPO's:

```python
scores = torch.tensor([1., 0, 0, 1, 0, 0, 1, 0])   # our eight answers
expected = scores.mean()                           # GRPO's choice
print("expected  ", expected.item())
print("advantages", to_advantages(scores, expected).numpy())
ones = torch.ones(8)                               # all eight correct
print("all right ", to_advantages(ones, ones.mean()).numpy())
```

```text
expected   0.375
advantages [ 0.625 -0.375 -0.375  0.625 -0.375 -0.375  0.625 -0.375]
all right  [0. 0. 0. 0. 0. 0. 0. 0.]
```

Three of eight were right, so 0.375 was the expected score. A correct answer did 0.625 better than that; a wrong one did 0.375 worse. When all eight are right, nobody beat the expectation and every advantage is 0. Each answer's advantage is then written on every one of its tokens, giving a tensor of shape `(batch, response_length)`.

PPO's version hides a whole second model and its training, and gets its own section: [the critic and GAE](#the-critic-and-gae). GRPO's is covered in [GRPO](#grpo-the-group-is-the-baseline). Whichever is used, the result is the same kind of tensor, and the loss that consumes it, next, is the same.

### The loss: fine-tuning with a weight

Now the second line. Here is the fine-tuning loss from earlier next to the RL loss, called the policy-gradient loss:

$$ L_{\text{SFT}} = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(y_t \mid x, y_{<t}) \qquad\qquad L_{\text{PG}} = -\frac{1}{T} \sum_{t=1}^{T} A_t \, \log \pi_\theta(a_t \mid s_t) $$

They are the same loss with two differences:

| | Fine-tuning | RL |
|---|---|---|
| which tokens | $$y_t$$: the reference answer a person wrote | $$a_t$$: the answer the model sampled itself |
| weight on each token | 1 | $$A_t$$: the advantage of the answer the token belongs to |

The rest is notation. $$\pi_\theta(a_t \mid s_t)$$ (pi, the policy) is the model's probability of token $$a_t$$ given the prompt and the tokens before it, written $$s_t$$; it is the same quantity as $$p_\theta(y_t \mid x, y_{<t})$$ on the left. $$A_t$$ is a plain number with no gradient. This is the main thing to take from the section: **RL here is fine-tuning on the model's own answers, with each token weighted by its advantage.** A positive weight makes the token more likely, as in fine-tuning. A negative weight makes it less likely.

Why is this the right loss? Because of the policy gradient theorem, which says its gradient is the gradient of the average score $$J$$:

$$ \nabla_\theta J = \mathbb{E}\Big[\sum_t A_t \, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\Big] $$

It is not important to follow this formula. It is here as the justification: the goal we could not differentiate, on the left, equals an average over sampled answers of something we can, on the right, and $$L_{\text{PG}}$$ is the loss that produces it. Subtracting a baseline does not change that average. The baseline is the same whichever token was sampled, and the token probabilities always sum to 1, so a constant weight on all of them pushes in directions that cancel. What it removes is noise.

### The loss in code

$$\log \pi_\theta(a_t \mid s_t)$$ is `logp[t]`, $$A_t$$ is `A[t]`, and the sum divided by $$T$$ is `.mean()`:

```python
torch.manual_seed(0)

# ours: a toy "model" (7 positions, vocabulary of 10) and the answer it sampled
logits = torch.randn(7, 10, requires_grad=True)
tokens = torch.tensor([3, 1, 4, 1, 5, 9, 2])
# log pi(a_t | s_t): the log-probability of the sampled token at each position
logp = torch.log_softmax(logits, -1).gather(-1, tokens[:, None]).squeeze(-1)

def pg_loss(A):
    # L_PG = -(1/T) * sum_t A_t * log pi(a_t | s_t); A is a plain number
    return -(A * logp).mean()

# every weight 1: the same number as the fine-tuning loss on these tokens
sft_loss = -logp.mean()
print(torch.allclose(sft_loss, pg_loss(torch.ones(7))))

# the two advantages computed above: a correct and a wrong answer
for name, a in (("correct", 0.625), ("wrong", -0.375)):
    g, = torch.autograd.grad(pg_loss(torch.full((7,), a)), logits,
                             retain_graph=True)
    print(f"{name:7s} A = {a:+.3f}: d loss / d logit of the sampled token "
          f"{g[0, tokens[0]].item():+.3f}")
```

```text
True
correct A = +0.625: d loss / d logit of the sampled token -0.083
wrong   A = -0.375: d loss / d logit of the sampled token +0.050
```

The first output line is the comparison with fine-tuning: with every weight at 1 the two losses are the same number. The other two use the advantages computed above. For a correct answer the gradient on the sampled token's logit is negative, so a step raises the logit and the token becomes more likely. For a wrong answer the sign flips and the token becomes less likely.

![Supervised fine-tuning and the policy gradient side by side; with every advantage at 1 they are the same loss](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/sft-vs-pg.png)

The methods in the rest of the post differ mostly in where `expected` comes from, as the table above shows. verl registers 14 such estimators; they are different answers to that one question.

## RLHF: the recipe that made it work

So far the score has come from a rule that checks a number. Most of what we want from an assistant cannot be checked that way: is this answer clear, helpful, polite? The recipe that produced a scorer for such questions is RLHF, reinforcement learning from human feedback, best known from the 2022 InstructGPT paper ([arXiv 2203.02155](https://arxiv.org/abs/2203.02155)). Three steps:

1. **Demonstrations -> supervised fine-tuning.** About 13k prompts with answers written by people. Ordinary fine-tuning; it gives a starting policy.
2. **Comparisons -> a reward model.** For about 33k prompts a labeler ranks 4 to 9 answers, and a second network learns to score the preferred answer of every pair higher. The taste of about 40 labelers is now stored in a network.
3. **PPO against the reward model.** The policy answers about 31k new prompts with no human in the loop; the reward model scores, and proximal policy optimization (PPO) turns the scores into weight updates.

PPO was not built for language: it was published in 2017 ([arXiv 1707.06347](https://arxiv.org/abs/1707.06347)) and tested on simulated robots and Atari. What it offers is stability; it limits how far one update can move the policy. People preferred the answers of a 1.3B-parameter model trained this way over those of the 175B GPT-3, more than a hundred times larger. Later that year ChatGPT was trained, in the words of its [launch post](https://openai.com/index/chatgpt/), "using the same methods as InstructGPT, but with slight differences in the data collection setup".

![RLHF in three steps: demonstrations, comparisons and a reward model, then PPO against the reward model](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/rlhf-recipe.png)

Steps 1 and 3 reuse things covered elsewhere in this post: step 1 is ordinary fine-tuning, and step 3 is the PPO loop that most of the post is about. Step 2 is new, and the same idea returns in DPO, so the next section goes through it.

## The reward model: from rankings to a scorer

The **reward model** is a language model with its output layer swapped. A language model ends in a layer that turns the last hidden state into one score per vocabulary entry. The reward model replaces that layer with a head that outputs a single number. It reads a prompt and a finished answer in one forward pass and returns one scalar: how much a labeler would like this answer. In InstructGPT it was a 6B-parameter GPT-3 model, started from the fine-tuned model of step 1 with its output layer removed, so that it already understands the text it is judging.

![The reward model is a language model whose unembedding layer is replaced by a scalar head; one comparison trains it with a pairwise sigmoid loss](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/reward-model.png)

Nobody can label that scalar directly. Ask a person whether an answer deserves 6.5 or 7.1 and the numbers are inconsistent from one person, and one day, to the next. Putting a few answers in order is far more reliable. So the data is built in three moves, and it matters who does each:

- **A person gives an order.** The labeler sorts the answers to one prompt from best to worst. They assign no numbers and are never shown pairs.
- **A script turns the order into pairs.** Every two answers from the order form a pair: the one that is higher in the order, and the one that is lower.
- **The model learns from the pairs.** It is trained to give the higher answer of each pair the higher score. The numbers come only from the model.

One example shows every step.

**1. A labeler ranks the answers.** The prompt is *Explain to a five-year-old why the sky is blue.* The policy has written three answers (ours, for illustration):

| | Answer | Labeler's rank |
|---|---|---|
| A | Sunlight has every colour in it. The air bounces the blue light around the most, so blue comes at you from all over the sky. | 1 |
| B | Rayleigh scattering: scattered intensity is proportional to the inverse fourth power of the wavelength. | 2 |
| C | The sky is a mirror of the ocean. | 3 |

A is right and a child can follow it, B is right but not for a five-year-old, C is wrong. The order A > B > C is everything the person contributes: no scores, only which answer goes above which.

**2. The order becomes pairs.** This step involves no person and no model; it is a few lines of data preparation. An order of three answers already answers every question of the form "which of these two is better?". The script writes each of those answers down as a pair, (better, worse):

```text
the labeler's order:    A  >  B  >  C

take any two answers; the one further left is the better one

  A and B   ->   (better = A, worse = B)
  A and C   ->   (better = A, worse = C)
  B and C   ->   (better = B, worse = C)
```

```python
order = ["A", "B", "C"]                    # best first, from the labeler
pairs = [(order[i], order[j])              # (better, worse)
         for i in range(len(order)) for j in range(i + 1, len(order))]
print(pairs)
```

```text
[('A', 'B'), ('A', 'C'), ('B', 'C')]
```

Each pair is one training example, and it says only one thing: for this prompt, the first answer should score higher than the second. Note that B is the better answer in (B, C) and the worse one in (A, B); "better" and "worse" belong to a pair, not to an answer.

How many pairs is that? Each of the K answers is paired with each of the K - 1 others, and that counts every pair twice, so K(K-1)/2:

| Answers in the order | Pairs | Which |
|---|---|---|
| 3 | 3 | AB, AC, BC |
| 4 | 6 | AB, AC, AD, BC, BD, CD |
| 9 | 36 | |

The count grows with the square of K, not exponentially, and K is small: InstructGPT used 4 to 9 answers per prompt, so 6 to 36 pairs. The cost grows more slowly still. The expensive part is the forward pass, and the reward model runs once per answer, not once per pair: 9 passes produce the 9 scores, and the 36 differences are arithmetic on them. InstructGPT trains on all the pairs of one prompt together, as a single batch element, for this reason, and because pairs that share answers are too correlated to be shuffled into the dataset as independent examples.

**3. The reward model scores each answer.** This is the first place a number appears. The model reads the prompt followed by one answer, as one sequence of tokens, and returns one number. Three answers, three forward passes. Early in training the numbers are poor; say it likes the technical-sounding answer most:

| | A | B | C |
|---|---|---|---|
| score $$r$$ | 0.2 | 0.9 | -0.5 |

**4. Scores become predictions.** The model's prediction for a pair is the sigmoid of the difference of the two scores. With $$x$$ the prompt, $$y_w$$ the better answer of the pair, $$y_l$$ the worse one, $$r(x, y)$$ the score and $$\sigma$$ (sigma) the sigmoid:

$$ P(y_w \text{ preferred to } y_l) = \sigma\big(r(x, y_w) - r(x, y_l)\big) \qquad L = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big) $$

The left formula is the model's probability that a labeler prefers $$y_w$$. The right one is the loss for the pair: minus the log of the probability the model gave to what the labeler actually said. It is the cross-entropy loss of a two-way classifier.

| Pair | Score gap | Model says | Loss |
|---|---|---|---|
| A over B | 0.2 - 0.9 = -0.7 | 33% | 1.10 |
| A over C | 0.2 + 0.5 = 0.7 | 67% | 0.40 |
| B over C | 0.9 + 0.5 = 1.4 | 80% | 0.22 |

The labeler said A beats B and the model gave that 33%, so that pair has the largest loss. The loss for the prompt is the mean of the three, 0.58.

So the training is on pairs, in one precise sense: the loss has one term per pair. The network itself never sees a pair. Its input is always one prompt and one answer, and its output one score; the pairing happens afterwards, on the scores.

| What | Unit | In this example |
|---|---|---|
| forward pass | one answer | 3 passes, 3 scores |
| loss term | one pair | 3 terms |
| backward pass and weight update | the batch | 1, from the mean of the terms |

That is deliberate. A network that read two answers at once and said which is better could learn the same data, but it could not score a single new answer, and a single score is what PPO needs in step 3 of the recipe.

**5. The update moves the scores.** The code below has exactly two inputs, and they come from different places. `order` is what the labeler gave: the answers, best first, no numbers. `score` is what the reward model predicted: one number per answer. Everything else is computed from those two (ours):

```python
def ranking_loss(order, score):
    # the script: pairs (better, worse), read off the labeler's order (step 2)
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

# INPUT 2, from the reward model: one score per answer (step 3). In real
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

The labeler's order is used in one place only: it decides which answer of each pair is `better` and which is `worse`. The model's scores are used in one place only: the subtraction. The loss compares the two: it is low when the model's scores agree with the labeler's order and high when they do not.

The last three lines are the gradient on each score. A's is negative, so an optimizer step raises A's score; B's and C's are positive, so theirs go down. In the real model the gradient continues from the three scores into the network's weights, and the step changes the weights, not the scores directly. This is ordinary supervised training on a fixed dataset: no sampling, no RL.

**6. After training** the labeler's order is the same, and the model's scores for the same three answers might be 1.6, 0.3 and -1.9:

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

Now the scores are in the labeler's order and every pair is predicted correctly.

Real training code has the same logic with the scores coming from the network. OpenAI did not release InstructGPT's, so here is an open-source reward-model trainer, from Hugging Face's TRL library ([`trl/trainer/reward_trainer.py:238-252`](https://github.com/huggingface/trl/blob/v0.11.4/trl/trainer/reward_trainer.py#L238-L252), the optional margin branch trimmed and re-wrapped to fit the page). The model is a transformer with a one-output head, and the dataset is already stored as pairs:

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

`input_ids_chosen` is a batch of token sequences, each a prompt followed by the better answer of a pair, and `rewards_chosen` is the batch of scores the model gives them: our `score[better]`. The last line is our `-torch.log(torch.sigmoid(gap))`, averaged over the batch. The labeler's input is not visible in this function because it was used earlier, when the dataset was built: it decided which answer went into the `chosen` column and which into `rejected`.

What does a score mean? On its own, nothing: only differences enter the loss, so there is no fixed zero. Add 5 to all three scores and no probability changes. A difference does have a meaning. The gap of 1.3 between A and B says a labeler would prefer A about 79% of the time; a gap of 0 is a coin flip. A chess rating works the same way: the number alone says little, and the gap between two players predicts who wins. InstructGPT shifts the scores afterwards so that the answers people wrote average 0.

**How this connects to training the policy.** The reward model and the policy are two separate networks with two separate training runs. The reward model is trained first, on its own, with the supervised loop above; only when that run is finished does the policy's RL loop start. They are never trained in the same loop. The two runs touch in two places.

The first is the data. The answers the labelers ranked were not written by people. They were sampled from models, such as the policy from step 1 of the recipe, so the reward model learned to judge the kind of text a policy produces.

The second is the loop. Once trained, the reward model is frozen, and in step 3 of the recipe it takes the place of the rule. The policy writes answers to a new prompt that no person will look at, and the reward model returns one number per answer, its estimate of how much a labeler would like it.

That number is not used as it is. A reward model's score has no fixed zero, so a 0.5 says nothing by itself: 0.5 where 2.0 was expected is a bad answer, and 0.5 where -1.0 was expected is a good one. As in the Advantage section, the policy is trained on the advantage, the score minus the score that was expected.

In RLHF as it was actually run, the expected score comes from a third network, the **critic**. This is because RLHF's RL algorithm was PPO, and a critic is part of PPO.

In short: the critic learns alongside the policy and predicts the score the policy currently gets on a prompt. The reward model cannot give that number. It is frozen and knows nothing about the policy; it only judges the text put in front of it. The usual score is a fact about the policy, and it moves as the policy improves.

A grader and a record of your marks make the same pair. The grader reads your essay and gives it 70. Whether 70 is good for you depends on your usual mark: it is great if you usually get 50 and poor if you usually get 90. The grader is the reward model. The record of your usual mark, updated after every essay, is the critic.

The critic is trained on the reward model's scores, so it can look like a second copy of the reward model. It is not, and the difference is in **what each one is allowed to see**. The reward model reads the prompt and the finished answer. The critic reads the prompt only, before any answer exists, and predicts the score that this policy's answer will get. (In full PPO it also reads the part of the answer written so far, never the part still to come.)

| | Reward model | Critic |
|---|---|---|
| sees | the prompt and the finished answer | the prompt only |
| question it answers | how good is this answer? | what score does this policy usually get on this prompt? |
| trained on | people's rankings | the reward model's scores |
| trained when | before the RL loop; then frozen | during the RL loop, alongside the policy |

This is why the reward model cannot do the critic's job. Asked for the expected score, it can only score the finished answer again, and the advantage, a score minus the same score, would be zero for every answer. And if the critic were shown the finished answer, it would learn to copy the reward model, with the same result. The advantage carries information only because one number is given after reading the answer and the other before.

Since the critic sees no answer, the same prompt gets many different scores over training, one for each answer the policy writes. The best single prediction for all of them is their average. So the critic learns, for each prompt, the average score of the current policy: a learned version of the mean that the Advantage section computed by hand.

Why not just compute that mean? Because a mean needs several answers to the same prompt. PPO does not ask for that: a batch can hold many different prompts with one answer each, and a mean across different prompts is not a fair expectation. Take two prompts, one easy, where this policy usually scores 2.0, and one hard, where it usually scores -1.0, and an answer to each that scores 0.5:

| | Score | Batch mean as `expected` | Critic as `expected` | Advantage with the critic |
|---|---|---|---|---|
| easy prompt | 0.5 | 0.5 | 2.0 | -1.5, worse than usual |
| hard prompt | 0.5 | 0.5 | -1.0 | +1.5, better than usual |

With the batch mean both advantages are zero and nothing is learned. The critic tells the two cases apart with one answer per prompt. GRPO later makes the opposite trade: it samples several answers per prompt, takes their mean, and drops the critic.

The critic is trained by plain regression. It predicts a score from the prompt, the policy writes an answer, the reward model scores it, and the critic's loss is the squared difference. With $$V$$ the critic's prediction and $$R$$ the reward model's score:

$$ L_{\text{critic}} = \tfrac{1}{2} \, (V - R)^2 $$

Early on its predictions are poor and the advantages are noisy; as it learns what this policy usually scores on each kind of prompt, the advantages come to mean "better or worse than usual". InstructGPT started the critic from the trained reward model's weights, so that it began with some idea of the scores. One step of the loop, with both networks that train (a sketch, ours):

```python
def to_advantages(scores, expected):
    # advantage = score minus the score that was expected.
    # For intuition you can set expected = scores.mean(), as the Advantage
    # section did. That also trains, but it is not RLHF as it was run:
    # RLHF used PPO, and PPO takes `expected` from a critic network.
    return scores - expected

# a batch of different prompts, one answer each
answers = sampler.generate(prompts)          # the policy writes answers
with torch.no_grad():
    # the frozen reward model reads prompt AND answer: one score each
    scores = reward_model(prompts, answers)
    # the critic reads the prompt ONLY: the score it expects there
    expected = critic(prompts)

# train the policy: weight each answer's tokens by its advantage
adv = to_advantages(scores, expected)
loss = -(adv * model.log_prob(answers)).mean()
loss.backward(); optimizer.step()

# train the critic: move its predictions toward the scores it just saw
critic_loss = 0.5 * ((critic(prompts) - scores) ** 2).mean()
critic_loss.backward(); critic_optimizer.step()
```

The sketch leaves out three things that the PPO section adds: the real critic also predicts a value after every token of the answer, from the prompt and the tokens so far; the policy's loss also has a ratio and a clip; and a small penalty keeps the policy close to the model it started from.

So the path from a person to a weight update is: ranking -> reward model -> score -> advantage -> weight on the policy's own tokens.

Two things do not happen. No gradient flows through the reward model into the policy: a score reaches the policy only as a plain number, by way of the advantage. And the reward model does not learn during this phase; its weights stay as they were.

The whole sequence can be repeated: sample answers from the improved policy, have people rank them, train a new reward model, then train the policy again. That is a new round of two separate runs, not one joint loop.

So people's preferences reach the policy in two hops. Rankings train the reward model. The reward model's scores then steer the policy, on far more prompts than people could rank. The same pairwise loss comes back in DPO, which removes the middle hop.

## Two questions, and the scorer is a slot

The last two sections can leave the impression that RLHF and PPO are two competing methods. They are not; they answer different questions. Every setup answers two separate ones: **where does the score come from**, and **how does the score become a weight update**?

- **RLHF** answers the first: from people. It is a recipe for getting a scorer: collect rankings, train a reward model on them, then run RL against it.
- **PPO** answers the second. It is an RL algorithm: a way to compute advantages and a loss. GRPO and DPO are other answers to the same question.

RLHF used PPO as its RL step, so the two are a recipe and one of its parts. Each can be used without the other:

| Setup | Where the score comes from | How it becomes an update |
|---|---|---|
| RLHF (InstructGPT, ChatGPT) | a reward model | PPO |
| the math example in this post | a rule | PPO, then GRPO |
| DeepSeek-R1 | a rule | GRPO |
| the GRPO paper (DeepSeekMath) | a reward model | GRPO |

So the alternative to a reward model is a rule, and the alternatives to PPO are GRPO and DPO.

In the loop the model writes an answer, a scorer turns it into one number, and the update uses that number. The scorer is a slot:

```python
# ours: two things that fit the same slot
# people ranked answers once; a network learned their taste
def rlhf_scorer(prompt, answer):
    # a real number: a matter of degree, and it can be fooled
    return reward_model(prompt, answer)

# our math problem
def rule_scorer(prompt, answer):
    # exactly 1 or 0; needs a right answer to check
    return compute_score(answer, ground_truth[prompt])

scores = [scorer(prompt, a) for a in answers]  # from here on, only floats
```

In ChatGPT's training the slot held a reward model, which measures preference; in our example it holds a rule, which measures correctness. Swap one for the other and nothing after the slot changes. We use the rule because it lets us show every number.

![Human selection versus a rule: two scorers for the same slot; the algorithm only sees the number](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/scorer-slot.png)

## The timeline, and what each step changed

With the two questions apart, the history is easier to read. PPO came first, as a general RL algorithm that had nothing to do with language. RLHF then gave it a scorer for text. Everything after that removed a part:

| Year | What appeared | Where the score comes from | How it becomes an update | What changed |
|---|---|---|---|---|
| 2017 | PPO | the environment: a game or a simulated robot | PPO: a critic and GAE for the advantage, a ratio and a clip in the loss | the algorithm itself; not yet used on language models |
| 2022 | RLHF (InstructGPT, ChatGPT) | a reward model learned from rankings | PPO, unchanged | adds a learned scorer, so PPO can train a language model |
| 2023 | DPO | the ranked pairs, used directly | a supervised loss on pairs; no RL loop | removes the reward model, generation during training, and the critic (it keeps a frozen reference) |
| 2024 | GRPO (the DeepSeekMath paper) | a reward model | GRPO: PPO's loss, with the group mean in place of the critic | removes the critic |
| 2025 | DeepSeek-R1 | a rule | GRPO | removes the reward model too, for tasks a rule can check |

Read the 2017 and 2022 rows together. The PPO explained below, with its critic and GAE, is the 2017 algorithm, and none of it is specific to RLHF. RLHF's own contribution is the scorer column of the 2022 row.

The later rows exist because the 2022 setup is expensive in three ways. It needs people to rank answers. It needs several large models: a policy, a reward model and, as we will see, a frozen reference and a critic. And its loop is slow, because it generates text at every step. Each later row removes one or more of those costs.


![A cost ledger and a timeline: 2022 RLHF with PPO, 2023 DPO, 2024 GRPO and 2025 DeepSeek-R1](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/three-eras.png)

### Which example we follow from here

The post has used two examples so far, and they sit on different rows of that table:

| | The sky question | The clips question |
|---|---|---|
| where it appeared | the reward-model section | the first section, and everything below |
| kind of question | a matter of preference; no single right answer | one right answer, 72 |
| scorer | a reward model trained on rankings (the 2022 row) | a rule that checks the final number (the 2025 row) |
| what a score looks like | 1.6, 0.3, -1.9: any real number, meaningful only next to the others | 1 or 0 |
| what happens to the score next | `to_advantages`, then the loss | the same |

The sky question was there to show how a learned scorer is built. We now leave it and go back to the clips question for the rest of the post. The reason is practical: a rule's 1 or 0 can be checked by eye and reproduced by running a few lines, while a reward model's score needs a trained network that we cannot put in a blog post. So the walk-throughs below pair the 2017 algorithm, PPO, with a rule as scorer. That pairing is not a row of the timeline; it is the simplest setup in which every number can be shown.

Nothing is lost by the switch, because of the last row: the algorithms never look at where a score came from. To read any walk-through below as RLHF, replace the 1 or 0 on the answer's last token with the reward model's number for that answer. Every later step is the same.

We take the algorithms in the order that builds: PPO, because the other two are PPO with parts removed, then GRPO, then DPO. If you know PPO, skip to the DeepSeek-R1 section.

## The two curves on every dashboard

Before the methods themselves, the two numbers you watch while any of them trains. Average the scores over a step and you get one point on the **reward curve**. With $$N$$ the number of answers generated in the step and $$R_i$$ the score of answer $$i$$:

$$ \bar{R} = \frac{1}{N} \sum_{i=1}^{N} R_i $$

With a rule that returns 1 or 0 this is the fraction of answers that were correct. verl stores the score on the last token of each answer, so it first sums over the tokens to get one score per answer, then takes the mean, and logs it as `critic/score/mean` ([`verl/trainer/ppo/metric_utils.py:453-475`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/metric_utils.py#L453-L475), the lines in between trimmed; they drop aborted generations):

```python
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    ...
        score_mean = torch.mean(non_aborted_sequence_score).detach().item()
```

On our eight answers:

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

Three of eight correct, so this step's point on the curve is 0.375. The curve should climb and level off. Flat usually means no learning; suspiciously fast, especially with a learned reward model, can mean **reward hacking**: the model has found answers the scorer likes that are not actually better.

The second curve is **entropy**: how spread out the model's next-token distribution is at each position. With $$p(v)$$ the probability of vocabulary entry $$v$$ at one position:

$$ H = -\sum_{v} p(v) \log p(v) $$

It is zero when one entry has all the probability and largest when every entry is equally likely. verl logs the average entropy of the generated tokens every step, computed from the logits ([`verl/utils/torch_functional.py:231-245`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/utils/torch_functional.py#L231-L245), docstring trimmed):

```python
def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    pd = torch.nn.functional.softmax(logits, dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)
    return entropy

# ours: a fair choice between two tokens, and one token at 0.99
fair = torch.tensor([0.5, 0.5]).log()
sure = torch.tensor([0.99, 0.01]).log()
# log 2, and near zero
print(f"{entropy_from_logits(fair).item():.3f}",
      f"{entropy_from_logits(sure).item():.3f}")
```

```text
0.693 0.056
```

A slow decline is healthy. A collapse to nearly zero means the model writes the same answer every time, stops exploring, and the reward curve stalls. A close cousin is **perplexity**, which scores only the sampled tokens: the exponential of their average negative log-probability. With $$a_t$$ the sampled token at position $$t$$ and $$T$$ the number of tokens:

$$ \text{PPL} = \exp\Big(-\frac{1}{T} \sum_{t=1}^{T} \log p(a_t)\Big) $$

For four tokens whose log-probabilities average -0.7:

```python
logp = torch.tensor([-0.4, -1.0, -0.7, -0.7])         # mean -0.7
# about 2: as unsure as a fair two-way choice
print(f"{torch.exp(-logp.mean()).item():.2f}")
```

```text
2.01
```

verl uses perplexity to check that the two copies of the model in the loop agree; that comes up under PPO.

![The entropy curve: a slow decline is healthy, a collapse to zero means the model stopped exploring](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/entropy-perplexity.png)

## PPO: the building blocks

As said above, the scorer in these walk-throughs is the rule from the first section, which returns 1 for `#### 72` and 0 otherwise; there is no reward model in them.

PPO takes the weighted fine-tuning loss from the Advantage section and adds four things, built here in this order: a second copy of the model for fast sampling, a ratio and a clip so that one batch of samples can feed several updates, a leash to the starting model, and a critic that supplies the baseline.

### Two copies of the model

There are two copies of the model. The **trainer** holds weights, gradients and optimizer state. The **sampler** is an inference engine such as vLLM, because generation dominates the step and a serving engine is much faster at it than a training framework. verl calls the trainer's copy the **actor** and the sampler's the **rollout**; both names appear below. By default the two share the same GPUs ([`hybrid_engine: true`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/config/ppo_trainer.yaml#L55-L60)), so plan for two copies of the weights on them unless one is offloaded.

The sampler generates one big batch; the trainer splits it into mini-batches with one optimizer step each. verl's GSM8K GRPO example ([`run_qwen3_8b_fsdp.sh:28-40`](https://github.com/verl-project/verl/blob/3fdf2b5488/examples/grpo_trainer/run_qwen3_8b_fsdp.sh#L28-L40)) uses 1024 questions with 5 answers each (8 in our example) and mini-batches of 256 questions with all their answers: four weight updates per batch, at a learning rate of 1e-6. The shape of it (a sketch, ours):

```python
# one big batch, current weights W0
batch = sampler.generate(prompts, n=5)
# recorded once, before any update, no grad
batch["old_log_probs"] = actor.log_prob(batch)
# 4 mini-batches of 256 prompts -> 4 optimizer steps
for mini in batch.split(256):
    # micro-batches change memory use, not the math
    for micro in mini.split(micro_bsz):
        # their gradients add up
        actor_loss(micro).backward()
    optimizer.step(); optimizer.zero_grad()
# only now does the sampler see new weights
sampler.load_weights(actor)
```

Why split? Not for memory; micro-batches take care of that. Sampling is the bottleneck, and with Adam each optimizer step moves the weights by roughly one learning rate whatever the batch size: more data gives a more precise direction, not a longer step. So four steps of 256 get four moves from the same samples. Training on samples from exactly the current weights is called **on-policy**. One update per batch stays on-policy but wastes the samples; dozens of updates train on stale data. A **PPO epoch** is one pass over the sampled batch, and with the default of one, each sequence is used in exactly one update.

The cost is staleness. The weights are shared by every token, so from update two on, the remaining mini-batches were sampled by weights that no longer exist. The ratio in the next section handles that.

A second, smaller mismatch is there from the start: the inference engine's kernels and precision differ, so its probabilities are not bit-identical to the trainer's. By default verl does not train on the sampler's probabilities at all; the actor recomputes them. It monitors the mismatch by computing perplexity with both sets of probabilities and logging the ratio ([`rollout_corr_helper.py:944-990`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/rollout_corr_helper.py#L944-L990)), which sits at 1 when weights and numerics match.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/two-copies-poster.png">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/two-copies.webm" type="video/webm">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/two-copies.mp4" type="video/mp4">
</video>

_Trainer and sampler drift out of registration over four updates on one batch, and snap back when the weights are synced._

### The ratio and the clip

The fix for staleness is a per-token **importance ratio**: the token's probability under the current weights over its probability under the weights that sampled it, `exp(log_prob - old_log_prob)`. The old log-probs are recorded once, before the first update.

Why multiply by it? The gradient should average over what the current policy would sample, but the samples came from the old one. A token the current policy would now pick 16% more often at that position is under-represented in the batch by that factor, so its term is weighted by 1.16. On the first update the ratio is 1, and the gradient of `-A * ratio` is then the gradient of `-A * logp`, the loss from the previous section.

The correction can only be trusted while the two policies are close, so PPO clips it. Its loss per token is minus the smaller of ratio x advantage and clipped ratio x advantage. With $$\rho_t$$ (rho) the ratio, $$\pi_{\text{old}}$$ the policy at the weights that sampled the batch, $$A_t$$ the advantage and $$\epsilon$$ (epsilon) the clip range:

$$ \rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)} \qquad L_t = -\min\big(\rho_t A_t,\ \text{clip}(\rho_t,\, 1 - \epsilon,\, 1 + \epsilon)\, A_t\big) $$

In the code $$\rho_t$$ is `ratio` and $$\epsilon$$ is `cliprange`. This is verl's version ([`verl/trainer/ppo/core_algos.py:1336-1361`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L1336-L1361), re-wrapped to fit the page), which writes the minimum of the objective as a maximum of losses:

```python
    negative_approx_kl = log_prob - old_log_prob
    # Clamp negative_approx_kl for stability
    negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange
    pg_losses2 = -advantages * torch.clamp(
        ratio, 1 - cliprange_low, 1 + cliprange_high
    )  # - clip(ratio, 1-cliprange, 1+cliprange) * A
    clip_pg_losses1 = torch.maximum(
        pg_losses1, pg_losses2
    )  # max(-ratio * A, -clip(ratio, 1-cliprange, 1+cliprange) * A)
    pg_clipfrac = verl_F.masked_mean(
        torch.gt(pg_losses2, pg_losses1).float(), response_mask
    )

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(
        torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(),
        response_mask
    )

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
```

`response_mask` is 1 on the tokens the model generated and 0 on padding. Every loss and metric averages over the 1s; the prompt is context, never a target. Two of the logged metrics are worth watching: `pg_clipfrac` is the fraction of tokens where the clip is active, and `ppo_kl` is the average drift of the log-probs since sampling. The token losses are then averaged over the mini-batch, and that one number is what `backward` sees.

The defaults are `clip_ratio: 0.2` on both sides, a band from 0.8 to 1.2, and `clip_ratio_c: 3.0`. Wrap those lines as `ppo_token_losses(log_prob, old_log_prob, advantages, response_mask)` and run them on the `72` at the end of a correct answer, sampled at 0.50 with advantage +1. In mini-batch B one update has lifted it to 0.58; in mini-batch D three updates have lifted it to 0.65:

```python
old = torch.tensor([0.50, 0.50]).log()
new = torch.tensor([0.58, 0.65]).log().requires_grad_()
A = torch.tensor([1.0, 1.0])
loss, ratio = ppo_token_losses(new, old, A, torch.ones(2))
grad, = torch.autograd.grad(loss.sum(), new)
print("ratio", ratio.detach().numpy().round(2))
print("loss ", loss.detach().numpy().round(2))
print("grad ", grad.numpy().round(2))                  # d loss / d log_prob
```

```text
ratio [1.16 1.3 ]
loss  [-1.16 -1.2 ]
grad  [-1.16  0.  ]
```

At 1.16 the token is inside the band and its gradient keeps pushing the log-probability up. At 1.30 the minimum picks the clipped term, a constant, and the push stops. For a negative advantage it mirrors, and the dual clip caps a token whose ratio explodes:

```python
new = torch.tensor([0.45, 0.35, 0.50]).log().requires_grad_()
old = torch.tensor([0.50, 0.50, 0.05]).log()  # the last one was a 5% long shot
A = torch.tensor([-1.0, -1.0, -1.0])
# ... the same call and prints as above
```

```text
ratio [ 0.9  0.7 10. ]
loss  [0.9 0.8 3. ]
grad  [0.9 0.  0. ]
```

Below 0.8 the push down stops, and the long shot's loss of 10 is capped at 3 times the size of the advantage. The clip is a cheap trust region: improve, but not far from the policy that collected the data. Since the ratio always compares with the sampling weights, the band covers the drift over all four updates together. It is an incentive, not a hard bound: a clipped token stops being pushed, but updates on other tokens can still move it. That is why too many updates per batch backfire: more tokens land outside the band and their gradients go flat.

![The clip band from 0.8 to 1.2: the loss for positive and negative advantages, with 1.16 still pushed and 1.30 flat](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/clip-band.png)

### The leash: KL to a frozen reference

The ratio keeps each update local. To keep the whole run from wandering off there is the **reference model**, a frozen copy of the starting model. The KL divergence measures how far the policy has moved from it; per token it comes down to two log-probabilities. The sampled token is one draw from the policy, so its log-ratio to the reference is a one-sample estimate of the KL; that is why there are several estimators and why the plain one can go negative. The ratio compares with the sampling weights of a few updates ago; KL compares with the start. The three usual per-token estimators, with $$\pi$$ the policy's probability of the sampled token, $$\pi_{\text{ref}}$$ the reference's, and $$r = \pi_{\text{ref}} / \pi$$:

$$ k_1 = \log \frac{\pi}{\pi_{\text{ref}}} \qquad k_2 = \frac{1}{2} \Big(\log \frac{\pi}{\pi_{\text{ref}}}\Big)^2 \qquad k_3 = r - \log r - 1 $$

verl implements them with `logprob` for $$\log \pi$$ and `ref_logprob` for $$\log \pi_{\text{ref}}$$ ([`core_algos.py:2228-2245`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L2228-L2245); two branches and a citation comment trimmed):

```python
    if kl_penalty in ("kl", "k1"):
        return logprob - ref_logprob

    if kl_penalty in ("mse", "k2"):
        return 0.5 * (logprob - ref_logprob).square()

    if kl_penalty in ("low_var_kl", "k3"):
        kl = ref_logprob - logprob
        # For numerical stability
        kl = torch.clamp(kl, min=-20, max=20)
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return torch.clamp(kld, min=-10, max=10)
```

If the policy now gives a token 0.60 where the reference gives 0.30:

```python
lp, ref = torch.tensor(0.60).log(), torch.tensor(0.30).log()
for k in ("k1", "k2", "k3"):
    print(k, round(kl_penalty_forward(lp, ref, k).item(), 3))
```

```text
k1 0.693
k2 0.24
k3 0.193
```

k1 is the plain log of the ratio, about 0.7. The default for the loss is k3, `low_var_kl`: always non-negative and much less noisy than k1.

The penalty discourages reward hacking, odd language and collapse onto one style. It is optional: verl only creates the reference model if a KL term is on, and both switches default to off ([`verl/trainer/ppo/utils.py:75-79`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/utils.py#L75-L79), re-wrapped to fit the page):

```python
def need_reference_policy(
    config: DictConfig,
) -> bool:
    """Given the config, do we need ref policy."""
    return config.algorithm.get("use_kl_in_reward", False) \
        or config.actor_rollout_ref.actor.use_kl_loss
```

The KL can enter in two places. Classic PPO subtracts it from the reward (`use_kl_in_reward`), so it reaches the policy through the advantage like any other reward. GRPO-style training adds it to the loss (`use_kl_loss`), commonly with `kl_loss_coef: 0.001`, where it is differentiated directly. There is also an optional entropy bonus, which pays the model to keep its choices spread out. Put together, the actor's loss is (ours, condensed from [`verl/workers/utils/losses.py:162-180`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/workers/utils/losses.py#L162-L180)):

```python
actor_loss = pg_loss - entropy_coeff * entropy + kl_loss_coef * kl
```

Most GRPO recipes set `entropy_coeff` to 0. Some recent ones drop the leash as well, for example DAPO ([arXiv 2503.14476](https://arxiv.org/abs/2503.14476)), a 2025 GRPO variant: a rule reward has less to hack, reasoning wants to move far from the start, and no reference saves a model's memory and a forward pass per step. We come back to that under GRPO.

![The frozen reference on a leash: 0.60 under the policy against 0.30 under the reference, and how this differs from the importance ratio](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/kl-leash.png)

### The critic and GAE

Three things with similar-sounding jobs meet here, and they are easy to mix up:

| | What it is | Input | Output | Trained |
|---|---|---|---|---|
| scorer (a rule, or the reward model) | a function or a frozen network | a finished answer | one score for the whole answer | before RL, on people's rankings; never during it |
| critic | a second network, trained alongside the policy | the prompt and the answer up to a token | a prediction, at every token, of the score the answer will end up with | during RL, on the scorer's outputs |
| GAE | a formula, not a network | the scorer's score and the critic's predictions | one advantage per token | not trained |

So the scorer says how the answer turned out, the critic says what was expected, and GAE subtracts the second from the first. With verl's default settings it is exactly that: the advantage of a token is the final score minus the critic's prediction at that token. The reward model, when the scorer is one, relates to GAE only as the source of one of its two inputs. In RLHF the advantage of a token is therefore the reward model's score for the answer minus the critic's prediction at that token: a score of 1.3 against a prediction of 0.4 gives +0.9. In our example the rule's 1 takes the place of the 1.3.

Back to the baseline. Classic PPO gets it from a **critic**: a second network, usually as large as the policy, whose scalar head predicts at every token the reward to expect from there. In verl it is a language-model backbone with a one-output head, and each value is read one position before its token, so it sees the prompt and the answer so far but not the outcome. Advantages come from generalized advantage estimation, GAE ([arXiv 1506.02438](https://arxiv.org/abs/1506.02438)). Its building block is `delta`, the critic's one-step surprise (the TD-error in the code comment): this token's reward, plus the guess at the next token, minus the guess here. GAE blends those surprises backwards through the response, with `gamma` (discount) and `lam` (how far back each surprise reaches; below 1 it leans more on the critic's guesses and less on the sampled outcome). As a recursion that runs from the last token back to the first, with $$r_t$$ the reward on token $$t$$, $$V_t$$ the critic's value, $$\delta_t$$ (delta) the surprise, $$\gamma$$ and $$\lambda$$ the two settings, and $$A_t$$ the advantage:

$$ \delta_t = r_t + \gamma V_{t+1} - V_t \qquad A_t = \delta_t + \gamma \lambda A_{t+1} \qquad \text{return}_t = A_t + V_t $$

In verl's loop `values` holds $$V_t$$, `lastgaelam` carries $$A_{t+1}$$ into the next iteration, and `gamma` and `lam` are $$\gamma$$ and $$\lambda$$ ([`core_algos.py:244-263`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L244-L263), re-wrapped to fit the page):

```python
    with torch.no_grad():
        nextvalues = 0
        lastgaelam = 0
        advantages_reversed = []
        gen_len = token_level_rewards.shape[-1]

        for t in reversed(range(gen_len)):
            delta = token_level_rewards[:, t] + gamma * nextvalues \
                - values[:, t]
            lastgaelam_ = delta + gamma * lam * lastgaelam

            # skip values and TD-error on observation tokens
            nextvalues = values[:, t] * response_mask[:, t] \
                + (1 - response_mask[:, t]) * nextvalues
            lastgaelam = lastgaelam_ * response_mask[:, t] \
                + (1 - response_mask[:, t]) * lastgaelam

            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)

        returns = advantages + values
        advantages = verl_F.masked_whiten(advantages, response_mask)
    return advantages, returns
```

verl's defaults are `gamma: 1.0` and `lam: 1.0`, and the reward sits only on the last token, so the sum collapses: every middle guess is added once and subtracted once, leaving the final reward minus the guess at this token, $$A_t = R - V_t$$. Run it on our correct answer `48 + 24 = 72 #### 72` as 7 tokens, with illustrative critic values rising from 0.4 to 0.94. The example skips the last line, `masked_whiten`, which subtracts the batch mean from the advantages and divides by the batch standard deviation (so a small positive advantage can come out negative):

```python
rewards = torch.tensor([[0, 0, 0, 0, 0, 0, 1.0]])
values  = torch.tensor([[0.40, 0.42, 0.45, 0.47, 0.55, 0.90, 0.94]])
adv, ret = gae(rewards, values, torch.ones(1, 7))
print("advantages", adv.numpy().round(2))
print("returns   ", ret.numpy().round(2))
```

```text
advantages [[0.6  0.58 0.55 0.53 0.45 0.1  0.06]]
returns    [[1. 1. 1. 1. 1. 1. 1.]]
```

Every token gets its own advantage: big while the outcome looked uncertain, almost none once it was clear. The return, advantage plus value, is the reward still to come; with one undiscounted reward at the end it is 1 on every token of a correct answer and 0 on a wrong one. The critic is trained by regression onto the returns.

![The critic's per-token values under the answer, and the GAE recursion](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/gae.png)

### One PPO step through four models

Follow one PPO step through all four models.

1. **Generate and score.** The prompt asks for reasoning ending in `####` and the answer, so the checker can find it. Ours ends `#### 72`; compared with the ground truth (which the model never sees) it scores 1, on the last token.
2. **Three forward passes, no gradients.** Each model reads the prompt and the answer in one pass and, at every position, looks up the probability of the token that was actually written (the critic outputs a value instead). Token ids travel, not the sampler's probabilities. The actor gives the final `72` 0.5 (log -0.7): the old log-probs. The reference gives it 0.3 (log -1.2), for the KL; the numbers below leave the KL term off. The critic predicts the values above.
3. **The driver**, the single controller process that holds the batch, runs GAE: +0.6 on the first token, returns of 1. The reward splits here: the actor sees only advantages, the critic gets returns as its target. verl then whitens the advantages over the batch ([`masked_whiten`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/utils/torch_functional.py#L329-L346)); the example keeps the raw 0.6.
4. **Two models train**, each with a second forward pass, gradients on. The second pass is needed because step 2 ran once, on the weights W0 that sampled the batch, and saved old log-probs for all four mini-batches. By the time a later mini-batch trains, earlier updates have changed the weights. Old log-probs, advantages and returns enter only as fixed numbers. Say `48`, the first token, was sampled at 0.40 and an update has raised it to 0.44:

```python
# 1.0 and 0.6, from the GAE run above
ret0, adv0 = ret[0, 0].item(), adv[0, 0].item()

# critic: half the squared error to the return
# (verl's compute_value_loss, before its clip)
v = torch.tensor(0.40, requires_grad=True)
vf_loss = 0.5 * (v - ret0) ** 2
vf_loss.backward()
print(f"critic loss {vf_loss.item():.2f}  d/dV {v.grad.item():.2f}")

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
critic loss 0.18  d/dV -0.60
ratio 1.10  term -0.66
d term / d logits [-0.37  0.2   0.11  0.07]
```

The critic's gradient, value minus return, is -0.6, so its value moves up toward 1. For the actor, the term's derivative with respect to the log-prob is the term itself, -0.66; through the softmax the logit of `48` gets -0.66 x (1 - 0.44), about -0.37, and goes up, while every other logit gets +0.66 times its probability and goes down. Past a ratio of 1.2 all of these would be zero.

Step 5 is the **sync**: the actor's new weights are copied to the rollout.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/ppo-step-poster.png">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/ppo-step.webm" type="video/webm">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/ppo-step.mp4" type="video/mp4">
</video>

_One PPO step: token ids fan out to the actor, the reference and the critic; their per-token rows go to the driver; advantages and returns come back._

Four large models, two of them training, and a fifth if the score comes from a learned reward model. And the critic is hard to train on sparse rewards: with the only signal at the last token and a policy that keeps changing under it, there is little to learn the value of token seventeen from. Can we get the baseline without a critic?

## DeepSeek-R1: a reward you can check

On January 20, 2025, DeepSeek released R1 ([arXiv 2501.12948](https://arxiv.org/abs/2501.12948)), a model that reasons before it answers. Its research sibling **R1-Zero** started from the pretrained DeepSeek-V3-Base and was trained with RL only: no reasoning examples to imitate, no supervised fine-tuning first.

The reward was not a network. It was two rules:

- **accuracy:** for math, is the final answer in the box correct; for code, do the test cases pass
- **format:** is the reasoning between `<think>` and `</think>`

The paper says a neural reward model "may suffer from reward hacking"; a rule that checks the answer cannot be flattered. Our GSM8K scorer is the same kind of rule, and it removes all of RLHF's step 2: no rankings, no reward model to train, host or distrust.

![DeepSeek-R1-Zero: RL only from a base model, with a reward of two rules, accuracy and format](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/r1-zero-rules.png)

### What came out, and what it took

On AIME 2024, R1-Zero's pass@1 (solved on the first try) rose from 15.6% at the start of training to 77.9% at the end. That is the current version of the paper (v2, and the Nature version); the January 2025 preprint reported 71.0%.

Its answers also got longer, though nothing in the reward asks for length: the model found that reasoning for more tokens gets more answers right (in v2, part of the growth follows a raise of the maximum generation length from 32,768 to 65,536 tokens at step 8.2k). Generation is where the time goes, and it gets more expensive as the run succeeds. The settings (values from the paper; key names ours):

```text
samples_per_question = 16
questions_per_step   = 32         # 512 answers per step
temperature          = 1.0
# toward a reference replaced by the current policy every 400 steps
kl_coef              = 0.001
steps                = 10_400
```

One caution: the released R1 is not pure RL. It adds cold-start fine-tuning on thousands of long reasoning examples, reasoning RL, fine-tuning on about 600k reasoning and 200k non-reasoning samples, and a last RL stage with learned reward models for prompts no rule can check. Rules cover what can be verified; preferences still need a judge.

![R1-Zero's AIME 2024 pass@1 from 15.6% to 77.9%, its GRPO settings, and the four-stage pipeline of the released R1](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/r1-results.png)

And there is no critic: sixteen answers per question were enough to tell which were better than expected.

## GRPO: the group is the baseline

GRPO, group relative policy optimization, from the DeepSeekMath paper ([arXiv 2402.03300](https://arxiv.org/abs/2402.03300)): sample several answers per prompt and let the group be the baseline. For answer $$i$$ in a group with scores $$R$$, the advantage is its score minus the group mean, divided by the group standard deviation, and every token of that answer gets the same value ($$\epsilon$$ only guards against dividing by zero):

$$ A_i = \frac{R_i - \text{mean}(R)}{\text{std}(R) + \epsilon} $$

A larger group costs proportionally more generation and gives a steadier mean; verl's example uses 5, R1 used 16. verl samples at `temperature: 1.0` by default, so the group shows what the policy really believes. The whole estimator ([`core_algos.py:304-331`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L304-L331), re-wrapped to fit the page), where `index` holds a prompt id per answer:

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

Wrapped as `grpo_advantage(token_level_rewards, response_mask, index, epsilon=1e-6, norm_adv_by_std_in_grpo=True)` and run on our eight answers:

```python
# ours: eight answers to the clips question, 7 tokens each,
# the score on the last token
R = torch.tensor([1., 0, 0, 1, 0, 0, 1, 0])
def as_tokens(R):
    r = torch.zeros(8, 7); r[:, -1] = R
    return r
mask, uid = torch.ones(8, 7), ["clips"] * 8

print(f"mean {R.mean():.3f}  std {R.std():.4f}  (divides by n - 1 = 7)  "
      f"std over n {R.std(correction=0):.3f}")
adv, _ = grpo_advantage(as_tokens(R), mask, uid)
print("advantages per answer", adv[:, 0].numpy().round(2))
print("answer 0, every token", adv[0].numpy().round(2))
```

```text
mean 0.375  std 0.5175  (divides by n - 1 = 7)  std over n 0.484
advantages per answer [ 1.21 -0.72 -0.72  1.21 -0.72 -0.72  1.21 -0.72]
answer 0, every token [1.21 1.21 1.21 1.21 1.21 1.21 1.21]
```

The standard deviation is about 0.52 because `torch.std` divides by n - 1. Each correct answer gets +1.21 and each wrong one -0.72 on every token: GRPO gives up per-token credit and judges the answer as a whole (the ratio and clip still act per token). Dividing by the std puts every prompt's advantages on one scale, whatever the range of its scores. The loss is PPO's clipped loss plus the KL term. The function returns the same tensor twice because there is no critic to train on returns.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/group-baseline-poster.png">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/group-baseline.webm" type="video/webm">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/group-baseline.mp4" type="video/mp4">
</video>

_Eight answers, scores 1 0 0 1 0 0 1 0, a mean line at 0.375: correct answers wash to +1.21 on every token, wrong ones to -0.72._

No critic means no second trained network. And if all eight answers get the same score, the prompt contributes no policy gradient:

```python
adv, _ = grpo_advantage(as_tokens(torch.ones(8)), mask, uid)  # all eight right
print("all correct          ", adv[:, 0].numpy().round(2))
```

```text
all correct           [0. 0. 0. 0. 0. 0. 0. 0.]
```

So GRPO learns only from prompts at the edge of the model's ability, and entropy collapse starves it: identical answers get identical scores. DAPO's **dynamic sampling** filters out groups with identical scores and keeps generating until the batch is full of mixed ones. In verl that is `algorithm.filter_groups.enable=True` ([`docs/algo/dapo.md`](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/dapo.md)).

Does it work? In verl's published GSM8K scores ([`docs/algo/baseline.md`](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/baseline.md)), Qwen2.5-0.5B-Instruct solves 49.6% as released (a figure verl takes from the model's release blog), and after training on these ones and zeros, 56.7% with PPO and 54.3% with GRPO on a rank-32 LoRA adapter. The two runs are not like-for-like: the GRPO one trains only the adapter, with different batch settings.

![GSM8K test score published by verl: 49.6 as released, 56.7 with PPO, 54.3 with GRPO-LoRA](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/grpo-gsm8k.png)

### One GRPO step

The same five steps with the same answer, so you can see what changes.

1. **Generate and score** a group of eight answers, all tagged with one prompt id: 1, 0, 0, 1, 0, 0, 1, 0.
2. **Two forward passes**, no gradients: the actor's old log-probs (log 0.5 for our final `72`) and the reference's (log 0.3). No critic, no value pass.
3. **The driver** groups by prompt id: +1.21 on all seven tokens of our answer.
4. **Only the actor trains**, with its own pass as in PPO. Update one (mini-batch A) turned W0 into W1; our answer, in mini-batch B, trains on W1, when W0's 0.5 exists only in the snapshot.
5. **Sync**, exactly as in PPO.

Step 4 for the final `72`, at 0.50 under W0, 0.58 under W1, and 0.30 under the reference:

```python
# "72" first, under W1
logits = torch.tensor([0.58, 0.17, 0.10, 0.15]).log().requires_grad_()
logp = torch.log_softmax(logits, -1)[0]
old_logp, ref_logp = torch.tensor(0.50).log(), torch.tensor(0.30).log()
A, kl_coef = 1.2076, 0.001

ratio = torch.exp(logp - old_logp)  # 1.16, inside [0.8, 1.2]: no clipping
pg = -ratio * A
# k3 / low_var_kl, as in kl_penalty_forward above
r = ref_logp - logp
kl = torch.exp(r) - r - 1
loss = pg + kl_coef * kl

g_logp, = torch.autograd.grad(loss, logp, retain_graph=True)
loss.backward(retain_graph=True)
print(f"ratio {ratio.item():.2f}  pg {pg.item():.2f}  r {r.item():.2f}  "
      f"k3 {kl.item():.2f}  loss {loss.item():.4f}")
print(f"d loss / d logp {g_logp.item():.4f}  "
      f"(KL part {kl_coef * (1 - 0.30 / 0.58):+.5f})")
print("d loss / d logits", logits.grad.numpy().round(2))
```

```text
ratio 1.16  pg -1.40  r -0.66  k3 0.18  loss -1.4006
d loss / d logp -1.4003  (KL part +0.00048)
d loss / d logits [-0.59  0.24  0.14  0.21]
```

The clipped term contributes -1.40, the KL term a tiny pull back toward the reference, about +0.0005; the logit of `72` gets about -0.59 and goes up.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/grpo-step-poster.png">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/grpo-step.webm" type="video/webm">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/grpo-step.mp4" type="video/mp4">
</video>

_One GRPO step: a group of eight answers, two forward passes, the driver groups by prompt id, and only the actor trains._

### Without a reference

With both KL switches off, as in DAPO, `need_reference_policy` returns `False`, verl never builds the reference worker, step 2 is one pass, and the loss loses its second term:

```python
# the clip term alone
g_noref, = torch.autograd.grad(pg, logp, retain_graph=True)
print(f"no reference: loss {pg.item():.4f}  "
      f"d loss / d logp {g_noref.item():.4f}")
```

```text
no reference: loss -1.4008  d loss / d logp -1.4008
```

Now nothing remembers where training started, and over hundreds of steps the policy can drift as far as the reward pulls it. That is the point for long chains of thought, and the risk: a gameable reward will be gamed, style and skills can wander, outputs can narrow. Reference-free recipes rely on rewards that are hard to fool and watch entropy and validation scores.

| Setup | Large models | Trained |
|---|---|---|
| PPO | 4: actor, rollout, reference, critic | 2 |
| GRPO | 3: actor, rollout, reference | 1 |
| GRPO without a reference | 2: actor, rollout | 1 |

A learned reward model, where the scorer is one, adds one more to each row. That is GRPO's saving: the group replaced a network.

![Model count: PPO four models with two training, GRPO three with one, GRPO without a reference two](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/model-count.png)

### The knobs that change the objective

Two details of GRPO matter more than they look, and verl exposes both as configuration switches.

**Dividing by the standard deviation** inflates the advantages of prompts that are almost always or almost never solved. A 2025 analysis ([arXiv 2503.20783](https://arxiv.org/abs/2503.20783)) called this a difficulty bias and proposed **Dr. GRPO**: keep the mean, drop the division (and aggregate the loss differently, below). In verl, `algorithm.norm_adv_by_std_in_grpo=False` (default `True`):

```python
# Dr. GRPO
adv, _ = grpo_advantage(as_tokens(R), mask, uid, norm_adv_by_std_in_grpo=False)
print("no std (Dr. GRPO)    ", adv[:, 0].numpy().round(3))
```

```text
no std (Dr. GRPO)     [ 0.625 -0.375 -0.375  0.625 -0.375 -0.375  0.625 -0.375]
```

**How per-token losses become one number**, `actor.loss_agg_mode`, implemented by [`agg_loss`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py#L1140-L1206) with five modes. The original GRPO paper averages tokens within each answer, then answers (`seq-mean-token-mean`). The default, `token-mean`, averages over every token in the mini-batch, so long answers weigh in proportion to their length. To see the difference, differentiate verl's `agg_loss` with respect to per-token losses for a 2-token and an 8-token answer, and add up each answer's weight:

```python
lens = torch.tensor([[1., 1, 0, 0, 0, 0, 0, 0],
                     [1., 1, 1, 1, 1, 1, 1, 1]])
for mode in ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"]:
    loss_mat = torch.ones(2, 8, requires_grad=True)
    agg_loss(loss_mat, lens, mode).backward()
    w = (loss_mat.grad * lens).sum(-1)          # total weight of each answer
    print(f"{mode:24s} short {w[0]:.3f}  long {w[1]:.3f}")
```

```text
token-mean               short 0.200  long 0.800
seq-mean-token-mean      short 0.500  long 0.500
seq-mean-token-sum-norm  short 0.125  long 0.500
```

verl keeps token mean in its GRPO examples, since the per-answer mode can be unstable for long chains of thought; Dr. GRPO uses the third, which divides by a constant, the padded length (8 here). Add a higher upper clip (`clip_ratio_high` above `clip_ratio_low`, DAPO's clip-higher) and you can see why so many GRPO variants are one code path with different settings.

![Two knobs: dividing by the group std, and how token losses are aggregated; plus a higher upper clip](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/grpo-knobs.png)

## Back to preferences: why DPO

A rule needs an answer that can be checked. Is this reply clear? Polite? The summary you wanted? For those we are back where RLHF started: a person or a stronger model picks the better of two answers. In May 2023 a paper ([Direct Preference Optimization, arXiv 2305.18290](https://arxiv.org/abs/2305.18290)) asked: with pairs in hand, chosen and rejected, can you train on them directly? Yes: no reward model, no sampling during training, no RL loop, though it keeps a frozen reference. It was cheap enough to change who could do it. Zephyr-7B ([arXiv 2310.16944](https://arxiv.org/abs/2310.16944)) was aligned this way from 64k prompts with 4 answers each scored by a stronger model, no human labels, typically in two to four hours on 16 A100s.

![Questions a rule cannot check; pairs judged by a person or a stronger model; DPO removes the reward model, sampling and the RL loop](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/dpo-why.png)

## DPO: the policy is the reward model

DPO starts from PPO's objective, reward minus a KL leash, and gets to a loss with no reward in it in five lines. Here $$\pi$$ is the policy, $$\pi_{\text{ref}}$$ the frozen reference, $$r$$ the reward, $$y_w$$ and $$y_l$$ the chosen and the rejected answer, and $$\beta$$ (beta) how hard the leash pulls (0.1 in the example below):

$$ \max_{\pi} \ \mathbb{E}\big[r(x, y)\big] - \beta \, \text{KL}(\pi \,\|\, \pi_{\text{ref}}) \tag{1} $$

$$ \pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \, \exp\big(r(x, y) / \beta\big) \tag{2} $$

$$ r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) \tag{3} $$

$$ P(y_w \text{ beats } y_l) = \sigma\big(r(x, y_w) - r(x, y_l)\big) \tag{4} $$

$$ L_{\text{DPO}} = -\log \sigma\Big(\beta \Big[\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big]\Big) \tag{5} $$

Line 1 is the objective. Line 2 says the best policy under a leash is the reference, reweighted toward high-reward answers; $$Z$$ only normalizes, and depends on the prompt alone. Line 3 turns that around: any policy implies a reward under which it would be the optimum. DPO does not assume the model is optimal; it trains the policy until its implied reward ranks the labeled pairs correctly. Line 4 is the Bradley-Terry model, the same pairwise sigmoid that trained RLHF's reward model. Put line 3 into line 4 and $$\beta \log Z(x)$$, the same for both answers, cancels. What is left is line 5: take the policy's log-ratio to the reference for the chosen and the rejected answer, subtract, scale by beta, and minimize minus the log-sigmoid. In the code below those are `pi_logratios`, `ref_logratios` and `logits`, grouped per model instead of per answer.

![The DPO loss as a code sketch with its symbols named, and the chosen and rejected answers' log-ratios to the reference](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/dpo-derivation.png)

verl core has no DPO trainer. The loss lives in the SPIN recipe of the separate [verl-recipe](https://github.com/verl-project/verl-recipe) repository, ([`spin/core_algos.py:131-158`](https://github.com/verl-project/verl-recipe/blob/21892b92/spin/core_algos.py#L131-L158), trimmed and re-wrapped to fit the page):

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

With the defaults (`label_smoothing=0.0`, `loss_type="sigmoid"`) the loss is one line, `-F.logsigmoid(beta * logits)`. The function is called online because the recipe samples its own pairs; the loss is the same for a fixed dataset.

The implicit reward is beta times the log-ratio to the reference: the policy is its own reward model. The gradient raises the chosen answer and lowers the rejected one, weighted by how wrong the implicit reward currently ranks them.

### One DPO step

Same example, same layout. Chosen: `48 + 24 = 72 #### 72`. Rejected: `48 + 24 = 96 #### 96`.

1. **No rollout, no reward function**: the batch is pairs from a fixed dataset.
2. **The frozen reference** sums each answer's token log-probs. Say the shared start `48 + 24 =` is -1.8 in both; the rest adds -1.4 (chosen, total -3.2) and -2.3 (rejected, total -4.1). This can be precomputed once.
3. **The policy** reads the same answers, gradients on. At step 0 it equals the reference: loss log 2. Later, say the shared start is -1.7 and the rests -1.1 and -3.0: totals -2.8 (0.4 above the reference) and -4.7 (0.6 below).
4. **Loss and gradient:**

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

Margin beta x (0.4 - (-0.6)) = 0.1, sigmoid 0.525, loss 0.644. The margin's gradient is -sigmoid(-0.1) = -0.475, so every token of the chosen answer gets -0.1 x 0.475, about -0.048, and goes up, and every token of the rejected one +0.048. The shared start gets both, summing to zero: the signal goes to the tokens from where the answers diverge. The better a pair is already ranked, the smaller the push.

Step 5 has **no sync**: there is no sampler.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/dpo-step-poster.png">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/dpo-step.webm" type="video/webm">
  <source src="/assets/images/rl-primer-rlhf-ppo-grpo-dpo/dpo-step.mp4" type="video/mp4">
</video>

_One DPO step: pairs from a dataset, reference log-probs that can be precomputed, the policy's log-probs, the loss, and no sync._

Two large models, the policy and a precomputable reference; no sampler, reward model, critic or advantages. To the systems side DPO is fine-tuning with paired batches. The online variant samples two answers from the current policy, scores them, calls the better one chosen and applies the same loss, which brings back the rollout copy and the sync; it is the version in the verl ecosystem.

## What the reward means, algorithm by algorithm

A reward in verl is one number per finished answer, from **a rule** (the GSM8K scorer; for code, the fraction of tests passed), **a learned reward model** (trained with the same pairwise loss as DPO; judges helpfulness, can be fooled), or **any custom function** (say, correctness plus a format bonus). Each algorithm uses it differently.

**PPO uses it as an absolute target.** With the KL in the reward, each token first pays a penalty, in verl's `apply_kl_penalty` ([`ray_trainer.py:78-117`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/ray_trainer.py#L78-L117)) with the default k1 estimator:

```python
    token_level_rewards = token_level_scores - beta * kld
```

```python
old_logp, ref_logp, beta = math.log(0.50), math.log(0.30), 0.001
kld = old_logp - ref_logp
print(f"KL on the final 72: {kld:.2f}   "
      f"last-token reward: {1 - beta * kld:.4f}")
```

```text
KL on the final 72: 0.51   last-token reward: 0.9995
```

Scale matters for the critic (10x rewards, 10x values); the actor sees rewards only after GAE and whitening.

**GRPO uses it only relative to the group.** Multiply every score by 10 and add 5, and the advantages do not move:

```python
# rescale every reward
adv, _ = grpo_advantage(as_tokens(10 * R + 5), mask, uid)
print("10R + 5              ", adv[:, 0].numpy().round(2))
```

```text
10R + 5               [ 1.21 -0.72 -0.72  1.21 -0.72 -0.72  1.21 -0.72]
```

Only the ranking and relative gaps matter, unless you drop the division (Dr. GRPO).

**DPO has no reward function during training**; the label was decided earlier. Its implicit rewards in the run above, +0.04 and -0.06, differ by exactly the margin 0.1, and sigmoid 0.525 is the probability the model currently gives the chosen answer being better.

So the same word means three things: an absolute target for PPO, a ranking within a group for GRPO, and an implicit score that DPO sets by itself.

![What the reward means: an absolute target for PPO, a ranking within a group for GRPO, an implicit score for DPO](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/reward-meaning.png)

## Which one do I use

Start from the signal you have, not from the algorithm. DPO is offline (fixed pairs, no generation, policy plus reference); GRPO is online (fresh samples every step, an explicit scorer, generation as the dominant cost). Online DPO blurs the line: the same blocks as GRPO with a different loss. Every method here is the same few parts, wired differently.

| You have | Use | You need | Watch |
|---|---|---|---|
| a program that can check the answer (math, code with tests, an output format, a tool call that succeeds) | GRPO | the checker, a fast sampler, prompts hard enough that some samples fail | the reward curve, entropy, response length |
| pairs: this answer is better than that one | DPO | the pair dataset and a frozen copy of the starting model | it trains like fine-tuning and is only as good as the pairs; it never sees the model's own new mistakes |
| a quality no rule can check, and you want the model to keep exploring | a learned reward model in the loop (the original RLHF), with PPO and a critic or GRPO and a group | a reward model | a model that learns to please the scorer |

Real systems mix them: DeepSeek-R1 used rules for reasoning and learned rewards for everything else. And one cost rule covers all of it: anything that samples (PPO, GRPO, online DPO) pays for generation at every step; anything that does not (DPO) pays only for training.

![Start from the signal you have: a checker -> GRPO, pairs -> DPO, an unverifiable quality -> a learned reward model in the loop](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/which-one.png)

## Cheat sheet

![PPO, GRPO and DPO on one card: models, signal, baseline and loss](/assets/images/rl-primer-rlhf-ppo-grpo-dpo/cheat-sheet.png)

| | PPO | GRPO | DPO |
|---|---|---|---|
| Models | actor, rollout, reference, critic | actor, rollout, reference (optional) | policy, reference |
| Signal | one reward per answer | a group of n rewards per prompt | a chosen vs rejected pair |
| Baseline | the critic's value per token | the group's mean and std | none: an implicit reward |
| Loss | clipped ratio x advantage, + a KL leash | the same clipped loss | `-logsigmoid(margin)`, margin scaled by beta |

Underneath PPO and GRPO is one loop: generate, score, turn the scores into advantages, update, and sync the new weights back to the sampler. DPO keeps only the update.

- [verl](https://github.com/verl-project/verl), pinned here at [`3fdf2b5488`](https://github.com/verl-project/verl/tree/3fdf2b5488): [`core_algos.py`](https://github.com/verl-project/verl/blob/3fdf2b5488/verl/trainer/ppo/core_algos.py) for the estimators and losses, the [GRPO](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/grpo.md) and [DAPO](https://github.com/verl-project/verl/blob/3fdf2b5488/docs/algo/dapo.md) docs; [verl-recipe](https://github.com/verl-project/verl-recipe) for the online DPO loss
- RLHF: [InstructGPT, arXiv 2203.02155](https://arxiv.org/abs/2203.02155); [PPO, arXiv 1707.06347](https://arxiv.org/abs/1707.06347); [GAE, arXiv 1506.02438](https://arxiv.org/abs/1506.02438)
- GRPO and R1: [DeepSeekMath, arXiv 2402.03300](https://arxiv.org/abs/2402.03300); [DeepSeek-R1, arXiv 2501.12948](https://arxiv.org/abs/2501.12948); [Dr. GRPO, arXiv 2503.20783](https://arxiv.org/abs/2503.20783)
- DPO: [Direct Preference Optimization, arXiv 2305.18290](https://arxiv.org/abs/2305.18290); [Zephyr, arXiv 2310.16944](https://arxiv.org/abs/2310.16944)
- The video: [The RL Primer You'll Finally Understand: RLHF, PPO, GRPO, DPO](https://youtu.be/ih3ilunuQgU)

The worked numbers in this post (0.375, 0.5175, +1.21 and -0.72, the ratios 1.16 and 1.30, the critic loss 0.18 and the logit gradient -0.37, the k3 value 0.18 and the GRPO gradient -1.40, the DPO margin 0.1, sigmoid 0.525 and loss 0.644, the reward 0.9995, the entropy values and the loss-aggregation weights) come from running the snippets above with PyTorch 2.15 on CPU. Their inputs (the probabilities 0.50, 0.58, 0.65 and 0.30, the critic values, the DPO log-probs) are illustrative, chosen to match the video. The verl excerpts are from verl at commit `3fdf2b5488`; the online DPO loss is from verl-recipe's `spin/core_algos.py`, which last changed in commit `21892b92`.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page, where the video sits at the top. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
