---
title: "The RL Primer You'll Finally Understand, Part 6: How a Reasoning Model Is Trained, End to End: DeepSeek-R1 and On-Policy Distillation"
list_title: "The RL Primer, Part 6: How a Reasoning Model Is Trained, End to End: DeepSeek-R1 and On-Policy Distillation"
date: 2026-12-05 22:06:00 -0800
description: "Every stage of DeepSeek-R1's training, from a pretrained base model to the chat model and the small models copied from it: R1-Zero, the cold start, RL with a language rule, the RL model as a data factory, the restart from the base, rules and reward models, and distillation. With the bill, the reward at each stage as code, and the scores after each stage. Then on-policy distillation, where the student writes and a teacher scores every token."
categories: [Machine Learning, Reinforcement Learning]
tags: [rl-primer, pytorch, reinforcement-learning, grpo, deepseek-r1, reward-models, distillation, on-policy-distillation, post-training]
math: true
image:
  path: /assets/images/rl-primer-6-reasoning-model-end-to-end/hero.png
  alt: "The RL Primer You'll Finally Understand, Part 6: how a reasoning model is trained, end to end: DeepSeek-R1 and on-policy distillation. The DeepSeek-R1 pipeline map: the base model, the R1-Zero proof run (15.6 -> 77.9), four stages (cold start, reasoning RL, rejection sampling and fine-tuning from the base, RL on all prompts) ending in R1 at 79.8, and distilled students. AIME 2024 pass@1, %, DeepSeek-R1 paper v2. Under it, a student writes and a teacher scores every token."
---

> **The series**
> 1. [GRPO and DeepSeek-R1](/2026/12/rl-primer-1-grpo-deepseek-r1/)
> 2. [PPO, RLHF, DPO](/2026/12/rl-primer-2-ppo-rlhf-dpo/)
> 3. [GAE, from Games to Agents](/2026/12/rl-primer-3-from-games-to-agents/)
> 4. [Training an Agent with RL: ReTool and DeepSWE](/2026/12/rl-primer-4-training-an-agent-with-rl/)
> 5. [Scaling the Loop](/2026/12/rl-primer-5-scaling-the-loop/)
> 6. How a Reasoning Model Is Trained: DeepSeek-R1 and On-Policy Distillation (this post)
> 
> Videos: [the RL Primer playlist](https://www.youtube.com/playlist?list=PLeIRgjzoRB9k). All parts: [posts tagged rl-primer](/tags/rl-primer/).
{: .prompt-info }

{% include embed/youtube.html id='9OdZ2l4xd5M' %}

This post follows one reasoning model, DeepSeek-R1, through every stage of its training: from a pretrained base model to the model people chat with, and to the small models copied from it. [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#deepseek-r1-and-the-switches) told the short version: its loop, run on a base model with a rule as the reward, lifted the score on a competition math test from 15.6% to 77.9%. That run is R1-Zero, and it is not the model people chat with. That model, R1, went through four stages of its own. Here is every stage, with Part 1's clips question (Natalia sold 48 clips in April and half as many in May; how many in all? The stored answer is 72) followed through all of them: at each stage, what the model writes and what the reward returns. It ends with the other way to learn from a teacher, on-policy distillation, which DeepSeek's V4 report uses in place of its mixed RL stage.

This is the open recipe, published by DeepSeek in the DeepSeek-R1 paper ([arXiv 2501.12948](https://arxiv.org/abs/2501.12948); [Nature, 2025](https://www.nature.com/articles/s41586-025-09422-z)). OpenAI, Google and Anthropic have not published theirs, and nothing in this post describes how their models are trained.

The pipeline listing and the snippets labelled "ours" are written for this post, and every number printed under a snippet comes from running it. The paper has two arXiv versions that differ in places: v1 (January 2025) and v2 (January 2026, the Nature paper with its supplement). Numbers here are from v2 unless v1 is named.

## The map: one base, one proof run, two rounds, and a copy

**The whole recipe fits on one card: one RL run that proves the idea, then fine-tuning and RL taking turns, and small models that copy the result.**

It starts from **the base model**, DeepSeek-V3-Base: pretrained on text, never fine-tuned. It has 671B parameters and is a mixture of experts: its expert layers hold many parallel blocks (experts), and each token passes through only a few of them, so 37B parameters are active per token. Off to one side runs **R1-Zero**: Part 1's loop on the base, with two rules as the reward. It shows that RL with rules alone can bring out reasoning, and its answers become raw material for stage 1. Then come four stages:

1. **The cold start:** fine-tune the base on thousands of readable examples.
2. **Reasoning RL:** RL on reasoning problems, with one more rule, for language.
3. **Rejection sampling and fine-tuning:** the stage-2 model writes hundreds of thousands of answers; the right ones are kept, and the base is fine-tuned again on them plus general data.
4. **RL on all prompts:** rules for problems a rule can check, learned reward models for the rest, but only for the last 400 of 1,700 steps.

And off the end, **distillation**: small models fine-tuned on the same answers, with no RL at all.

![The pipeline map in three lanes: the R1-Zero proof run on top (15.6 -> 77.9), whose answers feed stage 1; the four stages from DeepSeek-V3-Base to R1 in the middle (59.0, 74.0, 78.1, 79.8), with an amber arrow from the base to stage 3; distilled students at the bottom (Qwen-32B, 72.6).](/assets/images/rl-primer-6-reasoning-model-end-to-end/map.png)

_The map. Numbers are AIME 2024 pass@1 in percent (defined in the R1-Zero section; paper v2: 2.3 for R1-Zero's start, Table 3 for the stages, Table 16 for the student)._

The arrows carry the main point of the card. A white arrow hands the same model on to the next stage. The one amber arrow loads the base weights again: stage 3 does not start from stage 2. The violet arrows carry written answers, not weights: R1-Zero's answers into stage 1's examples, stage 2's answers into stage 3's data, and that data into the small models.

In code, the whole card is nine lines. We call this listing **the pipeline**; here it is in full (ours, a sketch), and each later section shows only the line it explains. `acc`, `fmt` and `lang` are rules, short functions that each return a score for an answer (accuracy, format, language); `rm` is a learned reward model; `by_kind(rule, rm + fmt)` uses the rule for reasoning prompts and the reward model plus `fmt` for general ones; `+` between them adds the scores they return. Each one is written out in the section of its stage.

```python
base = load("DeepSeek-V3-Base")     # 671B parameters, 37B active per token
zero = rl(base, reasoning_prompts, reward=acc + fmt, steps=10400)  # R1-Zero
dev1 = sft(base, cold_start)        # thousands, made from zero's answers
dev2 = rl(dev1, reasoning_prompts, reward=acc + fmt + lang)
data = rejection_sample(dev2, prompts) + general_data    # ~600k + ~200k
dev3 = sft(base, data)              # starts again from the base
r1 = rl(dev3, prompts_by_step, reward=by_kind(rule, rm + fmt) + lang,
        temperature=0.7, steps=1700)  # general prompts + rm: last 400 steps
student = sft(load("Qwen2.5-32B"), data)    # distillation: no rl call

def rl(actor, prompts, reward, temperature=1.0, steps=...):
    # Part 1's loop until steps updates are made: generate a group of
    # answers per prompt, score them with reward, weight each answer's
    # tokens by its advantage, update the actor, copy it to the sampler
    return actor                      # the trained copy

def sft(model, examples):           # fine-tuning: cross-entropy on examples

def rejection_sample(model, prompts):  # many answers each; keep right ones
```

It is pseudocode: the helpers are names we chose, not a real API. `rl` stands for [the loop](/2026/12/rl-primer-1-grpo-deepseek-r1/#that-is-grpo) that Part 1 built (GRPO, Group Relative Policy Optimization), run on the given prompts with the given reward; it returns the trained copy, the actor. `steps` counts optimizer updates, as the paper's steps do ("a training step refers to a single policy update operation", v2 Figure 1). `sft` is ordinary fine-tuning, the cross-entropy loss of [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#why-fine-tuning-is-not-enough). Both helpers train a copy and leave the model they are given untouched, so `base` still holds the pretrained weights when the `dev1` and `dev3` lines start from it. `dev1`, `dev2` and `dev3` are the paper's names for the intermediate checkpoints (DeepSeek-R1 Dev1, Dev2, Dev3). Each name on the left is a model, except `data`, which is a set of written answers.

## Who trains whom: the family tree

**R1-Zero and the R1 pipeline are two separate runs from the same base model. R1-Zero proved that RL alone brings out reasoning and was then set aside; only its answers carry over into R1's pipeline.**

The card above is drawn by stage. The same recipe drawn by model answers a different question: whose weights does each model start from, whose answers does it learn from, and which model only helps. A solid arrow means "these weights start from those" and carries the kind of training on it, SFT (fine-tuning) or RL. A dashed arrow means "these answers become training data for". A dotted line with a check means "judges or helps make data, and passes on no weights".

![The family tree. Solid arrows from V3-Base to R1-Zero (RL, set aside), to dev1 (SFT) and to dev3 (SFT); dev1 -> dev2 (RL); dev3 -> R1 (RL). Dashed arrows carry answers: R1-Zero's through cold_start into dev1's step, dev2's into data, and data into dev3 and the students. DeepSeek-V3, judge and data helper, joins the data node by a dotted check line.](/assets/images/rl-primer-6-reasoning-model-end-to-end/family-tree.png)

_The family tree, with the names the paper and the pipeline use. dev2 is greyed: its weights are dropped after it has written the data._

Model by model, with the line of the pipeline that makes each one:

- `base`, DeepSeek-V3-Base, pretrained and never fine-tuned, is the starting point of three runs.
- `zero`, R1-Zero, is RL straight on `base`, with two rules as the reward. It is a proof run. R1 does not continue from it: no arrow of weights leaves R1-Zero, only a dashed one, its answers, which become the cold-start examples. So the R1 pipeline is a second run from the same base that needs R1-Zero's answers first, not a branch trained beside it.
- `dev1` is `base` fine-tuned on those few thousand readable examples (the cold start).
- `dev2` is RL on `dev1`, with a third rule for language.
- `data` is not a model: it is `dev2`'s kept answers (about 600,000) plus about 200,000 general examples. After writing it, `dev2` is set aside.
- `dev3` is `base`, not `dev2`, fine-tuned on `data`: the answers are kept, the weights start again from the base.
- `r1`, the model people chat with, is RL on `dev3`, with rules where a rule exists and reward models for the rest.
- the students are smaller open models (Qwen, Llama) fine-tuned on the same `data`, with no RL.

One more model appears in the paper, and it is easy to confuse with the base: **DeepSeek-V3**, without "Base", is the chat model DeepSeek built from DeepSeek-V3-Base. In R1's recipe it never passes on weights. It judges answers where no rule can (stage 3), rewrites some cold-start examples, contributes part of the general data, and judges the answer pairs that train the helpfulness reward model.

## The bill: about $300,000, base model not included

**The big runs behind R1 cost about $294,000 of GPU time at the paper's price of $2 per H800 GPU hour, and the base model they start from is not in that number.**

The paper prices its runs as GPUs x hours x price (v2, B.4.4 and Table 7). In code (ours), with the paper's GPU counts and hours:

```python
# the bill: cost = N_GPU x hours x price (DeepSeek-R1 paper, Table 7)
n_gpu = 64 * 8          # 64 nodes x 8 H800 GPUs, both big runs
price = 2.0             # dollars per H800 GPU hour, the paper's assumption
runs = {"R1-Zero": 198, "R1 training": 80}   # wall-clock hours
total = 0
for name, hours in runs.items():
    gpu_h = n_gpu * hours                    # GPU hours = N_GPU x hours
    total += gpu_h
    print(f"{name:12s} {n_gpu} x {hours} h = {gpu_h:,} GPU h "
          f"-> ${gpu_h * price:,.0f}")
data_gpu_h = 5_000      # making the fine-tuning data: given as GPU hours
total += data_gpu_h
print(f"{'SFT data':12s} {data_gpu_h:,} GPU h -> ${data_gpu_h * price:,.0f}")
print(f"{'total':12s} {total:,} GPU h -> ${total * price:,.0f}")
```

```text
R1-Zero      512 x 198 h = 101,376 GPU h -> $202,752
R1 training  512 x 80 h = 40,960 GPU h -> $81,920
SFT data     5,000 GPU h -> $10,000
total        147,336 GPU h -> $294,672
```

The paper's table rounds these to $202K, $82K, $10K and $294K; the proof run alone is about two thirds of the bill. Not in it: pretraining DeepSeek-V3-Base (14.8 trillion tokens), earlier experiments with a smaller model, the people who wrote and checked examples, and the small distilled models. What each model adds to the scores is in [the card at the end](#the-family-on-one-card-with-scores).

![The bill: about $300K of GPU time at $2 per H800 GPU hour (paper v2, Table 7). One bar, $294K, whose first part, R1-Zero, the proof run, $202K, is about 2/3 of it. A dashed box, not in the number: pretraining the base model, earlier experiments, people writing and checking examples, the distilled models.](/assets/images/rl-primer-6-reasoning-model-end-to-end/bill.png)

_The bill as the paper prices it (v2, Table 7)._

## The base model: RL pushes up what is already there

**A prompt on which the model writes no right answer gives GRPO's accuracy reward nothing to push, and in the paper's tests RL improved large base models but not small ones; so the recipe starts from a large base that already solves some problems.**

Recall how Part 1's loop learns. It writes a group of answers to each prompt, scores them, and pushes up the answers that scored above the group's mean. With $$r_i$$ the score of answer $$i$$, 1 if right and 0 if wrong, and $$\text{mean}(r)$$ the mean score of its group, the advantage of answer $$i$$ is

$$ A_i = r_i - \text{mean}(r) $$

and GRPO then divides it by the group's spread, $$\text{std}(r) + \epsilon$$, which changes the size but never the sign ([Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage)). The advantage weights the log-probabilities of each answer's own sampled tokens in the loss: positive pushes them up, negative down. It is a plain number, so the gradient flows through the model, never through the checker. Say the base model writes 16 answers to the clips question and 9 say 72, and take a competition problem where none of the 16 is right. In code (ours; the 16 scores are illustrative):

```python
import torch

# 16 answers each; 1 = right, 0 = wrong (illustrative, ours)
clips = torch.tensor([1., 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1])
hard = torch.zeros(16)                  # a hard problem: none right
scores = torch.stack([clips, hard])     # [P, 16], P = 2 prompts
mean = scores.mean(dim=1, keepdim=True)            # [P, 1]
std = scores.std(dim=1, keepdim=True)              # [P, 1]
adv = scores - mean                                # A_i = r_i - mean(r)
adv_n = (scores - mean) / (std + 1e-6)             # Part 1's last step
for name, p in [("clips", 0), ("hard", 1)]:
    print(f"{name}: {int(scores[p].sum())} of 16 right, "
          f"mean {mean[p].item():.4f}")
    for label, a in [("A = r - mean", adv[p]), ("/ (std + eps)", adv_n[p])]:
        values = sorted({round(v, 4) for v in a.tolist()}, reverse=True)
        print(f"  {label:13s}: {values}")
```

```text
clips: 9 of 16 right, mean 0.5625
  A = r - mean : [0.4375, -0.5625]
  / (std + eps): [0.8539, -1.0979]
hard: 0 of 16 right, mean 0.0000
  A = r - mean : [0.0]
  / (std + eps): [0.0]
```

On the clips question the nine right answers get +0.4375 and are pushed up. On the hard problem every answer has the same score, so every advantage is 0: there is no better answer to move toward, and in this accuracy-only example the prompt adds nothing to the reward-driven part of the loss (Part 1's KL penalty still acts, and with a format rule added the scores could still differ). That holds for this group at this point of training; updates made on other prompts can change what the model writes here later.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-6-reasoning-model-end-to-end/base-groups-poster.png">
  <source src="/assets/images/rl-primer-6-reasoning-model-end-to-end/base-groups.webm" type="video/webm">
  <source src="/assets/images/rl-primer-6-reasoning-model-end-to-end/base-groups.mp4" type="video/mp4">
</video>

_Part 1's push on two small groups (ours): on the clips question the right answers are pushed up and the wrong one down around the group mean; on a hard problem every answer scores 0, so the accuracy reward gives this group no push._

The evidence that the base model's size matters comes from the paper's own tests (v2 only): RL from a 7B dense model and a 16B mixture-of-experts model "consistently failed to yield meaningful improvements" on AIME; from a 32B dense, a 230B mixture-of-experts and the 671B model, it worked.

And "no reasoning examples" needs a caution. R1-Zero had no fine-tuning examples, but its base model had read plenty: the paper says the pretraining data "contains a substantial amount of mathematical and code-related content", and that some web pages in it contain "a significant number of OpenAI-model-generated answers". An outside analysis, the Dr. GRPO paper ([arXiv 2503.20783](https://arxiv.org/abs/2503.20783)), reports that "DeepSeek-V3-Base already exhibit 'Aha moment'". **In our summary: in these tests RL worked only from bases strong enough to write some right answers, and this base had already read a lot of reasoning.**

## R1-Zero: Part 1's loop, at scale

**R1-Zero is Part 1's loop run on the base model for 10,400 steps with two rules as the reward; what is new is its scale, and what its answers became.**

In the pipeline it is the second line, `zero = rl(base, reasoning_prompts, reward=acc + fmt, steps=10400)`. `acc` and `fmt` are the two rules, accuracy and format; the next section writes them out. Inside the call is [Part 1's loop](/2026/12/rl-primer-1-grpo-deepseek-r1/#that-is-grpo) with R1-Zero's settings: 16 answers per question at temperature 1, 32 questions per step, learning rate 3e-6, and the leash (Part 1's KL penalty that keeps the model near a reference copy) with coefficient $$\beta$$ = 0.001 and its reference replaced by the current model every 400 steps. A rollout is one round of generation: 8,192 answers, split into 16 mini-batches for one pass, so one rollout makes 16 optimizer updates. Our arithmetic: each mini-batch is one step's 32 questions x 16 answers = 512 answers, and 10,400 steps are 650 rollouts. The run took 512 H800 GPUs about 198 hours, about 8 days, and at step 8,200 the maximum answer length went from 32,768 to 65,536 tokens.

The prompt template puts the reasoning between think tags and the final answer between answer tags. On the clips question an R1-Zero answer looks like this (our illustration):

```text
<think> April: 48. May: half of 48 = 24. Total: 48 + 24 = 72. Wait,
check: 24 x 2 = 48. Yes. </think> <answer> 72 </answer>
```

Over training, reflective words ("wait", "mistake", "however", "check" and others) became 5 to 7 times more frequent than at the start; "wait" alone was nearly absent early and spiked after step 8,000.

The score is **AIME 2024 pass@1**: AIME is a competition math test, and pass@1 is the estimated chance that one sampled answer is right, measured by sampling 64 answers per problem (temperature 0.6, top-p 0.95) and averaging their correctness. R1-Zero's pass@1 went from 15.6% at the start of its RL to 77.9% (v2; the January 2025 v1 reported 71.0%).

![R1-Zero's run: 10,400 steps, about 198 hours. AIME 2024 pass@1 rises from 15.6 to 77.9 (end points from paper v2, 2.3; the path between is illustrative), with faint curves for reflective words and for the word wait.](/assets/images/rl-primer-6-reasoning-model-end-to-end/r1-zero-curve.png)

_R1-Zero at scale. Only the two end points of the score are the paper's; the path between them, the reflective-word curve and the "wait" line are shapes drawn from the paper's description, not values._

## Why the reward is a rule

**R1-Zero's reward is a rule on purpose: in DeepSeek's argument a learned scorer can be gamed over a long run, while a rule that compares the final answer with a stored one is much harder to fool; but a rule is blind to everything it does not check, and that trade shapes the rest of the recipe.**

A reward model, a network trained to score answers ([Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/#the-reward-model-one-training-step)), can be fooled: over thousands of steps the model finds answers it scores high that are not actually better. That is **reward hacking**. The paper: "neural reward models are susceptible to reward hacking during large-scale reinforcement learning", and retraining them "necessitates substantial computational resources".

A rule checks one narrow thing that can be verified. R1-Zero's reward is the sum of two, with equal weight:

$$ R_{\text{rule}} = R_{\text{acc}} + R_{\text{format}} $$

where $$R_{\text{acc}}$$ is 1 if the final answer matches the stored one and 0 if not (for code, whether the test cases pass), and $$R_{\text{format}}$$ checks that the reasoning sits between the think tags. The paper gives the accuracy values but not the format reward's; 1 or 0 is our choice. A short function computes it from the answer's text after each answer is generated, and its number goes into the loop as the score $$r_i$$. In code (ours):

```python
import re

STORED = "72"           # the clips question's stored answer (GSM8K)

def acc(answer):        # accuracy rule: the number in the answer tags
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", answer, re.S)
    return 1.0 if m and m.group(1) == STORED else 0.0

def fmt(answer):        # format rule: reasoning inside the think tags,
    ok = re.match(r"\s*<think>.+?</think>\s*\S", answer, re.S)  # then more
    return 1.0 if ok else 0.0

ZH = chr(0x56DB) + chr(0x6708)     # "April" in Chinese, built from code points
clean = ("<think> April: 48. May: half of 48 = 24. Total: 48 + 24 = 72. "
         "Wait, check: 24 x 2 = 48. Yes. </think> <answer> 72 </answer>")
mixed = (f"<think> {ZH} 48, {ZH} 24, 48 + 24 = 72 </think> "
         "<answer> 72 </answer>")
wrong = "<think> 48 + 48 = 96 </think> <answer> 96 </answer>"
no_tags = "48 + 24 = 72, so the answer is 72."
for name, a in [("clean", clean), ("mixed", mixed), ("wrong", wrong),
                ("no tags", no_tags)]:
    print(f"{name:8s} acc {acc(a):.0f}  fmt {fmt(a):.0f}  "
          f"reward = acc + fmt = {acc(a) + fmt(a):.0f}")
```

```text
clean    acc 1  fmt 1  reward = acc + fmt = 2
mixed    acc 1  fmt 1  reward = acc + fmt = 2
wrong    acc 0  fmt 1  reward = acc + fmt = 1
no tags  acc 0  fmt 0  reward = acc + fmt = 0
```

The second answer writes part of its reasoning in Chinese (the two characters for "April", written by their code points), and it scores exactly the same as the clean one. The rule is blind to language and readability: an answer no person could follow gets full marks if the number and the tags are right. It also checks only the final answer, not the steps that led to it.

![A rule card (ours): acc checks the number in the answer tags, fmt checks the think tags. A clean clips answer and a mixed one with Chinese words as hatched blocks both score acc 1 + fmt 1 = 2.](/assets/images/rl-primer-6-reasoning-model-end-to-end/same-score.png)

_The rule on two clips answers (both ours): the clean one and one that switches to Chinese both get acc 1 + fmt 1 = 2._

So there is a trade, and the later stages move along it. An answer-matching rule needs a stored answer or test cases, is hard to fool, and sees only what it was written to check. A reward model reads the whole text, but needs judged answers to train on and can be fooled over a long run. R1 uses rules in R1-Zero, in stage 2 and for reasoning prompts in stage 4, and reward models only for general prompts at the end of stage 4.

## Why R1-Zero was not the chat model

**R1-Zero was released, but it was not made the chat model, for three reasons.**

First, its reasoning is hard to read. Second, it mixes languages, "occasionally combining English and Chinese within a single chain-of-thought response"; the paper's guess is that the base model's data is mostly Chinese and English. Third, it was trained only on problems a rule can check, "resulting in limited performance in broader areas such as writing and open-domain question answering".

The paper's table shows the gap against the final R1 (v2, Table 3). On following instructions (IF-Eval) R1-Zero scores 46.6 against R1's 83.3. On AlpacaEval 2.0, a chat test, it scores 24.7 against 87.6; the score is a length-controlled win rate: the share of prompts on which a judge model (GPT-4-Turbo, shown only each answer's final summary) prefers the model's answer to a fixed baseline's, adjusted so that a longer answer does not win only by being longer ([Dubois et al., arXiv 2404.04475](https://arxiv.org/abs/2404.04475)). On competition math the two are close: 77.9 against 79.8. Our clips answer shows why the rules did not fix the rest: the mixed-language answer still gets full marks.

![R1-Zero against the final R1 (paper v2, Table 3): grouped bars, R1-Zero outlined and R1 filled. IF-Eval (instruction following), 46.6 vs 83.3; AlpacaEval 2.0 and ArenaHard, two chat tests judged by another model, R1-Zero far behind; AIME 2024 (competition math), 77.9 vs 79.8, close.](/assets/images/rl-primer-6-reasoning-model-end-to-end/gap-table.png)

_The gap: far behind on instructions and chat, close on competition math._

Its weights were published: the v1 abstract lists DeepSeek-R1-Zero, DeepSeek-R1 and six distilled models as open-sourced. **Strong on checkable problems, poor at what a person reads: R1-Zero is the proof, not the product.**

## Stage 1: the cold start

**Stage 1 goes back to the base model: it fine-tunes it on thousands of readable examples made from R1-Zero's own answers, so that the next RL run starts from a style people can read.**

![The family tree with stage 1 lit: R1-Zero greyed and set aside; V3-Base, the solid SFT arrow and dev1 lit, with the dashed arrow from R1-Zero through the cold_start stack into that step.](/assets/images/rl-primer-6-reasoning-model-end-to-end/stage1-tree.png)

_Stage 1 on the family tree._

This step is called a **cold start**: a short fine-tuning that comes before R1's own RL. The paper says "thousands" of examples and never gives an exact count. They are made like this (v2's recipe):

1. R1-Zero writes several answers per prompt, for thousands of prompts.
2. Only answers with a correct final answer and a readable format are kept; math answers are checked with sympy, a Python library that can tell whether two expressions are equal.
3. People rewrite some of them in a conversational style, and a language model, given those as examples, rewrites more; DeepSeek-V3 also refines reasoning and summaries.
4. People check the result again.

Each example is the reasoning, then a short summary, separated by special tokens (v1 gives the layout, not the tokens). For the clips question (ours): "I need May first. Half of 48 is 24, so April plus May is 48 + 24 = 72." then the summary "Natalia sold 72 clips." The reward snippets of the later stages keep R1-Zero's think tags to mark where the reasoning ends.

There is no reward here. This is ordinary fine-tuning, the loss of [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#why-fine-tuning-is-not-enough): with $$x$$ the prompt, $$y_1, \dots, y_T$$ the example's tokens and $$\pi_\theta$$ the model, minimize

$$ L = -\frac{1}{T} \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}) $$

so every token of the example is a target. In the pipeline it is the line

```python
dev1 = sft(base, cold_start)        # thousands, made from zero's answers
```

`dev1` starts from `base`, not from `zero`: what passes from R1-Zero to stage 1 is its answers, not its weights. The fine-tuning runs 2-3 epochs, with a learning rate decaying from 5e-5 to 5e-6, a context of 32,768 tokens and a batch of 128.

The result is weaker at competition math than R1-Zero, 59.0 against 77.9, and much better at following instructions, 71.7 against 46.6. The paper blames the small set: "due to the limited size of the cold-start dataset, Dev1 exhibits a partial degradation in reasoning performance compared to DeepSeek-R1-Zero". The reason for the step is the product: "The motivation is primarily product-driven ... Users tend to find responses more intuitive and engaging when the reasoning process aligns with first-person perspective thought patterns."

## Stage 2: RL again, with a rule for language

**Stage 2 runs RL again from the readable start and adds one rule to the reward: the share of the reasoning's words that are in the target language.**

It is the same loop with R1-Zero's settings (learning rate 3e-6, $$\beta$$ = 0.001, 16 answers per question at temperature 1, 32 questions per step); the paper does not give the number of steps. Left alone, language mixing comes back during RL (CoT, chain of thought, is the reasoning text): "CoT often exhibits language mixing, particularly when RL prompts involve multiple languages". So the reward gets a third term that counts words. With $$\text{Num}(\text{Words}_{\text{target}})$$ the number of words of the reasoning in the target language (the language the answer should be in) and $$\text{Num}(\text{Words})$$ all the words of the reasoning:

$$ R_{\text{lang}} = \frac{\text{Num}(\text{Words}_{\text{target}})}{\text{Num}(\text{Words})} \qquad R = R_{\text{acc}} + R_{\text{format}} + R_{\text{lang}} $$

The terms are added directly. In the pipeline, the new line is RL again, on `dev1`, with `+ lang`:

```python
dev2 = rl(dev1, reasoning_prompts, reward=acc + fmt + lang)
```

Say a clips answer, with English as the target, has 40 words of reasoning and four of them are Chinese. In code (ours; "in English" is tested as "plain ASCII", which is enough for this example and is not how the paper detects a language):

```python
def zh(*codes):                         # a word in Chinese, from code points
    return "".join(map(chr, codes))

ZH = {zh(0x56DB, 0x6708): "April", zh(0x4E94, 0x6708): "May",
      zh(0x4E00, 0x534A): "half", zh(0x6240, 0x4EE5): "So"}  # -> English
a, m, h, s = ZH                         # the four Chinese words
reasoning = (
    f"I need the clips sold in {a} and May. In April Natalia sold 48. "
    f"In {m} she sold {h} as many as in April, and half of 48 is 24. "
    f"{s} the total is 48 + 24 = 72 clips."
).split()                               # words = split on spaces

def lang(words, is_target=str.isascii):  # R_lang: share of target words
    if not words:                        # no reasoning: 0 (ours)
        return 0.0
    return sum(is_target(w) for w in words) / len(words)

k, n = sum(w.isascii() for w in reasoning), len(reasoning)
english = [ZH.get(w, w) for w in reasoning]    # the same, all English
print(f"mixed: {k} of {n} words in English, R_lang = {lang(reasoning)}")
print(f"clean: {n} of {n} words in English, R_lang = {lang(english)}")
for name, r_lang in [("mixed", lang(reasoning)), ("clean", lang(english))]:
    print(f"{name}: acc 1 + fmt 1 + lang {r_lang} = {1 + 1 + r_lang}")
```

```text
mixed: 36 of 40 words in English, R_lang = 0.9
clean: 40 of 40 words in English, R_lang = 1.0
mixed: acc 1 + fmt 1 + lang 0.9 = 2.9
clean: acc 1 + fmt 1 + lang 1.0 = 3.0
```

The mixed answer now scores 2.9 and the clean one 3.0, so within a group the clean answer gets the larger advantage. This is the stage where the rule stops being blind to language.

![The language rule on the clips answer (ours): 40 word cells, four hatched as Chinese, so R_lang = 36 / 40 = 0.9. Above, a bar from rules (hard to fool, see little) to reward models (see more, can be fooled). Right, the pipeline's dev2 line.](/assets/images/rl-primer-6-reasoning-model-end-to-end/language-reward.png)

_The language rule on the clips answer (our example): 36 of 40 words in English, so R_lang = 0.9._

It has a price: tested on a 7B distilled model, the model "maintains comparable performance on the mathematical benchmark, while a slight degradation is observed on the coding benchmark". It is kept anyway, because "this reward aligns with human preferences, making it more readable". After this stage the competition score is back to 74.0 (from Dev1's 59.0), while AlpacaEval 2.0 moves only from 50.1 to 55.8, which the paper calls "marginal improvement".

## Stage 3: the RL model writes the data

**Stage 3 uses the stage-2 model as a data factory: it writes many answers per prompt, and only the right, readable ones are kept, about 600,000 of them.**

This is **rejection sampling**: write many, keep what passes. Who checks: a rule where one exists. For other prompts, DeepSeek-V3 acts as the judge: it is shown the reference answer and the model's answer and says whether they agree. That is not the base model: DeepSeek-V3-Base is the starting weights of every run in this post, while DeepSeek-V3 is the chat model DeepSeek built from it, here used as a judge. It sits off the line of weights ([the family tree](#who-trains-whom-the-family-tree)): the paper calls it "a generative reward model", but here it only filters data and drives no RL update. Reasoning that mixes languages, runs in long paragraphs, or contains code blocks is dropped too.

![Stage 3's data factory: the stage-2 model, a check, a kept tray and a rejected bin. The check is a rule or DeepSeek-V3 as judge. V3-Base is the starting weights; DeepSeek-V3, the chat model built from it, only filters data here.](/assets/images/rl-primer-6-reasoning-model-end-to-end/judge.png)

_DeepSeek-V3-Base starts every run; DeepSeek-V3, the chat model built from it, only judges here._

For the clips question, say the stage-2 model writes four answers. In code (ours): the rule takes the last number of the summary, and a summary with no number counts as wrong. The paper names the three filters but not how it detects them, so ours are stand-ins: 200 words for "long paragraphs", and "any character that is not plain ASCII" for mixed language, which works only for English targets.

```python
import re

ZH = "".join(map(chr, (0x56DB, 0x6708, 32, 0x4E00, 0x534A)))  # Chinese
candidates = {                           # (reasoning, summary), ours
    "A": ("April is 48 and May is half of that, 24. 48 + 24 = 72.",
          "Natalia sold 72 clips."),
    "B": ("April is 48 and May is the same, so 48 + 48 = 96.",
          "She sold 96 clips."),
    "C": (f"{ZH} 48, 24. 48 + 24 = 72.", "Natalia sold 72 clips."),
    "D": ("I need May first: half of 48 is 24; 48 + 24 = 72.",
          "72 clips."),
}

def right(summary, stored="72"):        # the rule: last number vs stored
    numbers = re.findall(r"\d+", summary)
    return bool(numbers) and numbers[-1] == stored    # no number: wrong

def readable(reasoning, max_words=200):  # the paper's three filter kinds
    if not reasoning.isascii():          # stand-in (ours): English only
        return "mixed language"
    if any(len(p.split()) > max_words for p in reasoning.split("\n\n")):
        return "long paragraph"
    if "`" * 3 in reasoning:           # a fenced code block
        return "code block"
    return None

kept = []
for name, (reasoning, summary) in candidates.items():
    problem = None if right(summary) else "wrong answer"
    problem = problem or readable(reasoning)
    print(f"{name}: {'kept' if problem is None else 'dropped: ' + problem}")
    if problem is None:
        kept.append((reasoning, summary))    # becomes a fine-tuning example
print(f"{len(kept)} of {len(candidates)} kept")
```

```text
A: kept
B: dropped: wrong answer
C: dropped: mixed language
D: kept
2 of 4 kept
```

Over the whole prompt set this leaves about 600,000 reasoning examples. Then about 200,000 that are not reasoning: writing, factual questions, questions about the model itself and translation, partly reused from DeepSeek-V3's own fine-tuning set, plus software-engineering data. About 800,000 in all; the paper's Table 5 counts 804,745. In the pipeline, `data` is the first line that holds answers rather than a model:

```python
data = rejection_sample(dev2, prompts) + general_data    # ~600k + ~200k
```

**In this stage the RL model is not the product; its job is to write the data.**

## Stage 3, continued: back to the base model

**The second fine-tuning starts again from the base model, not from the RL model; what stage 2 hands forward is its answers.**

v1 says it in words ("then retrain the DeepSeek-V3-Base model"), and v2's pipeline figure draws Dev3 as fine-tuning of the base. Step by step, on the family tree and in the code:

1. `data = rejection_sample(dev2, prompts) + general_data`: dev2's kept answers, with the general examples, become the data set.
2. dev2 is set aside: no later line uses `dev2`, so its weights are not used again.
3. The arrow of weights goes back to the base: the next line starts from `base`.
4. `dev3 = sft(base, data)`: dev3 is the base fine-tuned on that data. Not dev2.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-6-reasoning-model-end-to-end/restart-poster.png">
  <source src="/assets/images/rl-primer-6-reasoning-model-end-to-end/restart.webm" type="video/webm">
  <source src="/assets/images/rl-primer-6-reasoning-model-end-to-end/restart.mp4" type="video/mp4">
</video>

_Stage 3 in four steps: dev2's answers flow into data; dev2 is set aside; the SFT arrow returns from V3-Base; dev3 forms, with `dev3 = sft(base, data)` under the picture and `base`, `data` and `dev3` boxed as each lights._

The fine-tuning runs 2-3 epochs (two in v1), with the settings of the cold start.

**The paper does not say why it restarts from the base.** Our reading: what stage 2 made that matters later is its answers, so one fine-tuning on the combined set, from the same start as the cold start, is enough to carry them forward. The paper does not test the alternative, fine-tuning Dev2 itself, so this is a guess, not a measured advantage.

Dev3 beats Dev2 on competition math (74.0 to 78.1), on AlpacaEval 2.0 (55.8 to 62.1), on instruction following and on code editing; a few knowledge tests come out slightly lower (v2, Table 3). The paper credits the chat and code gains to "the inclusion of large-scale non-reasoning corpora and code engineering datasets".

## Stage 4: two kinds of judge

**The last stage trains on every kind of prompt, and each kind gets its own judge: the rule for reasoning problems, reward models for general prompts.**

A reward model is a network that reads a request and an answer and returns one number; [Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/#the-reward-model-one-training-step) built one. Here there are two:

- **A helpfulness model**, with R1's architecture plus a head that outputs one number, trained on 66,000 pairs, each a user request with two answers, judged by DeepSeek-V3 four times with the order of the two answers randomized; a pair is kept only when the averaged preference scores differ by more than 1. Of the answer it reads only the final summary, not the reasoning.
- **A safety model**, trained on 106,000 prompts whose answers are labelled safe or unsafe. It reads the whole answer, the reasoning included.

So the reward has cases. With $$R_{\text{rule}}$$ the rule of R1-Zero ($$R_{\text{acc}} + R_{\text{format}}$$), $$R_{\text{reward model}}$$ the score of a reward model and $$R_{\text{language}}$$ the word share of stage 2, the paper writes (v2, eqs. 8-10):

$$ R = R_{\text{reasoning}} + R_{\text{general}} + R_{\text{language}} \qquad R_{\text{reasoning}} = R_{\text{rule}} \qquad R_{\text{general}} = R_{\text{reward model}} + R_{\text{format}} $$

Each prompt is one kind, so only one of the first two terms applies to it, and both kinds get the language term. Which reward model scores a general prompt is decided by the prompt too: "each instance is categorized as belonging to either the safety dataset or the helpfulness dataset", and its reward is that dataset's model (v2, 3.1). So a general prompt gets one reward model, never the sum of both. In code that is a branch on the kind of prompt (ours). It continues the R1-Zero rule snippet above and uses its `acc`, `fmt` and `STORED`; `lang` now takes the whole answer and counts the words between the think tags; the two reward models are stubs that return illustrative numbers:

```python
def lang(answer):       # share of the reasoning's words in English
    m = re.search(r"<think>(.*?)</think>", answer, re.S)
    words = m.group(1).split() if m else []
    if not words:       # no tags or no reasoning: 0 (ours)
        return 0.0
    return sum(w.isascii() for w in words) / len(words)

def helpful_rm(prompt, summary):  # a network in the real run; a stub here
    return 0.8                    # illustrative score, ours

def safety_rm(answer):     # reads everything, the reasoning included
    return 1.2             # illustrative score, ours

def reward(kind, prompt, answer):  # R = R_reasoning + R_general + R_language
    if kind == "reasoning":                   # R_reasoning = R_rule
        r = acc(answer) + fmt(answer)
    elif kind == "helpfulness":               # R_general = R_rm + R_format
        summary = answer.split("</think>")[-1]    # the summary only
        r = helpful_rm(prompt, summary) + fmt(answer)
    else:                                     # "safety": the whole answer
        r = safety_rm(answer) + fmt(answer)
    return r + lang(answer)                   # R_language for every kind

clips_q = "How many clips did Natalia sell in April and May?"
clips = "<think> 48 + 24 = 72 </think> <answer> 72 </answer>"
note_q = "Write a short thank-you note to Natalia's friends."
note = ("<think> Short and warm. </think> Thank you all for buying "
        "clips!")
r_clips = reward("reasoning", clips_q, clips)
r_note = reward("helpfulness", note_q, note)
print(f"reasoning prompt (clips):           {r_clips:.1f}")
print(f"general prompt, helpfulness (note): {r_note:.1f}")
```

```text
reasoning prompt (clips):           3.0
general prompt, helpfulness (note): 2.8
```

The clips question is a reasoning problem, so it still gets the rule (1 + 1 + 1.0). The thank-you note has no stored answer, and we put it in the helpfulness set, so it gets 0.8 + 1 + 1.0. The totals of different prompts are never compared: GRPO compares each answer only with the other answers to the same prompt. The rules and reward models run once per answer after generation, and the sum becomes the score $$r_i$$ that enters the group's advantage.

Stage 4 keeps most of stage 2's settings, with one change: the sampling temperature drops to 0.7, because "higher temperatures in this stage lead to incoherent generation". In the pipeline, `by_kind(rule, rm + fmt)` is this branch, with `rm` standing for whichever reward model the prompt's dataset selects:

```python
r1 = rl(dev3, prompts_by_step, reward=by_kind(rule, rm + fmt) + lang,
        temperature=0.7, steps=1700)  # general prompts + rm: last 400 steps
```

![Stage 4: reasoning prompts go to the rule + language; general prompts to one reward model + format + language. The clips question goes to the rule; a thank-you note goes to the helpfulness model (0.8, illustrative).](/assets/images/rl-primer-6-reasoning-model-end-to-end/two-judges.png)

_Two kinds of judge, chosen by the kind of prompt: the clips question still gets the rule; the thank-you note, from the helpfulness set, gets the helpfulness model._

## Reward models only in the last 400 of 1,700 steps

**Reward models drive RL only in the last 400 of 1,700 steps, because more steps on them can lead to reward hacking; across the whole stage, the gains are mostly in chat.**

For the first 1,300 steps of stage 4 it is reasoning prompts and rules, as in stage 2. In the pipeline this schedule is `prompts_by_step`; as code (ours), with step counted from 0:

```python
def prompt_kinds(step, steps=1700, rm_steps=400):   # prompts_by_step
    general = step >= steps - rm_steps     # the last 400 of 1,700
    return ["reasoning", "general"] if general else ["reasoning"]

for step in (0, 1299, 1300, 1699):
    print(f"step {step:4d}: {prompt_kinds(step)}")
```

```text
step    0: ['reasoning']
step 1299: ['reasoning']
step 1300: ['reasoning', 'general']
step 1699: ['reasoning', 'general']
```

The paper's reason for the short tail: "We find that more training steps with the model based preference reward signal may lead to reward hacking", the failure DeepSeek chose rules to avoid in R1-Zero. Its supplement shows it with the helpfulness model (v2, Figure 6): "the reward exhibits an increasing trend as the performance on CodeForces decreases", which the paper reads as the model learning to please the reward model while getting worse at competitive programming.

![Stage 4's schedule: a bar of 1,700 steps, the last 400 "+ general prompts + reward models", the rest "reasoning prompts + rules". The paper's Figure 6 redrawn as shapes only: the helpfulness model's reward rising while the CodeForces score falls, which the paper reads as reward hacking.](/assets/images/rl-primer-6-reasoning-model-end-to-end/reward-hacking.png)

_Why the reward models come in last: the reward keeps rising while the CodeForces score falls (curves redrawn as shapes, without the paper's values; paper v2, 3.2.2)._

What moved across the whole stage, Dev3 to R1, is what the reward models measure (v2, Table 3): AlpacaEval 2.0 rose from 62.1 to 87.6, while AIME 2024 rose only from 78.1 to 79.8 ("Marginal improvements occurred in code and mathematics benchmarks"). These are changes across all 1,700 steps; the paper does not separate the last 400. **Reward models see what rules cannot, so they are used, briefly: 400 steps, at the very end.**

## Distillation: small models copy the answers

**The small models are not trained with RL: they are fine-tuned on the same 800,000 answers, and on a 32B base that beat RL by far, 72.6 against 47.0.**

In the pipeline, the last line fine-tunes a smaller existing model on stage 3's `data`. This is called **distillation**: a small model, the student, learns from the answers a big model, the teacher, wrote.

```python
student = sft(load("Qwen2.5-32B"), data)    # distillation: no rl call
```

The students are fine-tuned on stage 3's data set (v2, B.4.3): the reasoning answers written by the stage-2 model and kept by rejection sampling, plus the general examples. The paper calls them "the 800k samples curated with DeepSeek-R1", but the final R1 does not write a new set for the students. DeepSeek released six students, from 1.5B to 70B, built on Qwen2.5 and Llama 3 models, each fine-tuned for 2-3 epochs: "For distilled models, we apply only SFT and do not include an RL stage". Our kept clips answer from stage 3 is now just a fine-tuning target for a student, with no reward.

Why not run RL on the small model instead? The paper tried it on the same 32B base, Qwen2.5-32B (v2, Table 16):

| Same base: Qwen2.5-32B | How | AIME 2024 pass@1 |
|---|---|---|
| RL alone | the paper's large-scale RL, over 10K steps | 47.0 |
| distilled from R1 | fine-tuned on the 800k data | 72.6 |

Its conclusion: "smaller models relying on the large-scale RL mentioned in this paper require enormous computational power and may not even achieve the performance of distillation." Our reading, with the base-model section: RL sharpens what a model can already write, so a big model finds the reasoning and small ones copy it. The cost is that the big teacher has to exist first.

![Distillation: a stack of about 800k examples, stage 3's data, Dev2's answers + general, -> a small student model, beside a crossed-out RL loop. Below, on the same Qwen2.5-32B base (paper v2, Table 16): RL alone, 47.0, and distilled, 72.6, AIME 2024 pass@1.](/assets/images/rl-primer-6-reasoning-model-end-to-end/distillation.png)

_Distillation against RL on the same 32B base._

## On-policy distillation: the student writes, a teacher scores

**R1's students copy answers the teacher wrote. In on-policy distillation the student writes its own answers and a frozen teacher scores every token of them: the RL loop, with a teacher where the scorer was.**

R1's students learn **off-policy**: every answer they train on was written by another model, so a student only ever practises continuing the teacher's text. When it answers on its own it continues its own text, and after one early slip it may be continuing a prefix it never practised on. **On-policy distillation** changes who writes. The student samples its answers, as in RL. The teacher writes nothing: it reads each answer in one forward pass, with no gradient, and returns the log-probability it gives to each token the student chose. ![Off-policy at test time: the teacher's answer is 24 at the fifth token; the student writes 42 there, and every token after the slip continues a prefix it may never have practised on.](/assets/images/rl-primer-6-reasoning-model-end-to-end/two-ways-off.png)

_Off-policy: the student practised only on the teacher's prefixes; one slip and it is on its own._

![On-policy: the student writes May: half of 48 is 42 and gets one score per token from the teacher, nearly zero at the slip; a card shows who writes and who scores in each kind of distillation.](/assets/images/rl-primer-6-reasoning-model-end-to-end/two-ways.png)

_On-policy: the student writes, the teacher scores every token._

With $$x$$ the prompt, $$y_t$$ the student's token at position $$t$$, $$\pi_\theta$$ the student and $$\pi_{\text{teacher}}$$ the frozen teacher, the advantage of a token is the gap between the two:

$$ A_t = \log \pi_{\text{teacher}}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t}) $$

The code keeps log-probabilities (`lp`), as everywhere in this series, so the gap is a difference of logs. Take three tokens of a student's answer to the clips question, "May: half of 48 is 42. Total: 48 + 42 = 90", where 42 is a slip (24 belongs there), and one token after the slip, the final 90. The probabilities are made up for the example; the logs come from running this (output below):

```python
import math

# the student's answer (ours): "May: half of 48 is 42. Total: 48 + 42 = 90";
# 42 is the slip; 90 comes after it and is scored given the student's text
probs = [  # (token, p_student, p_teacher), illustrative
    ("half", 0.4, 0.8),
    ("48", 0.9, 0.9),
    ("42", 0.3, 0.01),
    ("90", 0.85, 0.9),  # after the slip: follows from the 42
]
for tok, p_s, p_t in probs:
    old_lp, teacher_lp = math.log(p_s), math.log(p_t)
    adv = teacher_lp - old_lp                 # the line in the loop
    print(f"{tok:>4}  old_lp {old_lp:+.1f}  teacher_lp {teacher_lp:+.1f}"
          f"  adv {adv:+.1f}")
```

```text
half  old_lp -0.9  teacher_lp -0.2  adv +0.7
  48  old_lp -0.1  teacher_lp -0.1  adv +0.0
  42  old_lp -1.2  teacher_lp -4.6  adv -3.4
  90  old_lp -0.2  teacher_lp -0.1  adv +0.1
```

The teacher finds `half` more likely than the student did, so that token is pushed up; at `48` they agree; the slip is pushed down hard; `90`, after the slip, barely moves. Each token's term pulls the student's probability toward the teacher's.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-6-reasoning-model-end-to-end/logprob-bars-poster.png">
  <source src="/assets/images/rl-primer-6-reasoning-model-end-to-end/logprob-bars.webm" type="video/webm">
  <source src="/assets/images/rl-primer-6-reasoning-model-end-to-end/logprob-bars.mp4" type="video/mp4">
</video>

_Two bars per token, the student's probability (solid) and the teacher's (hatched): pushed up at half, no push at 48, pushed down at the slip; after the slip, each token read given the student's own text, the bars nearly agree; then the student's bars after an update (illustrative values, ours)._

Averaged over many tokens the student writes, the gap estimates minus the KL divergence from student to teacher (the "reverse" KL), next token by next token, so the update pushes that divergence down on the text the student really writes. It is the same kind of log-ratio as Part 1's leash, `log_ref_over_actor = ref_lp - lp`, now taken against a teacher and used as the signal instead of a penalty. This is the recipe as Thinking Machines describe it ([On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), October 2025): each token is judged on its own, with a discount of zero, so no return. In code (ours, a sketch after their description):

```python
answers = sampler.generate(prompts, n=4)  # [P, 4, T] the student writes
mask = response_mask(answers)             # [P, 4, T] 1 = answer token, 0 = pad
with no_grad():
    old_lp = actor.log_prob(prompts, answers)        # [P, 4, T] student
    teacher_lp = teacher.log_prob(prompts, answers)  # [P, 4, T] one pass
adv = teacher_lp - old_lp                 # [P, 4, T] was: scorer and mean
lp = actor.log_prob(prompts, answers)     # [P, 4, T] with grad
ratio = exp(lp - old_lp)                  # 1.0 at the first update
loss = -masked_mean(ratio * adv, mask)    # each token judged on its own
loss.backward(); optimizer.step(); optimizer.zero_grad()
sampler.load_weights(actor)               # the teacher never changes
```

Against [Part 1's loop](/2026/12/rl-primer-1-grpo-deepseek-r1/#that-is-grpo), the `scorer` line and the group mean are gone and one line computes `adv` from the teacher. No group is needed, because the teacher gives a number for every token, not one for the whole answer.

**What happens to the tokens after the slip?** Nothing is dropped: the teacher never wrote an answer for them to mismatch. It scores each token the student wrote given the student's text before it, slip included, so `Total: 48 + 42 = 90` is judged as a continuation of the wrong 42. In our example the two probabilities nearly agree there and `90` barely moves; the slip is the token pushed down. Each token is judged on its own ("a discount factor of zero", in Thinking Machines' words), so no blame is carried to other tokens, where Part 1's single score per answer gives every token one shared advantage, good tokens included. The reason is the one behind [DAgger](https://arxiv.org/abs/1011.0686): train on the states the learner really reaches, mistakes included. The limit: the signal is strongest while the student's text stays "within the teacher's support" ([Nemotron 3 Ultra report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf), pp. 27-28).

| | Who writes the text | What scores it | Signal |
|---|---|---|---|
| distillation as in R1 | the teacher | nothing: the student copies the text | every token, of the teacher's text |
| RL (GRPO, PPO) | the student | a rule or a reward model | one number per answer |
| on-policy distillation | the student | a frozen teacher | every token, of the student's own text |

**What it buys.** The dense signal is where the saving comes from. The Qwen3 report ([arXiv 2505.09388](https://arxiv.org/abs/2505.09388), section 4.7, Table 21) continues one 8B model, already distilled off-policy, in two ways on math and code queries: with RL it reaches 67.6 on AIME 2024 in 17,920 GPU-hours, with on-policy distillation 74.4 in 1,800. The teacher's own training is not in that count.

**What it cannot do.** A teacher that already solves the task has to exist, and the objective rewards matching the teacher, not beating it. It also needs a student whose text stays near what the teacher might write (the support limit above), which is why these recipes usually start from a fine-tuned or off-policy distilled student, as Qwen3's does.

**Merging experts.** In 2026 several reports use it to combine models. DeepSeek-V4 ([arXiv 2606.19348](https://arxiv.org/abs/2606.19348), section 5.1) trains a separate expert for each domain with fine-tuning and then GRPO, and distills "more than ten teacher models" into one student; in its words the mixed RL stage "was entirely replaced by On-Policy Distillation". NVIDIA's Nemotron 3 Ultra ([technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf), section 3.3) and Xiaomi's MiMo-V2-Flash ([arXiv 2601.02780](https://arxiv.org/abs/2601.02780), section 4.1) report the same pattern. The reasons they give are quality, not cost: DeepSeek cites the performance lost in weight merging or mixed RL, NVIDIA a per-domain signal diluted when every domain shares one RL run. They do not agree on the details: DeepSeek matches the teacher over the whole vocabulary, because it found the sampled-token form above unstable, while NVIDIA reports that the sampled-token form worked better. The machinery of [Part 5](/2026/12/rl-primer-5-scaling-the-loop/) carries over unchanged: samplers, the queue, version tags, weight sync. The frozen teacher takes a seat like the reference model's.

![Left, R1's last step: one RL run on all prompts. Right, DeepSeek-V4: experts trained with SFT then RL, each scoring every token of one student.](/assets/images/rl-primer-6-reasoning-model-end-to-end/experts.png)

_R1's last step beside DeepSeek-V4's: experts trained one per domain, then merged into one student by on-policy distillation._

## Other open recipes: Qwen3 and Magistral

**Other open recipes keep R1's shape or cut it down: the stages are a menu, not a law.**

The **Qwen3** technical report ([arXiv 2505.09388](https://arxiv.org/abs/2505.09388)) has R1's order for its flagship models, fine-tuning, RL, fine-tuning, RL, but its third stage continues from the reasoning RL model where R1 starts again from the base. Its small models are distilled from the big ones. The second phase of that distillation is on-policy, the method of [the section above](#on-policy-distillation-the-student-writes-a-teacher-scores), with its numbers (Qwen3 report, 4.5, 4.7).

**Magistral** Medium, from Mistral ([arXiv 2506.10910](https://arxiv.org/abs/2506.10910)), cuts the recipe down: no cold start, "RL alone", starting from an instruct model rather than a base model. It removes the KL penalty entirely, drops groups whose answers all scored the same (their advantage is zero), and adds "an additional reward of 0.1" when the problem, the reasoning and the answer are all in the same language. Later releases, checked on 5 December 2026, do not change what these two reports describe.

## What the closed labs have published

**Closed labs say they train their reasoning models with reinforcement learning; their documents do not publish the recipe.** The most recent statements, read in each lab's own document (all checked on 5 December 2026):

- **OpenAI**, [GPT-6.2 Astra and Sol System Card](https://deploymentsafety.openai.com/gpt-6-2-astra-sol/gpt-6-2-astra-sol.pdf) (17 November 2026), section 1.1: "OpenAI reasoning models are trained to reason through reinforcement learning. These models are trained to think before they answer". The same sentences open the training section of its earlier cards back to o1 (December 2024).
- **Anthropic**, [Claude Opus 4.6 System Card](https://assets.claude.com/6a5fa276ac68b9aeb0c8b6af5fa36326e0e166dd.pdf) (February 2026): post-training "involved a variety of techniques including reinforcement learning from human feedback (RLHF) and reinforcement learning from AI feedback", and "these newer models do use some supervised learning data at earlier stages of training that includes reasoning text produced by prior models". The newest card, [Claude Fable 5.2 and Mythos 5.2](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf) (9 November 2026), says the model "underwent substantial post-training and fine-tuning" and that RL training episodes are screened for reward hacking, but gives no fuller account of how its thinking is trained.
- **Google**, [Gemini 4 Carbon Safety and Security Report](https://storage.googleapis.com/deepmind-media/gemini/gemini_4_carbon_safety_report.pdf) (November 2026), section 3.4.3.2: "we use both supervised fine-tuning on thought traces and reinforcement learning (RL). For supervised fine-tuning, the thought traces are generated by reasoning models", and "The RL stage includes length penalties on the thoughts". Its section 2.1 names the reward sources: a reward model trained on human preferences and rubric-guided judge feedback.

What they share: reasoning is trained with RL, and two of them also fine-tune first on reasoning that models wrote, much like R1's cold start. Some name their stages and the kinds of reward. None of these documents gives its reasoning-training recipe in the DeepSeek-R1 paper's detail: no data sizes, reward functions or settings for it, and no scores after each stage. The DeepSeek-R1 paper gives all of these. So the pipeline in this post is the open recipe, and it is not a description of how GPT, Claude or Gemini models are trained.

![Three quote cards from 2026 (OpenAI, Anthropic, Google) and a checklist of stages, data sizes, reward design and settings: the closed labs partly describe stages and name kinds of reward; only the DeepSeek-R1 paper ticks every column.](/assets/images/rl-primer-6-reasoning-model-end-to-end/closed-labs.png)

_What the closed labs have published about training reasoning models, by late 2026: RL, yes; a recipe in the DeepSeek-R1 paper's detail, no._

## The family on one card, with scores

**A reasoning model, the open way: prove the idea with rules, then take turns between fine-tuning and RL, let an RL model write the data, add reward models last, and copy into small models.**

The pipeline in full is the listing in [the map section](#the-map-one-base-one-proof-run-two-rounds-and-a-copy). Here is what each model of the family tree scores on two tests: competition math (AIME 2024 pass@1) and the chat test where another model judges the answers (AlpacaEval 2.0, length-controlled win rate). All in percent, from the paper (v2, Table 3; R1-Zero's start from 2.3; the student from Table 16). A dash means the paper does not report it.

| Model | Pipeline line | AIME 2024 | AlpacaEval 2.0 | What changed at this step |
|---|---|---|---|---|
| V3-Base | `base = load(...)` | - (15.6 at the start of R1-Zero's RL) | - | the starting point |
| R1-Zero | `zero = rl(base, ...)` | 15.6 -> 77.9 | 24.7 | RL with rules alone: math, not chat |
| dev1 | `dev1 = sft(base, cold_start)` | 59.0 | 50.1 | readable start: chat win rate about double R1-Zero's, math lower |
| dev2 | `dev2 = rl(dev1, ...)` | 74.0 | 55.8 | reasoning RL: math back up, chat a little |
| dev3 | `dev3 = sft(base, data)` | 78.1 | 62.1 | restart on dev2's answers + general data: both up |
| R1 | `r1 = rl(dev3, ...)` | 79.8 | 87.6 | last RL with reward models: chat jumps |
| student (Qwen-32B) | `student = sft(..., data)` | 72.6 | - | fine-tuning only, no RL |

The rewards along the way: two rules for R1-Zero (acc + fmt), three for dev2 (+ lang), then rules or, for general prompts in the last 400 steps, one reward model, for R1. The fine-tuning steps (dev1, dev3, the students) have no reward: every token of an example is a target.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-6-reasoning-model-end-to-end/pipeline-card-poster.png">
  <source src="/assets/images/rl-primer-6-reasoning-model-end-to-end/pipeline-card.webm" type="video/webm">
  <source src="/assets/images/rl-primer-6-reasoning-model-end-to-end/pipeline-card.mp4" type="video/mp4">
</video>

_The family on one card, one model at a time: each model lights with its step, its two scores (math and chat) come from the source chip (paper v2: 2.3, Table 3, Table 16), and its line of the pipeline shows under the tree._

## Where each part of the series sits

**Every part of this series fills one box of this card.**

- **[Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/)** is inside every `rl` call: the loop itself, the advantage, the clip and the leash, with R1-Zero's rule as the score.
- **[Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/)** built reward models; here they judge the last 400 steps.
- **[Part 3](/2026/12/rl-primer-3-from-games-to-agents/)**'s critic is not a reward model. A reward model scores a finished answer, and its score becomes part of the reward; R1's were trained separately, before its last RL stage. A critic estimates, from a partial answer, the reward still to come under the current policy; it learns alongside the policy and helps compute the advantage. R1 uses reward models and no critic: the critic is the road R1 did not take.
- **[Part 4](/2026/12/rl-primer-4-training-an-agent-with-rl/)** trains an agent: tool use, which the paper lists as R1's missing piece ("DeepSeek-R1 cannot leverage tools, such as search engines and calculators").
- **[Part 5](/2026/12/rl-primer-5-scaling-the-loop/)** scales the loop: the machinery that runs inside each `rl` call.

![The family tree with a pill per part of the series: Part 1 on the RL steps, Part 2 on R1's reward models, Part 3 on a side road not taken (PPO with a critic), Part 4 under R1 (an agent with tools), Part 5 on the RL steps.](/assets/images/rl-primer-6-reasoning-model-end-to-end/series-map.png)

_Where each part of the series sits on the family tree._

## Sources

- DeepSeek-R1: [arXiv 2501.12948](https://arxiv.org/abs/2501.12948), v1 (22 January 2025) and v2 (4 January 2026, the Nature paper with its supplementary information); [Nature 645, 633-638 (2025)](https://www.nature.com/articles/s41586-025-09422-z). From v2: the base model and its data (A.1), the base-size tests (G.1), R1-Zero's template, reward and settings (2.1-2.3, Table 1), reflective words (C.2), pass@1 (D), the stage results (Table 3), the cold-start recipe (B.3.2), the language reward and stage 2 (3.2.1, B.6), the data of stage 3 (B.3.3, Table 5), the fine-tuning settings (B.4.2, B.4.3), the reward models, the reward-model prompt and stage 4 (3.1, B.2, 3.2.2, eqs. 8-10), what a training step is (Figure 1), reward hacking (B.5, Figure 6), the compute and cost (B.4.4, Table 7), distillation against RL (F.1, Table 16), the limitations (6). From v1: the cold-start layout (2.3.1), the restart from the base (1), "two epochs" (2.3.3), R1-Zero's 71.0 (2.2.4), the released models (abstract).
- Qwen3 Technical Report, [arXiv 2505.09388](https://arxiv.org/abs/2505.09388) (v1): section 4, Figure 1, 4.5.
- On-policy distillation: Thinking Machines, [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (27 October 2025); Qwen3, section 4.5 and 4.7, Table 21; DeepSeek-V4, [arXiv 2606.19348](https://arxiv.org/abs/2606.19348), sections 5.1, 5.1.2; NVIDIA Nemotron 3 Ultra, [technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf) (9 June 2026), section 3.3; MiMo-V2-Flash, [arXiv 2601.02780](https://arxiv.org/abs/2601.02780), section 4.1.
- Magistral, [arXiv 2506.10910](https://arxiv.org/abs/2506.10910) (v1): abstract, sections 2.1, 2.2.
- OpenAI, [GPT-6.2 Astra and Sol System Card](https://deploymentsafety.openai.com/gpt-6-2-astra-sol/gpt-6-2-astra-sol.pdf) (17 November 2026), section 1.1; Anthropic, [Claude Opus 4.6 System Card](https://assets.claude.com/6a5fa276ac68b9aeb0c8b6af5fa36326e0e166dd.pdf) (February 2026), section 1.1.1, and [Claude Fable 5.2 and Mythos 5.2 System Card](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf) (9 November 2026), sections 1.1.1 and 6.2.1; Google, [Gemini 4 Carbon Safety and Security Report](https://storage.googleapis.com/deepmind-media/gemini/gemini_4_carbon_safety_report.pdf) (November 2026), sections 2.1 and 3.4.3.2. All read on 5 December 2026. Earlier statements, for history: OpenAI's [o1 System Card](https://cdn.openai.com/o1-system-card-20241205.pdf) (December 2024), Anthropic's [Claude 3.7 Sonnet System Card](https://assets.anthropic.com/m/785e231869ea8b3b/original/claude-3-7-sonnet-system-card.pdf) (2025), Google's Gemini 2.5 report, [arXiv 2507.06261](https://arxiv.org/abs/2507.06261).
- Dr. GRPO, [arXiv 2503.20783](https://arxiv.org/abs/2503.20783), abstract.
- Length-controlled AlpacaEval (Dubois et al.), [arXiv 2404.04475](https://arxiv.org/abs/2404.04475), abstract.
- The clips question: the first row of the GSM8K training split, [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k).

The pipeline listing, the reward functions, the candidate answers and the clips answers at each stage are ours: they show the format and the reward terms of each stage, not text from the paper. The 16 base-model scores and the reward-model scores 0.8 and 1.2 are illustrative. The outputs under the snippets are our own runs (Python 3.13, PyTorch 2.11 on CPU), pasted as printed; they check our code, not the paper. Every other number is from the sources above, with its version named where the versions differ.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
