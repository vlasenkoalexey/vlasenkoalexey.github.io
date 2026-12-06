---
title: "The RL Primer You'll Finally Understand, Part 5: Scaling the Loop"
list_title: "The RL Primer, Part 5: Scaling the Loop"
date: 2026-12-05 22:05:00 -0800
description: "How the RL training loop runs at scale for a coding agent: environments and sandboxes, samplers and a trainer (colocated or not), the straggler, three ways to overlap generation and training (streaming, one step off, fully asynchronous) and how they compare, stale data (the ratio, the clip, a staleness cap, AReaL's decoupled objective), framework defaults, and rewards that hold up, line by line in PyTorch."
categories: [Machine Learning, Reinforcement Learning]
tags: [rl-primer, pytorch, reinforcement-learning, agents, asynchronous-rl, sandboxes, verl, areal, tunix, post-training]
math: true
image:
  path: /assets/images/rl-primer-5-scaling-the-loop/hero.png
  alt: "The RL Primer You'll Finally Understand, Part 5: scaling the loop. Two timelines. Synchronous: eight episodes start together, the samplers and the trainer idle until the longest one ends. Fully asynchronous: the sampler lanes packed with episodes in four weights-version colours, new weights pushed after each train block, one episode too old and dropped."
---

> **The series**
> 1. [GRPO and DeepSeek-R1](/2026/12/rl-primer-1-grpo-deepseek-r1/)
> 2. [PPO, RLHF, DPO](/2026/12/rl-primer-2-ppo-rlhf-dpo/)
> 3. [GAE, from Games to Agents](/2026/12/rl-primer-3-from-games-to-agents/)
> 4. [Training an Agent with RL: ReTool and DeepSWE](/2026/12/rl-primer-4-training-an-agent-with-rl/)
> 5. Scaling the Loop (this post)
> 6. [How a Reasoning Model Is Trained: DeepSeek-R1 and On-Policy Distillation](/2026/12/rl-primer-6-reasoning-model-end-to-end/)
> 
> Videos: [the RL Primer playlist](https://www.youtube.com/playlist?list=PLeIRgjzoRB9k). All parts: [posts tagged rl-primer](/tags/rl-primer/).
{: .prompt-info }

This post is about running the RL training loop at scale for an agent: the environments and sandboxes it works in, and, at the centre, how the **samplers** and the **trainer** share the hardware: what goes wrong when they take turns, and three ways to overlap them, up to **fully asynchronous training**, where generation keeps running while the trainer trains on data that is slightly old. We follow the same bug as [Part 4](/2026/12/rl-primer-4-training-an-agent-with-rl/): in the scrapy library, a response with the content type `application/json-amazonui-streaming` comes back as a plain `Response` instead of a `TextResponse`, and the fix is one added line in a table. A coding agent such as DeepSWE, the agent Part 4 followed, makes eight attempts at a task like this in one training step. Each attempt, from the bug report to the test result, is one **episode**.

[Part 1's loop](/2026/12/rl-primer-1-grpo-deepseek-r1/#produce-get-judged-adjust-and-the-loop-in-four-lines) has four moves: generate, score, train, and copy the new weights to the sampler. At scale each move becomes machinery (samplers, containers, a trainer, a network), and much of the time goes to one part waiting for another. The argument in six stops:

1. **[The step](#where-the-time-of-a-step-goes).** In the measured setups, generation is the largest part of a training step; for an agent it means [episodes running against an environment](#the-environment-what-generate-and-score-become), [each in its own sandbox](#the-sandbox-one-container-per-attempt).
2. **[Taking turns](#samplers-and-trainer-colocated-or-not).** Samplers and trainer can share GPUs (colocated) or have their own (non-colocated); when they take turns, each side waits for the other, and [every batch waits for its slowest episode](#the-straggler-a-batch-waits-for-its-slowest-episode).
3. **Overlap, three ways.** [Stream finished groups into the step](#streaming-finished-groups-overlap-inside-a-step); let generation run [one step ahead](#one-step-off-overlap-by-one-step); or let it run [freely](#fully-asynchronous-the-samplers-keep-working), so new weights can arrive [in the middle of an episode](#an-episode-in-flight-keep-the-cache-or-rebuild-it).
4. **[Stale data](#stale-data-what-the-ratio-and-the-clip-handle).** In the last two, data was written by older weights. The ratio and the clip from Part 1 handle part of this, and in our sketch [a cap](#the-version-tag-and-the-cap) decides how old is too old.
5. **[What breaks and what it buys](#what-breaks-the-clips-centre-and-the-decoupled-objective).** In one experiment stale data cut the final score almost in half, and a change to the objective restored it; [all the layouts side by side](#all-the-layouts-compared), with what was measured and which framework defaults to which.
6. **[Rewards that hold up](#reward-hacking-training-finds-the-shortcut).** Training can find and reinforce gaps in the reward, so [the environment is sealed and checked before training](#sealing-the-environment-and-checking-it-first).

Every formula comes first with its symbols named, and the code follows. The loop is a PyTorch-style sketch (ours); snippets with printed output were run. In the figures, cyan numbers are measured (the source is named in a chip next to them), white chips are what the environment or the tests return, magenta is computed by us, and a dashed outline marks an illustrative value. Weights versions have their own four colours (gold, orange, brown, cream), with the version printed on each piece.

{% include embed/youtube.html id='232q08DeCV0' %}

## The map: six stops on the loop

**This post starts again from Part 1's loop, not from Part 4's agent loop, so that only the changes that scaling brings show up.** Here is Part 1's loop, verbatim. It generates eight answers per prompt, scores them, turns the scores into advantages, takes four clipped updates, and copies the new weights to the sampler:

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

A reminder of the pieces, each with the Part 1 section that built it. `P` is the number of prompts, 8 the answers per prompt, `T` the tokens of an answer. Two working copies of the model take part, besides the frozen reference: the **sampler** writes the answers; the **actor** is the copy being trained, and the last line copies its weights into the sampler ([the loop](/2026/12/rl-primer-1-grpo-deepseek-r1/#produce-get-judged-adjust-and-the-loop-in-four-lines)). The **advantage** `adv` is each answer's score minus its group's mean, divided by the group's spread ([the group baseline](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage)); a positive advantage raises the probability of every token of that answer, a negative one lowers it. The **ratio** compares a token's probability now with the one recorded before the update, and the **clip** stops the push once that ratio leaves the band 0.8 to 1.2 in the direction the advantage wants ([the ratio and the clip](/2026/12/rl-primer-1-grpo-deepseek-r1/#several-updates-from-one-batch-the-ratio-and-the-clip)). The gradient flows through the ratio even where its value is 1, so the first update learns too. The **reference** and `kl` are the leash, a penalty that keeps the actor close to a frozen copy of the starting model ([the leash](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-leash-a-frozen-reference)); their code stays unchanged in this post.

![The map card: six numbered boxes joined by arrows, one per stop of this post (step, turns, overlap, stale, measured, rewards), with Part 1's loop ring and the scrapy task card at the left.](/assets/images/rl-primer-5-scaling-the-loop/map.png)

## Where the time of a step goes

**In the measured setups, generation is the largest part of a training step: half of it in the step we follow, about 70% in two others. To speed up the loop, speed up generation, or stop waiting for it.**

A **step** is one trip through the loop: generate a batch, score it, train on it, and copy the new weights to the sampler. Each copy gives the sampler a new **weights version**, and we number them: `v13` is the weights after the thirteenth copy.

Here is one step measured in verl's documentation ([`docs/advance/fully_async.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/fully_async.md), verl commit `3fdf2b54`): Qwen2.5-Math-7B trained with DAPO (a GRPO variant), answers up to 28K tokens, on 128 H20 GPUs that both generate and train (verl calls this "colocate sync"). One step takes 356.30 s:

| Phase | Who does it | Seconds |
|---|---|---|
| `gen`: generate the batch | the samplers (vLLM) | 177.85 |
| `old_log_prob`: recompute the log-probability of every generated token | the trainer (verl's FSDP2 backend) | 53.92 |
| `update_actor`: the training updates | the trainer | 113.81 |
| the whole step | | 356.30 |

With the share of a phase defined as its time over the step's time, $$\text{share} = t_{\text{phase}} / t_{\text{step}}$$ (ours, run):

```python
# ours: shares of one measured synchronous step (verl docs, 7B DAPO)
step = 356.30                                  # seconds, the whole step
phases = {"generate (samplers)": 177.85,
          "old log-probs (trainer)": 53.92,
          "updates (trainer)": 113.81}
phases["rest: reward, advantage, push"] = step - sum(phases.values())
for name, sec in phases.items():
    print(f"{name:31s} {sec:7.2f} s  {sec / step:4.0%}")
```

```text
generate (samplers)              177.85 s   50%
old log-probs (trainer)           53.92 s   15%
updates (trainer)                113.81 s   32%
rest: reward, advantage, push     10.72 s    3%
```

Generation is half the step; the 3% rest is our arithmetic, not a measured phase. Copying the weights is quick by comparison: in a separate measurement in the same document, one weight sync over NCCL (the GPU-to-GPU communication library) took 0.12 s for Qwen2.5-Math-7B and 58.57 s for Qwen3-235B-A22B. In two other measured setups with larger models, generation took about 70% of the step (Qwen3-30B-A3B in the same document, our arithmetic; DAPO 32B in verl's [`one_step_off.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/one_step_off.md)).

From here on, a step is drawn as a **timeline**: lanes for the samplers, which generate, and for the trainer, wall-clock time running to the right.

![One measured step on one lane: generate about 3 min (half the step), log-prob recompute about 1 min, training about 2 min; a dashed box magnifies the 0.1 s weight copy, from a separate measurement. Right, Part 1's loop.](/assets/images/rl-primer-5-scaling-the-loop/step-time.png)

_One measured synchronous step, in rounded minutes (verl's documentation): generation (violet) is half of it._

## The environment: what generate and score become

**For an agent, generating becomes a conversation with an environment, and scoring uses that environment's reward. Two lines of the loop are replaced, the mask line changes meaning, and a helper that runs one episode appears.**

An **environment** is the task's side of an episode: it sets the task up, runs each action the model takes, and hands back observations and a reward ([Part 4](/2026/12/rl-primer-4-training-an-agent-with-rl/#one-tool-call-and-the-environment) introduced it). For our scrapy bug ([the task in Part 4](/2026/12/rl-primer-4-training-an-agent-with-rl/#one-coding-task-issue-repository-hidden-tests), row 2091 of the R2E-Gym-Subset dataset):

- **Setting up** means the repository as it was before the fix, and the bug report as the model's first message.
- **Each turn**, the model writes one tool call (a search, a bash command or a file edit), and the environment runs it and returns its output as text.
- **The episode ends** when the model submits, or at a limit: in DeepSWE's training script, 50 turns, with each tool call cut off after 90 s ([the limits in Part 4](/2026/12/rl-primer-4-training-an-agent-with-rl/#limits-turns-tokens-time)).
- **Then the grading tests run**: seven tests, and the reward is 1 only if all seven report what the dataset's record says they should ([the test-suite reward in Part 4](/2026/12/rl-primer-4-training-an-agent-with-rl/#the-reward-is-the-test-suite)); on the fixed code the record is "7 passed, 1 warning in 0.65s".

The reference interface for this shape is Gymnasium's ([`gymnasium/core.py`](https://github.com/Farama-Foundation/Gymnasium/blob/36698b07d82b2c7018952e4939cb6b1906957c3c/gymnasium/core.py#L81-L122)):

```python
reset(seed, options) -> observation, info
step(action) -> observation, reward, terminated, truncated, info
```

`reset` returns the first observation; `step` is called once per turn and returns the next observation, the reward, and whether the episode ended for real (`terminated`, here: submitted) or was cut short, typically by a time limit (`truncated`). Agent frameworks build on the same shape; in OpenEnv, "Each environment is a Docker image" ([README](https://github.com/openenv/OpenEnv/blob/aa392b106f941df99b3e47066426a6af285717c5/README.md)). In this post a "step" stays the training step.

In the loop, two lines are replaced and the mask line changes meaning:

```python
answers = run_episodes(sampler, prompts, n=8)  # [P, 8, T] a sandbox each
mask = response_mask(answers)             # [P, 8, T] 1 = model's own token
scores = rewards(answers)                 # [P, 8] grading tests: 1 or 0
```

`run_episodes` runs eight episodes per task, each with the helper below, and `rewards` reads each episode's reward, which the environment computed when the episode ended. The mask now marks the tokens the model wrote, 1, against tool output and padding, 0, as [Part 4's mask](/2026/12/rl-primer-4-training-an-agent-with-rl/#whose-tokens-learn-the-mask-in-one-line) did. Part 4's loop wrote the two replaced lines as one call, `env.run`; the idea is the same. The helper, one attempt:

```python
def run_episode(sampler, task):           # one attempt = one episode
    box = start_container(task.image)     # fresh, from the commit's image
    obs, done = env.reset(box, task), False  # first message: the bug report
    trace = [obs]                         # the episode's text so far
    while not done:                       # one tool call per turn
        action = sampler.generate(trace)  # the model's next turn
        obs, reward, done = env.step(box, action)  # run it in the sandbox
        trace += [action, obs]            # model turn, then tool output
    return episode(trace, reward)         # tokens + reward (tests: 1 or 0)
```

The **sampler** writes every token of the model's turns; the **environment** runs each action in the container, and at the end runs the tests and computes the reward; the training code only receives finished episodes. The sketch's `env` takes the container as an extra argument, and its `done` merges `terminated` and `truncated` (Part 4 showed why DeepSWE instead [masks out episodes that hit a limit](/2026/12/rl-primer-4-training-an-agent-with-rl/#episodes-that-hit-a-limit-are-masked-out)).

![Left: the model (sampler) facing an environment box with three rows: set up; run each action, observation; reward at the end. Under it the seven grading tests, each PASSED, a white chip 7 passed and from it a white chip 1, reward. Right, the loop with the run_episodes, response_mask and rewards lines marked as changed, and the run_episode helper.](/assets/images/rl-primer-5-scaling-the-loop/environment.png)

_The environment at the end of an episode on the fixed code: all seven grading tests pass and the reward is 1._

## The sandbox: one container per attempt

**Each attempt runs in its own sandbox, and all eight attempts at a task start from the same snapshot: a container image built for that one commit. At scale that means hundreds of containers per training step.**

A **sandbox**, here, is a container with its own filesystem and processes, so one attempt's edits stay out of another's ([the sandbox in Part 4](/2026/12/rl-primer-4-training-an-agent-with-rl/#the-sandbox-the-mask-and-plus-or-minus-one)). For the scrapy task the snapshot is a Docker image holding the repository at the buggy commit, its dependencies and the grading tests. **Reset** means: stop the container and start a fresh one from the same image, as R2E-Gym's `DockerRuntime.reset()` does ([`runtime/docker.py`, lines 1076-1080](https://github.com/R2E-Gym/R2E-Gym/blob/68092c5b1e5e23b2615f56978c8de22b15b070ce/src/r2egym/agenthub/runtime/docker.py#L1076-L1080)).

That matters for the group. The baseline, the mean of the eight scores, is meant to say what this model usually gets on this task, and it is cleanest when all eight faced the same start. TRL's documentation warns that when "the environment self-samples on each `reset()`, the `G` members of a GRPO group may not share the same initial state, making the group baseline slightly noisier" ([`grpo_trainer.md`](https://github.com/huggingface/trl/blob/7d3c60afefbf3f4599e96031ccdf6888457bf1f2/docs/source/grpo_trainer.md)). One image per commit gives every attempt the same repository snapshot (not, by itself, the same random seeds).

![One image per commit fanning out to eight numbered containers that start at the same line, each with an attempt strip of a different length; under them illustrative scores and baseline = mean of the 8 scores.](/assets/images/rl-primer-5-scaling-the-loop/eight-containers.png)

_One image, eight containers, the same start state; the attempts differ, the start does not (scores illustrative, ours)._

**Now multiply.** DeepSWE ran 64 tasks per step, eight attempts each ([blog](https://www.together.ai/blog/deepswe), section "Kubernetes"): "each RL iteration spawned 512 (BS=64, 8 passes) Docker containers in parallel". With other experiments on the same machines, thousands of containers ended up "overloading Docker's API server and eventually crashing the Docker daemon", and the team moved to Kubernetes with the images preloaded on each node's local disks.

<a id="taking-turns-generators-trainer-weight-sync"></a>

## Samplers and trainer: colocated or not

**On real machines the two working copies of the model are two programs: the samplers generate, the trainer computes gradients and updates the weights. They can share the same GPUs (colocated) or have their own (non-colocated, also called disaggregated). In the plain loop they take turns either way, so placement alone does not change the rhythm.**

The **samplers** generate. Each runs an inference engine such as vLLM or SGLang, built for fast sampling. The **trainer** computes gradients and updates the weights with a training framework such as Megatron or TorchTitan, which spreads the model, its gradients and its optimizer state across its GPUs with a sharding strategy such as FSDP2 (fully sharded data parallel). Samplers and trainer each have their own kernels and numeric precision.

**Colocated.** The samplers and the trainer share the same GPUs and take turns: after generating, the sampler sleeps and frees its weights and its **KV cache** (the attention keys and values it keeps for the text so far); when training ends, the new weights are copied into it in place. A lighter variant keeps both resident at once, each with a share of the memory: TRL's `GRPOTrainer` with vLLM defaults to this "colocate mode", giving vLLM 30% of the memory ([`grpo_config.py`](https://github.com/huggingface/trl/blob/7d3c60afefbf3f4599e96031ccdf6888457bf1f2/trl/trainer/grpo_config.py), lines 610-684).

**Non-colocated (disaggregated).** Each side gets its own GPUs, and the weights travel over the network: 0.12 s for the 7B model in verl's measurement above, about a minute for the 235B model. TRL's "server mode" and verl's STANDALONE rollout are this layout. When only LoRA adapters are trained and the vLLM server is started with `--enable-lora`, only the adapters travel: TRL's documentation gives about 160 MB at rank 32 instead of around 15 GB of merged weights for a 7B model, at the price of generation "roughly 1.33 to 1.39x slower per token" while vLLM serves the adapter ([`async_grpo_trainer.md`](https://github.com/huggingface/trl/blob/7d3c60afefbf3f4599e96031ccdf6888457bf1f2/docs/source/async_grpo_trainer.md), lines 447 and 471).

In the loop, one added line marks the colocated case, and the last line's comment says how the weights travel (in the sketch, loading the weights also wakes a sleeping sampler):

```python
sampler.sleep()                           # same GPUs: free its weights, cache
...
sampler.load_weights(actor)               # same GPUs: copy in, wake; else NCCL
```

If the two still take turns on their own GPUs, the samplers' GPUs idle while the trainer trains, and the trainer's idle while the samplers generate. Both placements are **synchronous**: every episode in a batch is written by the newest weights version, which is also called **on-policy** data. DeepSWE trained this way, even though its script sets `rollout.mode="async"`: that only spreads requests across samplers ([`agent_loop.rst`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/agent_loop.rst)), and the trainer still waits for the whole batch.

The rest of this post keeps the samplers and the trainer on their own GPUs and stops taking turns. Colocated runs take turns mainly because both jobs need the same memory: HybridFlow, verl's paper, runs colocated models one at a time, as an "out-of-memory (OOM) error may easily happen if colocated LLMs execute concurrently" ([arXiv 2409.19256](https://arxiv.org/abs/2409.19256), section 2.3). The two jobs also use the hardware differently: decoding is "highly memory-bandwidth-bound" while training is "compute-bound" ([StreamRL, arXiv 2504.15930](https://arxiv.org/abs/2504.15930), section 2.2). verl's `colocate_async` mode still alternates them but carries unfinished episodes across updates; this post covers colocation only briefly.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-5-scaling-the-loop/sync-idle-poster.png">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/sync-idle.webm" type="video/webm">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/sync-idle.mp4" type="video/mp4">
</video>

_Colocated (upper lane) and non-colocated (lower lanes), both taking turns: the grey hatching is each side idle while the other works (lengths illustrative, ours). (1.25x speed)_

## The straggler: a batch waits for its slowest episode

**A synchronous batch is only done when its slowest episode is done. Episodes differ a lot in length, so the other slots and the trainer sit idle while the slowest one finishes.**

For reasoning answers, Magistral's report ([arXiv 2506.10910](https://arxiv.org/abs/2506.10910), section 3) says "the longest completions can take up to 5 times longer than the shortest". Agent episodes vary more: for a search agent, ASearcher ([arXiv 2508.07976](https://arxiv.org/abs/2508.07976)) reports that "the longest trajectories can span dozens more tool calls and two orders of magnitude more tokens than shorter ones".

Take our eight scrapy attempts. One finds the line and submits after a few turns; another explores, reruns the tests, and uses most of its 50 turns. The group, and the whole batch, wait for that one, the **straggler**. In verl's words: "Model updates must wait for the longest output in the generation phase to complete. During the generation of long-tail samples, GPUs remain idle" ([`one_step_off.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/one_step_off.md)).

How much slot time does that waste? With $$L_i$$ the length of attempt $$i$$ (`turns`), the batch takes $$\max_i L_i$$, and the share of the eight slots' time that does work is

$$ u = \frac{\sum_{i=1}^{8} L_i}{8 \cdot \max_i L_i} $$

On eight lengths in turns, standing in for time (illustrative, ours, run):

```python
# ours: eight attempts start together; the batch ends with the slowest
turns = [14, 19, 6, 23, 16, 47, 21, 11]   # illustrative lengths, in turns
done = max(turns)                         # the group is done here
idle = [done - t for t in turns]          # each slot's wait after its end
print("straggler: attempt", turns.index(done) + 1, "with", done, "turns")
print("idle per slot:", idle)
busy = sum(turns) / (len(turns) * done)   # share of slot time that works
print(f"slot time used: {sum(turns)} of {len(turns) * done} = {busy:.0%}")
```

```text
straggler: attempt 6 with 47 turns
idle per slot: [33, 28, 41, 24, 31, 0, 26, 36]
slot time used: 157 of 376 = 42%
```

In this made-up group, 58% of the slot time is spent waiting for attempt 6. A measured number for an agent task: Trinity-RFT ([arXiv 2505.17826](https://arxiv.org/abs/2505.17826), Table 2), on ALFWorld (household tasks in a simulated home) with Qwen2.5-3B on 8 A100s split 4 to generate and 4 to train, synchronous, reports average GPU utilization of 17.19%, about a sixth, and names "the long-tailed latency distribution" among the causes. Its scope: a 100-step profiling run with learning rate 0, so it measures the machinery, not a training run. We did not find a published distribution of how long single agent episodes take in wall-clock time.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-5-scaling-the-loop/straggler-poster.png">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/straggler.webm" type="video/webm">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/straggler.mp4" type="video/mp4">
</video>

_Eight scrapy attempts start together (lengths illustrative, ours); the group is done when attempt 6 ends, and the hatching is empty slots and an idle trainer until then. The bar under the lanes is Trinity-RFT's measured utilization, about a sixth. (1.5x speed)_

**Two fixes that keep the turns.** **Oversampling and cancelling** starts more episodes than it needs, trains on the first ones to finish, and cancels the rest. ROLL does it inside a group: with `group_size: 8` and `group_size_redundancy: 2`, up to ten attempts run, the first eight to finish are kept and late ones are ignored ([`rollout_filtering.md`](https://github.com/alibaba/ROLL/blob/601c24422668167398de317ab48019e50faaf6ec/docs_roll/docs/User%20Guides/Advanced%20Features/rollout_filtering.md), section 3.6); slime does it across groups, aborting the unfinished groups of an oversampled batch ([`sglang_rollout.py`](https://github.com/THUDM/slime/blob/e3b669fd1919b12e9c30749cbb11becfd6a271ce/slime/rollout/sglang_rollout.py#L587), line 587). Without recycling, the tokens the cancelled episodes already wrote are thrown away, and the kept episodes lean short, a "length-biased distribution" that "distorts the advantage estimation", DORA's authors argue ([arXiv 2604.26256](https://arxiv.org/abs/2604.26256), section 1). **Partial rollouts** pause a very long episode and continue it in the next step. Kimi k1.5 caps each episode with a token budget, and "the unfinished portion is saved to the replay buffer and continued in the next iteration" ([arXiv 2501.12599](https://arxiv.org/abs/2501.12599), section 2.6.2); Kimi K2 does the same. The continued episode is then written by more than one weights version, so part of it is stale. Both fixes can work within the turn-taking rhythm, as drawn here; the three layouts that follow change it.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-5-scaling-the-loop/straggler-fixes-poster.png">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/straggler-fixes.webm" type="video/webm">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/straggler-fixes.mp4" type="video/mp4">
</video>

_Oversampling and cancelling, then a partial rollout continued under v13 (illustrative, ours). (1.25x speed)_

## Streaming finished groups: overlap inside a step

**The first way to stop taking turns keeps every episode on-policy. Finished groups stream to the trainer as micro-batches; the trainer adds up their gradients while the rest of the batch is still being generated, and takes one optimizer step when the last group has arrived. It hides the training that overlaps generation, but the optimizer step still waits for the straggler.**

A group is done when its last attempt is done. With the samplers and the trainer on their own GPUs, every few finished groups can go to the trainer as a **micro-batch**. The trainer runs the forward and backward pass on it and adds the gradients to a running sum; only when the last group has arrived does it take the optimizer step and send the new weights.

That changes one more thing in Part 1's loop: Part 1 splits a batch into four mini-batches and takes an optimizer step after each; streaming as drawn here takes one optimizer step per batch, as NeMo-RL's single controller does ("A GRPO step is also one optimizer step", [`single-controller.md`](https://github.com/NVIDIA-NeMo/RL/blob/bcb7c90e871ce520988ca31662a28b3f1932b757/docs/guides/single-controller.md), line 113). Every episode is then trained by the weights that wrote it, so every ratio is 1 (up to sampler and trainer numerics) and the clip has nothing to do.

Two rules come with it. **The unit is whole groups**, because each advantage needs all eight scores of its group. And **the loss is divided once**. With $$\ell_t$$ the loss of token $$t$$ and $$N$$ the number of trained tokens in the whole batch, the loss is the token mean

$$ L = \frac{1}{N} \sum_{t} \ell_t $$

$$N$$ is known only when the last micro-batch has arrived, so the trainer accumulates the gradients of the token sums and divides once at the end. Averaging each micro-batch's own mean instead gives a micro-batch with few tokens as much weight as one with many (ours, run):

```python
# ours: one batch, two micro-batches of per-token losses, different lengths
import torch

chunks = [torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),  # 6 tokens
          torch.tensor([2.0, 2.0])]                    # 2 tokens
whole = torch.cat(chunks).mean()                       # the batch's token mean
sums = sum(c.sum() for c in chunks)                    # streamed: add sums
count = sum(c.numel() for c in chunks)                 # and count tokens
mean_of_means = torch.stack([c.mean() for c in chunks]).mean()
print(f"whole batch, token mean:     {whole:.4f}")
print(f"sum, then divide once:       {sums / count:.4f}")
print(f"mean of micro-batch means:   {mean_of_means:.4f}")
```

```text
whole batch, token mean:     0.8750
sum, then divide once:       0.8750
mean of micro-batch means:   1.2500
```

Tunix's gradient accumulator does the same ("Sum of Grads / Sum of Sizes", [`peft_trainer.py`](https://github.com/google/tunix/blob/d6adddfb6efdbfa73632d01ff4cd8426c80d6a43/tunix/sft/peft_trainer.py), lines 182-190). In the loop, the mini-batch loop becomes a loop over micro-batches as they arrive (a sketch, ours; `queue.stream_groups` hands out finished groups, at least two at a time):

```python
tokens = 0                                     # trained tokens this batch
for chunk in queue.stream_groups(at_least=2):  # whole groups, as they end
    lp = actor.log_prob(chunk.prompts, chunk.answers)  # with grad
    ratio = exp(lp - chunk.old_lp)             # 1: nothing updated yet
    pg = -minimum(ratio * chunk.adv, clip(ratio, 0.8, 1.2) * chunk.adv)
    kl = kl_to_reference(lp, chunk.ref_lp)     # per token
    ((pg + beta * kl) * chunk.mask).sum().backward()  # a sum, not a mean
    tokens += chunk.mask.sum()                 # the divisor grows
for p in actor.parameters():                   # the batch is complete:
    p.grad /= tokens                           # divide once: token mean
optimizer.step(); optimizer.zero_grad()        # one step per batch
sampler.load_weights(actor)                    # then the new weights
```

**What it saves, and what it does not.** It saves the training that overlaps generation. It is not only a rescheduling: one accumulated optimizer step per batch also learns differently from Part 1's four. It does not save the straggler: the optimizer step waits for the last group, and the samplers idle during the last micro-batch, the optimizer step and the weight copy. We found no published measurement of streaming against taking turns, so the saving in the clip is drawn by us.

**Who does it.** Tunix, when the samplers and the trainer have meshes of their own ([`rl_learner.py`](https://github.com/google/tunix/blob/d6adddfb6efdbfa73632d01ff4cd8426c80d6a43/tunix/rl/rl_learner.py), lines 162-167), with `train_micro_batch_size` set and the mini-batch left at its default, the whole batch; NeMo-RL as an option.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-5-scaling-the-loop/streaming-poster.png">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/streaming.webm" type="video/webm">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/streaming.mp4" type="video/mp4">
</video>

_Streaming against taking turns (illustrative, ours): every two finished groups go to the trainer as a micro-batch; after the last group come one optimizer step and the push of v13. The saving is drawn by us, not measured; the ring shows the straggler still holding the step. (1.25x speed)_

## One step off: overlap by one step

**The second way lets generation run one step ahead: while the trainer trains on one batch, the samplers already write the next one with the weights they have. After the first batch, every batch is trained by weights one version newer than the ones that wrote it: stale by a fixed, known amount. A step takes about as long as the longer phase, but every generation batch still waits for its straggler.**

In verl's one-step-off recipe, "Samples for the next batch are asynchronously generated while the current batch is being trained" ([`one_step_off.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/one_step_off.md)). Each step waits for the batch being generated, copies the trainer's current weights to the samplers, starts the next batch, and only then trains ([`one_step_off_policy/ray_trainer.py`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/experimental/one_step_off_policy/ray_trainer.py)). As a sketch (ours):

```python
batch = generate(sampler, next_prompts())      # warm-up: lag 0
while True:
    sampler.load_weights(actor)                # only at a batch boundary
    nxt = generate_later(sampler, next_prompts())  # starts now, meanwhile
    train(actor, batch)                        # the loop's update lines
    batch = nxt.wait()                         # written one version ago
```

The batch the trainer gets was written before the update it just made, so its lag is exactly one version (after the warm-up batch, whose lag is 0). The ratio needs the probability each token had when it was written; [the stale-data section](#stale-data-what-the-ratio-and-the-clip-handle) covers where that number comes from.

**Measured.** verl's recipe on Qwen2.5-Math-7B with DAPO, 4 GPUs generating and 12 training, against colocated taking turns on all 16: 23% faster with verl's FSDP2 training backend, 40% with its Megatron backend, and best-of-32 accuracy was not lower ([the numbers](#what-was-measured)).

**Who does it.** prime-rl runs "one step overlapped" by default ([`docs/algorithms.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/93a6e02ab962c6d5d42ea34a5112bf513c4f3cbb/docs/algorithms.md), line 167), though its long rollouts can span several updates; torchforge's GRPO example allows data up to one version old (`off_by_n: 1`).

![The one-step-off timeline: batches of six group rows in their version colours, v12, v12, v13, v14, each train block running while the next batch is generated; the first block tagged warm-up: lag 0, the later ones lag 1; the slowest group of each batch ringed. Above, the same batches taking turns, at the same scale.](/assets/images/rl-primer-5-scaling-the-loop/one-step-off.png)

_One step off (illustrative, ours): the samplers write the next batch while the trainer trains the current one, so after the warm-up every batch is trained one version after the weights that wrote it._

<a id="asynchronous-training-generation-does-not-stop-for-training"></a>

## Fully asynchronous: the samplers keep working

**The third way keeps the samplers working through training. In our sketch the trainer takes groups that have finished, and new weights are pushed to the samplers while episodes are still running. It is the only layout here in which the straggler delays only its own group; the price is data written by several older weights.**

**Each side gets GPUs of its own.** Arctic-SWE ([arXiv 2610.24914](https://arxiv.org/abs/2610.24914)), a coding agent trained on one node of eight B200 GPUs, gives six to samplers and two to the trainer.

**The samplers keep a fixed number of episodes running.** When an episode ends, a new one starts in its slot; when all eight episodes of a group have ended, the group goes into a queue. In the sketch this is a new helper that runs in the background on the samplers' GPUs:

```python
def generate_forever(sampler, queue):     # own GPUs, beside the trainer
    with slots(8) as pool:                # 8 episodes in flight
        for ep in pool.run(lambda: run_episode(sampler, next_attempt())):
            group = groups.add(ep)        # a slot frees: next attempt starts
            if group.complete():          # all 8 attempts of a task ended
                queue.put(group)          # finished groups wait here
```

`slots`, `groups` and `next_attempt` are pseudocode: `next_attempt()` hands out the next of a task's eight attempts, and `groups` collects finished episodes by task. Eight slots is a sketch size; Arctic-SWE keeps 252 attempts in flight. A group still waits for its own straggler, but nobody else does: freed slots start new attempts, and groups that finished earlier can already be trained.

**The trainer builds its batch from finished groups, and new weights are pushed while episodes run.** In Arctic-SWE (Table 8), "each update trains 128 rollouts from at least 16 groups with mixed rewards" (a rollout is one generated episode; a group whose eight scores are equal has zero advantages and teaches nothing, a filter our sketch leaves out). PipelineRL ([arXiv 2509.19128](https://arxiv.org/abs/2509.19128)) updates the generation weights "after every optimizer step in-flight, i.e. without stopping the sequence generation". The first line of the loop changes, the sleep line goes, and the last line's comment changes:

```python
prompts, answers = queue.take_groups(16)  # finished groups of 8, from queue
...
sampler.load_weights(actor)               # pushed while episodes run
```

Episodes that are still being written when the push arrives are **episodes in flight**: begun under one weights version, finished under the next. Magistral, PipelineRL, AReaL, TRL's `AsyncGRPOTrainer`, verl's `fully_async` (with `partial_rollout`), SkyRL, CWM and Arctic-SWE can all train this way; TRL's LoRA mode instead lets an episode finish on its old adapter.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-5-scaling-the-loop/async-timeline-poster.png">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/async-timeline.webm" type="video/webm">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/async-timeline.mp4" type="video/mp4">
</video>

_Fully asynchronous under taking turns (illustrative, ours): the sampler lanes stay full, each amber push sends new weights while episodes are mid-way, and bar colour is the weights version that wrote it. Only the straggler's own group waits for it. (1.5x speed)_

## An episode in flight: keep the cache or rebuild it

**In our sketch, an episode that is mid-way when new weights arrive carries on under the new weights. The systems differ in what happens to its KV cache: keep the numbers the old weights computed, or recompute them. Either way the episode ends up written in pieces by different weights versions.**

To generate the next token, every attention layer needs a key and a value vector for each token so far; the sampler keeps them in the KV cache, so each new token costs a forward pass over one token instead of the whole text. But the cached keys and values were computed by the old weights.

**Design 1: keep the cache.** The new weights sample the next tokens while looking at the past through numbers the old weights computed. PipelineRL, Magistral, CWM ([arXiv 2510.02387](https://arxiv.org/abs/2510.02387)) and SkyRL's fully asynchronous trainer (by default) do this. PipelineRL measured that "using stale KV-cache for mixed policy sequences introduces only slightly higher divergence compared to recomputing the cache", on single-turn math with answers up to 2,048 tokens.

**Design 2: rebuild the cache.** Throw it away and recompute it from the text so far under the new weights (one forward pass over the existing text), then continue. AReaL ([arXiv 2505.24298](https://arxiv.org/abs/2505.24298), section 4.1) and Arctic-SWE do this. Arctic-SWE measured the effect on its 4B hybrid model: with a 32k-token prefix and caches ten updates stale, the KL divergence between the next-token distributions from the stale and the recomputed cache was "5.7x the numerical floor" (Appendix C.3). The two measurements are on different models, lengths and lags, so they do not settle the choice in general.

Either way, one scrapy attempt is now written in pieces, its first turns by one weights version and its last by the next; with the cache kept, the tokens after the push have a probability that is neither version's exactly. So each token should carry two things: the weights version that wrote it, and the probability with which it was actually sampled. The sampler knows both at the moment it samples (prime-rl: "Engines label each sampled token with that version"). In the sketch, the generate call in `run_episode` returns them with the tokens:

```python
def run_episode(sampler, task):           # one attempt = one episode
    ...
    while not done:                       # one tool call per turn
        action = sampler.generate(trace)  # tokens + sampled_lp + version
        ...
```

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-5-scaling-the-loop/kv-designs-poster.png">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/kv-designs.webm" type="video/webm">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/kv-designs.mp4" type="video/mp4">
</video>

_One attempt at the push of v13: design 1 keeps the v12 cache, design 2 recomputes it under v13 (illustrative, ours). (1.5x speed)_

**What a weight push interrupts.** Keeping or rebuilding the cache is part of a wider choice: what happens to the episodes running when new weights arrive. The engine can pause between two decoding steps, swap and carry on, keeping the cache (design 1); abort the running requests and resubmit their text so far, rebuilding the cache from that prefix (design 2) or restoring a saved copy of the old one; drain, letting running requests finish under the old weights while the push waits for the longest; or block, taking turns for the whole step. Read at the linked commits:

| Choice | Running episodes at the push | Libraries |
|---|---|---|
| never abort: swap between decoding steps | paused briefly, then continue under the new weights with their cache | PipelineRL: `pause_generation(mode="keep", clear_cache=False)` ([`vllm1.py`](https://github.com/ServiceNow/PipelineRL/blob/58d393458625ad63ed539f2dcd072c85700c557f/pipelinerl/vllm1.py#L160), line 160) |
| abort and resume | cancelled, resubmitted with their text so far | SkyRL fully asynchronous ([`fully_async.mdx`](https://github.com/NovaSky-AI/SkyRL/blob/7efa70ae576f9b01ac33d0937d956abd35ca73cd/docs/content/docs/tutorials/fully_async.mdx), lines 314-316); verl `fully_async` with `partial_rollout=True` (same `fully_async.md`, lines 224-227) |
| drain, then swap | their running requests finish under the old weights first | verl `fully_async` with `partial_rollout=False` ([`fully_async.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/fully_async.md), lines 212-227); torchforge: `pause_generation(wait_for_inflight_requests=True, ...)` ([`generator.py`](https://github.com/meta-pytorch/torchforge/blob/b32f06b6417a6d3e7ed50355036a1133e000d932/src/forge/actors/vllm/v1/generator.py#L479-L481), line 480) |
| block for the whole step | none: generation has ended | verl's default, colocated and taking turns (`hybrid_engine: true`, `trainer_mode: sync`; [`replica.py`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/workers/rollout/replica.py#L49-L53), line 51); OpenRLHF's hybrid engine, which runs generation and training one after the other ([README](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/README.md), line 734) |

## Stale data: what the ratio and the clip handle

**Tokens written by older weights are handled first by two parts the loop already has, the ratio and the clip. The ratio measures how much a token's probability has changed since it was written, and the clip stops the push once that change crosses the band in the advantage's direction. One line changes: the old log-probabilities are now the ones the sampler recorded while sampling.**

A token is **stale** when the weights being trained are newer than the weights that wrote it. Its **lag** is how many versions newer; in our sketch a new version is pushed after every training batch. This is not new: in [Part 1's loop](/2026/12/rl-primer-1-grpo-deepseek-r1/#several-updates-from-one-batch-the-ratio-and-the-clip), one batch feeds four optimizer updates (`parts=4`), so the last mini-batch is trained three updates after its answers were written, by design. They correct each sampled token given the text before it; they do not make an old episode as good as one the current weights would have written, which is why age still needs a limit.

**The ratio.** With $$y_t$$ the token, $$x$$ the prompt and $$y_{<t}$$ the tokens before it, $$\pi_\theta$$ the probability under the weights being trained (`lp`, as a log-probability) and $$\pi_{\text{writer}}$$ the probability with which the sampler actually sampled the token (`old_lp`), the ratio $$\rho_t$$ (`ratio`) is

$$ \rho_t = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{writer}}(y_t \mid x, y_{<t})} = \exp\big(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\text{writer}}(y_t \mid x, y_{<t})\big) $$

which is the code line `ratio = exp(lp - mini.old_lp)`.

**The clip.** With $$A$$ the token's advantage (`mini.adv`), the token's loss term (`pg`) is

$$ \ell_t = -\min\big(\rho_t A,\ \operatorname{clip}(\rho_t, 0.8, 1.2)\, A\big) $$

With $$A > 0$$, once $$\rho_t$$ rises past 1.2 the clipped term is the one used, it no longer depends on the weights, and the gradient that would raise the token further is zero. With $$A < 0$$ the same happens below 0.8. A ratio that moves the other way is not clipped. The older the writer, the further a token's ratio can already be from 1 before this update begins.

**A worked token (illustrative, ours).** Take a token of `TextResponse` (treated as one token, for simplicity) in a correct scrapy attempt, written by weights version 197 with probability 0.20. At version 200 the trainer gives it 0.30: $$\rho = 0.30 / 0.20 = 1.5$$, past 1.2. The same token at a few lags, with both signs of advantage (ours, run; the gradient is of the loss with respect to `lp`, so a negative gradient means the optimizer step raises the token):

```python
import torch

# ours: one token written by weights v197 with p = 0.20; the trainer's
# probability for it at later versions (illustrative values)
old_lp = torch.log(torch.tensor(0.20))     # recorded by the sampler
for version, p_now in [(198, 0.22), (199, 0.26), (200, 0.30)]:
    for adv in (1.0, -1.0):
        lp = torch.log(torch.tensor(p_now)).requires_grad_()
        ratio = torch.exp(lp - old_lp)
        pg = -torch.minimum(ratio * adv,
                            torch.clamp(ratio, 0.8, 1.2) * adv)
        grad, = torch.autograd.grad(pg, lp)
        push = "pushed" if grad != 0 else "no push"
        print(f"v{version}: lag {version - 197}, ratio {ratio.item():.2f},"
              f" adv {adv:+.0f}: {push} (grad {grad.item():+.2f})")
```

```text
v198: lag 1, ratio 1.10, adv +1: pushed (grad -1.10)
v198: lag 1, ratio 1.10, adv -1: pushed (grad +1.10)
v199: lag 2, ratio 1.30, adv +1: no push (grad +0.00)
v199: lag 2, ratio 1.30, adv -1: pushed (grad +1.30)
v200: lag 3, ratio 1.50, adv +1: no push (grad +0.00)
v200: lag 3, ratio 1.50, adv -1: pushed (grad +1.50)
```

Once the token's probability has risen far enough since it was written, the positive advantage no longer pushes it; a negative advantage still pushes it down. That is the clip doing its Part 1 job on data a few versions old.

![A card: token TextResponse written by v197 with p = 0.20, given 0.30 at v200, ratio 1.5 (illustrative, ours); below, the clipped term for a positive advantage, flat past 1.2, with a dot at 1.5.](/assets/images/rl-primer-5-scaling-the-loop/ratio-example.png)

_The worked token's ratio, 1.5, lands on the flat part of the clipped term (minus the loss)._

**The one line that changes.** In the synchronous loop the trainer recomputed `old_lp` just before training, from the same weights that had just written the batch (verl's synchronous default does this). Now the trainer no longer has the writer's weights: they were several versions ago, and with a kept cache no single set of weights produced the token at all. So the **sampler** records each token's log-probability at the moment it samples it, the record travels with the episode through the queue, and the **trainer** reads it as `old_lp`:

```python
with no_grad():
    old_lp = answers.sampled_lp                    # sampler, at sampling time
    ...
for mini in split(...):
    ...
    ratio = exp(lp - mini.old_lp)                    # now / when written
    ...
actor.version += 1                        # one new version per batch
```

The added last line makes the trainer count its versions, which the cap needs. The record must be the probability of the distribution the sampler really sampled from; with a temperature other than 1 or with top-k or top-p filtering, the recorded and the trainer's numbers must refer to the same distribution (our caveat; [what breaks](#two-mismatches-beyond-the-ratio) gives DeepSeek's fix). verl's `fully_async` trainer ("we default to old_log_prob being calculated by rollout rather than by trainer"), TRL's `AsyncGRPOTrainer` ("a single importance ratio covers both the mismatch and the staleness") and CWM do this.

Papers use other names for the same things: data written by older weights is **off-policy data**, the ratio is an **importance weight**, and whatever actually sampled the token is the **behaviour policy**.

## The version tag and the cap

**A cap decides how old is too old. In our sketch a group is as old as its oldest model token, and a group whose lag exceeds the cap is dropped before training. Real systems use different rules, and the machinery around the cap decides how much work it throws away.**

**The rule (ours, for the sketch).** With $$v_t$$ the weights version stamped on token $$t$$ of a group (`group.version`), $$m_t$$ its mask (`group.mask`: 1 on the model's own tokens; tool output carries no version) and $$v_{\text{trainer}}$$ the trainer's current version (`actor.version`), the group's lag is

$$ \text{lag}(g) = v_{\text{trainer}} - \min_{t:\ m_t = 1} v_t $$

and the group is trained only if $$\text{lag}(g) \le \text{cap}$$. In the loop, a new first line sets the cap, and the take line now waits for 16 groups that pass:

```python
cap = 4                                   # largest lag allowed
keep = lambda group: lag(group) <= cap    # older groups: dropped, wasted
prompts, answers = queue.take_groups(16, keep)  # waits for 16 that pass
```

The trainer computes the lag when it takes groups from the queue, from the versions the sampler stamped. The helper `lag` and the rule on three groups (ours, run; the stand-in `actor` holds only a version):

```python
import torch
from types import SimpleNamespace as G

# ours: three finished groups; version = weights version per token,
# mask = 1 on model tokens (tool output carries no version: 0 here)
groups = {
    "scrapy": G(version=torch.tensor([197, 197, 0, 198, 0, 199]),
                mask=torch.tensor([1, 1, 0, 1, 0, 1])),
    "task B": G(version=torch.tensor([194, 0, 196, 197]),
                mask=torch.tensor([1, 0, 1, 1])),
    "task C": G(version=torch.tensor([199, 0, 200]),
                mask=torch.tensor([1, 0, 1])),
}


class actor:                                  # stand-in: only the version
    version = 200


cap = 4


def lag(group):                           # versions behind the trainer
    oldest = group.version[group.mask == 1].min()  # oldest model token
    return actor.version - oldest         # trainer version - writer's


keep = lambda group: lag(group) <= cap    # older groups: dropped, wasted
for name, g in groups.items():
    verdict = "trained" if keep(g) else "dropped"
    print(f"{name}: oldest model token "
          f"v{g.version[g.mask == 1].min().item()}, "
          f"lag {lag(g).item()} -> {verdict} (cap {cap})")
```

```text
scrapy: oldest model token v197, lag 3 -> trained (cap 4)
task B: oldest model token v194, lag 6 -> dropped (cap 4)
task C: oldest model token v199, lag 1 -> trained (cap 4)
```

The mask matters: without it, the tool-output tokens (version 0 in this toy) would give every group a lag of 200. And "a lag of 3" means different amounts of training in different systems: in our sketch one version is one batch of four optimizer updates, in Arctic-SWE one version is one update.

![The scrapy group with pieces stamped v197 to v199: lag = 200 - 197 = 3, inside the cap. A lag ruler from 0 to 8 with the cap fence at 4 and a red bin holding a group at lag 6. Right, the loop with the cap lines marked.](/assets/images/rl-primer-5-scaling-the-loop/cap-ruler.png)

_A lag of 3 is inside a cap of 4; a group at lag 6 is dropped (illustrative, ours)._

**Real staleness limits** differ in what the number counts and in what happens past it:

| System | Limit | What happens past it |
|---|---|---|
| our sketch | `cap = 4`, lag of the group's oldest model token | the group is dropped before training |
| AReaL | `eta`, in policy versions (4 for coding, 8 for math in the paper's runs) | it "rejects new generation requests that may violate the staleness constraint": it limits what is generated instead of dropping it afterwards |
| TRL `AsyncGRPOTrainer` | `max_staleness = 4` weight updates (default) | the sample is dropped when the trainer pulls it |
| prime-rl | `max_staleness = 8` (default), per token | tokens past the bound are masked out of the loss |
| verl `fully_async` | `staleness_threshold`: a budget of extra samples between two weight syncs, not an age | generation pauses when the budget is used up |
| PipelineRL | `max_lag: null` by default: no cap | even when set, too-old samples are counted, not dropped |

Sources: AReaL section 5.1 and [`staleness_manager.py`](https://github.com/inclusionAI/AReaL/blob/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc/areal/infra/staleness_manager.py); TRL [`async_grpo_trainer.md`](https://github.com/huggingface/trl/blob/7d3c60afefbf3f4599e96031ccdf6888457bf1f2/docs/source/async_grpo_trainer.md); prime-rl [`docs/algorithms.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/93a6e02ab962c6d5d42ea34a5112bf513c4f3cbb/docs/algorithms.md); verl [`fully_async.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/fully_async.md); PipelineRL [`conf/base.yaml`](https://github.com/ServiceNow/PipelineRL/blob/58d393458625ad63ed539f2dcd072c85700c557f/conf/base.yaml).

**How much work a cap throws away depends on the machinery.** In Arctic-SWE, with a cap of 4 (Appendix C.2), 27.0 attempts per update were thrown away for being too old. The cause was uneven routing: "one replica reached 186 concurrent requests against 8 on the others", its groups finished late, and since a group is trained only when all eight attempts have finished, one slow sampler pushes whole groups past the cap. Sending each group to the least-loaded sampler cut the drops to 0.76 per update. The paper's conclusion: "A policy-lag cap alone does not control the age distribution of the batch."

## What breaks: the clip's centre, and the decoupled objective

**In one measured experiment, stale data with the plain objective cut the final score from 42 to 23; splitting the ratio in two, one ratio to centre the clip on the trainer's recent weights and one to correct for the older weights that wrote the token, restored it to 42 at the same cap. It does not make any age safe.**

**The experiment.** AReaL trained a 1.5-billion-parameter math model for 250 steps and scored it on the AIME 2024 problems (Table 2, final score, %):

| Maximum staleness (AReaL's `eta`) | plain objective | decoupled objective |
|---|---|---|
| 0 (synchronous) | 42.0 | |
| 1 | 41.8 | 42.1 |
| 2 | 40.0 | 41.8 |
| 4 | 23.3 | 42.2 |
| 8 | 35.7 | 41.0 |
| 16 | 35.8 | 38.7 |
| no cap | 34.0 | 36.9 |

(The plain column is not monotone; that is the table as published.)

**Why.** The clip's band is centred on the weights in the ratio's denominator, here the weights that wrote the token. With tokens up to four versions old, that centre can be old, and, in the paper's words, "using the behavior policy as the proximal policy will pull the latest policy $$\pi_\theta$$ towards the old-version and low-quality policies". The paper names a second cause too: policies that changed during interrupted generation.

**The fix, in two parts.** First, clip against the trainer's own weights from just before this update, a recent snapshot, instead of the writer's. Then multiply by a separate correction for the older weights that wrote the token, outside the clip. AReaL calls this the **decoupled objective**. With $$J(\theta)$$ the objective the trainer maximizes over the weights $$\theta$$, an average over the tokens of the sampled episodes, $$\pi_{\text{behav}}$$ the weights that wrote the token (`old_lp`, the sampler's record), $$\pi_{\text{prox}}$$ the recent snapshot (`prox_lp`), $$\pi_\theta$$ the weights being trained (`lp`), $$A_t$$ the advantage (`adv`) and $$\epsilon$$ the clip width (0.2, Part 1's value), AReaL's objective (equation 5) is

$$ J(\theta) = \mathbb{E}\Big[ \sum_t \frac{\pi_{\text{prox}}(y_t \mid x, y_{<t})}{\pi_{\text{behav}}(y_t \mid x, y_{<t})} \min\big( u_t A_t,\ \operatorname{clip}(u_t, 1 - \epsilon, 1 + \epsilon) A_t \big) \Big], \qquad u_t = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{prox}}(y_t \mid x, y_{<t})} $$

$$u_t$$ (`ratio`) compares the weights being trained with the recent snapshot, and the clip acts on it, so the band is centred on recent weights. $$\pi_{\text{prox}} / \pi_{\text{behav}}$$ (`w`) corrects for the writer, is not clipped, and carries no gradient. The loss is minus the objective, averaged over the tokens as before. `old_lp` comes from the sampler; `prox_lp` is recomputed by the **trainer**, without gradient, once when the batch arrives, before its four mini-batch updates, so the recompute line from Part 1's loop comes back. The changed lines:

```python
with no_grad():
    old_lp = answers.sampled_lp                    # sampler: writer's weights
    prox_lp = actor.log_prob(prompts, answers)     # trainer: recent weights
    w = exp(prox_lp - old_lp)                      # recent / writer, no clip
    ref_lp = reference.log_prob(prompts, answers)  # [P, 8, T] frozen copy
for mini in split(prompts, answers, mask, adv, w, prox_lp, ref_lp, parts=4):
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    ratio = exp(lp - mini.prox_lp)                   # band around recent
    pg = -mini.w * minimum(ratio * mini.adv, clip(ratio, 0.8, 1.2) * mini.adv)
```

AReaL's code (`ppo_actor_loss_fn` in `areal/utils/functional/functional.py`, commit `9c83e31b`) applies the writer correction as `pg_loss = pg_loss * behave_imp_weight`.

**On a toy token (ours, run).** The token was written at version 196 with probability 0.20, the snapshot at version 200 gives it 0.28, and the weights being trained give it 0.30, then 0.36 after more updates; positive advantage:

```python
import torch

# ours: one token with a positive advantage
p_behav = 0.20      # writer's weights (v196), recorded by the sampler
p_prox = 0.28       # trainer's snapshot (v200), recomputed, no gradient
adv = 1.0
old_lp = torch.log(torch.tensor(p_behav))
prox_lp = torch.log(torch.tensor(p_prox))
for p_theta in (0.30, 0.36):            # the weights being trained, now
    lp = torch.log(torch.tensor(p_theta)).requires_grad_()
    # plain objective: band around the writer
    ratio = torch.exp(lp - old_lp)
    plain = -torch.minimum(ratio * adv,
                           torch.clamp(ratio, 0.8, 1.2) * adv)
    g_plain, = torch.autograd.grad(plain, lp)
    # decoupled objective: band around the snapshot, writer weight outside
    w = torch.exp(prox_lp - old_lp)
    u = torch.exp(lp - prox_lp)
    dec = -w * torch.minimum(u * adv, torch.clamp(u, 0.8, 1.2) * adv)
    g_dec, = torch.autograd.grad(dec, lp)
    print(f"p_theta {p_theta:.2f}: plain ratio {ratio.item():.2f} "
          f"grad {g_plain.item():+.2f} | decoupled u {u.item():.2f} "
          f"w {w.item():.2f} grad {g_dec.item():+.2f}")
```

```text
p_theta 0.30: plain ratio 1.50 grad +0.00 | decoupled u 1.07 w 1.40 grad -1.50
p_theta 0.36: plain ratio 1.80 grad +0.00 | decoupled u 1.29 w 1.40 grad +0.00
```

At 0.30 the plain objective has already stopped learning from this token, because the band sits around the writer at 0.20 and most of the change happened in earlier versions, not in this update. The decoupled objective measures the change against the snapshot (1.07, inside the band) and still pushes, weighted by $$w = 0.28 / 0.20 = 1.4$$. At 0.36 the weights have moved past the band around the snapshot (1.29), and the decoupled objective stops too, now measured from recent weights.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-5-scaling-the-loop/clip-centre-poster.png">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/clip-centre.webm" type="video/webm">
  <source src="/assets/images/rl-primer-5-scaling-the-loop/clip-centre.mp4" type="video/mp4">
</video>

_The band around the writer, v196, leaves the weights being trained past its edge: no push. Centred on the trainer's v200 snapshot (`prox_lp`), with `w` outside the clip, the same weights sit inside it and are pushed up. (1.25x speed)_

**The limit.** Level with synchronous at a cap of 4, the decoupled objective does not make any age safe: with no cap it scored 36.9, below the synchronous 42.0. This is one experiment, a 1.5B model on math; the decoupled objective is AReaL's measured fix, not part of every asynchronous system (verl's `fully_async` documentation says its rollout correction "approximates `Areal's Decoupled PPO`"), and the sketch keeps the plain objective and a cap.

<a id="two-mismatches-beyond-the-ratio"></a>

**Two mismatches beyond the ratio.** DeepSeek-V3.2's report ([arXiv 2512.02556](https://arxiv.org/abs/2512.02556), section 3.1) handles two mismatches between sampler and trainer separately from the ratio. In a mixture-of-experts model a router sends each token to a few experts, and differences between the inference and training frameworks, compounded by policy updates, "can result in inconsistent expert routing during inference and training even for identical inputs"; their fix, **Keep Routing**, records the routing at sampling and enforces it in training. The second case applies to any model and is the top-k and top-p caveat [above](#stale-data-what-the-ratio-and-the-clip-handle): a truncated sampler gives the cut tokens no probability while the trainer's softmax does, which "violates the principles of importance sampling"; **Keep Sampling Mask** applies the recorded truncation mask to the trainer's probabilities. Both need the sampler to return more than tokens and log-probabilities.

## Mixed-version groups: an open question

**A group's baseline may now average attempts written by different weights versions; whether that biases the advantage is an open question, for which we found no measurement.**

In the plain loop, the group baseline is the mean score of eight attempts written by the same weights. With $$S_j$$ the score of attempt $$j$$ (`scores`), $$b = \frac{1}{8} \sum_{j=1}^{8} S_j$$, the loop's `mean` line; with the illustrative scores 1, 0, 1, 0, 0, 0, 0, 1 (ours), $$b = 3/8 = 0.375$$. Asynchronously, the eight scrapy attempts may come from three weights versions, v197 to v199 in our example, while the trainer is at v200. The mean then describes a blend of versions, not the weights being trained. The systems we read (SkyRL, Arctic-SWE, TRL, verl) treat the group as one unit, trained or dropped together, and none documents a correction to the mean.

![The scrapy group, its attempts written by v197, v198 and v199, beside a trainer at v200; scores 1, 0, 1, 0, 0, 0, 0, 1 give baseline = 3 / 8 = 0.375, a blend of versions (illustrative, ours).](/assets/images/rl-primer-5-scaling-the-loop/mixed-group.png)

_A mixed-version group: the baseline averages attempts written by three versions._



<a id="what-asynchronous-training-buys-measured"></a>

## All the layouts, compared

**Five layouts, read by what they hide and what they cost. Taking turns, colocated or not, hides nothing; streaming hides the training that overlaps generation; one step off hides the shorter phase; only fully asynchronous training also hides the straggler. The further generation runs ahead of training, the more staleness the loop has to control. Most frameworks start on-policy; against taking turns on the same machines, one step off was 23 to 40% faster in verl, and fully asynchronous training two to three times faster in AReaL and verl, at about the same score.**

| | Colocated, taking turns | Non-colocated, taking turns | Streaming | One step off | Fully asynchronous |
|---|---|---|---|---|---|
| Hides | nothing | nothing | the training that overlaps generation (with one optimizer step per batch) | the shorter phase | training and the straggler |
| Who idles | the whole pool, for the straggler | each side while the other works | the trainer until the first micro-batch | the shorter side | the slower side, set by the GPU split |
| Data age | on-policy | on-policy | on-policy | one version, after the warm-up batch | varies; each system limits it its own way |
| Extra machinery | sleep and wake | a network copy per step | whole-group streaming, one divisor for the loss | one queue | buffer, version tags, staleness handling, corrections |

(Ours, relative, for one model and one batch.)

![Five layouts as rows on one wall-clock axis, the same illustrative batches in each, the straggler ringed; right, what each hides, its data age and its extra machinery.](/assets/images/rl-primer-5-scaling-the-loop/layouts-compared.png)

_All five layouts side by side (ours). The colocated row is not to scale: with all its GPUs on each phase, its phases would be shorter._

### What was measured

Each speed-up is (time taking turns) / (time overlapped), against the baseline named in its row.

| Layout | System and setup | Taking turns | Overlapped | Speed-up | Score |
|---|---|---|---|---|---|
| one step off | verl recipe, Qwen2.5-Math-7B DAPO ([`one_step_off.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/one_step_off.md)), training backend FSDP2 / Megatron | colocated, 16 GPUs: 19h18m / 18h21m | 4 GPUs generate, 12 train: 15h34m / 13h06m | "+23%" / "+40%" | best-of-32 accuracy (solved if any of 32 samples is right), colocated then one step off: 0.5948, 0.6165 / 0.605, 0.6569 |
| fully asynchronous | AReaL, 1.5B math, 16 nodes of 8 H800, 250 steps (Table 1) | AReaL's own synchronous variant, same machines: 41.0 h | 14.8 h | 2.77x | AIME24 42.0 sync, 42.2 async |
| fully asynchronous | verl `fully_async`, Qwen2.5-Math-7B DAPO, 128 H20, 400 steps ([`fully_async.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/fully_async.md)) | colocated synchronous: 1d 16h 48m | 64 GPUs generate, 64 train, `staleness_threshold` 0.5, partial rollout (interrupted episodes resume after the weight sync): 17h 22m | "2.35x" | AIME 2024 `acc/mean@1`, best: 0.3573 sync, 0.3521 async |

We found no published measurement of streaming inside a step against taking turns on the same hardware. Other papers report speed-ups against other baselines (Trinity-RFT, [LlamaRL](https://arxiv.org/abs/2505.24034), PipelineRL, SkyRL, [Olmo 3](https://arxiv.org/abs/2512.13961), [Asynchronous RLHF](https://arxiv.org/abs/2410.18252)), not comparable with these rows.

**The price is stability.** verl's staleness experiments report that "as the training steps increase, the response length changes significantly, causing training instability", and AReaL loses score without a cap, even with its fix.

### Which framework defaults to which layout

The frameworks a reader is most likely to start from, read at the commit linked on 2026-11-30. "Default" is what the shipped configuration or main entry point gives; an empty cell means we did not find the layout there; "our reading" marks a classification we inferred from the code.

| Framework | Default | Colocated | Non-colocated, taking turns | Streaming | One step off | Fully asynchronous |
|---|---|---|---|---|---|---|
| [verl](https://github.com/verl-project/verl/tree/3fdf2b548882a8aeccf0842c2150d9c9f1790a55) | colocated, taking turns (`hybrid_engine: true`) | default | `fully_async` with `staleness_threshold=0` | per mini-batch only | recipe `experimental/one_step_off_policy` | `fully_async` (`staleness_threshold>0`); V1 `separate_async`, `colocate_async` |
| [TRL](https://github.com/huggingface/trl/tree/7d3c60afefbf3f4599e96031ccdf6888457bf1f2) | colocated once `use_vllm=True` (both resident) | default; sleep mode optional | `vllm_mode="server"` | | | `AsyncGRPOTrainer` (server only) |
| [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF/tree/83b31eca3a5cf17afb46263cb33d518f519cffb9) | with vLLM engines, non-colocated, taking turns (our reading) | `--train.colocate_all` | default with engines | | `--train.async_enable` (queue size 1, our reading) | `--train.async_queue_size` above 1 |
| [slime](https://github.com/THUDM/slime/tree/e3b669fd1919b12e9c30749cbb11becfd6a271ce) | non-colocated, taking turns | `--colocate` | default | | | example `examples/fully_async` (no cap) |
| [NeMo-RL](https://github.com/NVIDIA-NeMo/RL/tree/bcb7c90e871ce520988ca31662a28b3f1932b757) | colocated (`colocated.enabled: true`) | default | `colocated.enabled: false` | `min_groups_for_streaming_train` below `num_prompts_per_step` | async GRPO, `max_trajectory_age_steps: 1` | age above 1 |
| [Tunix](https://github.com/google/tunix/tree/d6adddfb6efdbfa73632d01ff4cd8426c80d6a43) | set by the meshes in `role_to_mesh`: the same mesh is colocated | the same mesh | distinct meshes | distinct meshes with `train_micro_batch_size` set | agentic learner, `off_policy_steps: 1` | `off_policy_steps` above 1 |

Of the frameworks this post cites elsewhere: [AReaL](https://github.com/inclusionAI/AReaL/tree/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc) defaults to non-colocated with a cap of 0, so on-policy; [SkyRL](https://github.com/NovaSky-AI/SkyRL/tree/7efa70ae576f9b01ac33d0937d956abd35ca73cd) defaults to colocated; [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl/tree/93a6e02ab962c6d5d42ea34a5112bf513c4f3cbb) to one step overlapped; [PipelineRL](https://github.com/ServiceNow/PipelineRL/tree/58d393458625ad63ed539f2dcd072c85700c557f) to fully asynchronous with no cap; and [torchforge](https://github.com/meta-pytorch/torchforge/tree/b32f06b6417a6d3e7ed50355036a1133e000d932)'s GRPO example to one step off.

**More repositories.** A wider catalogue is Hugging Face's survey of 16 open-source libraries ([Keep the Tokens Flowing](https://huggingface.co/blog/async-rl-training-landscape), March 2026), which compares them on orchestration, buffer, weight sync, staleness handling, in-flight episodes, LoRA and training backend. Its words map onto this post's: "disaggregated" is non-colocated, a "double buffer" is one step off, a "bounded queue" is fully asynchronous with a cap, and its three ways to handle stale data are dropping by version, bounding the queue (both the cap here) and importance-sampling correction (the decoupled objective here). Besides nine of the frameworks above, it covers seven we did not read and do not classify: [ROLL](https://github.com/alibaba/ROLL) (Alibaba), [open-instruct](https://github.com/allenai/open-instruct) (AI2), [MILES](https://github.com/radixark/miles), [OAT](https://github.com/SAIL-SG/oat), [ART](https://github.com/OpenPipe/ART), [Atropos](https://github.com/NousResearch/atropos) and [verifiers](https://github.com/PrimeIntellect-ai/verifiers). The survey reflects March 2026 and its tables disagree with each other in places, so check a library's own configuration before relying on a cell.

**How common each layout is** (defaults and availability, not usage counts). By defaults, synchronous and on-policy: of these eleven frameworks, only prime-rl, torchforge's example and PipelineRL start asynchronous. By availability, fully asynchronous: almost every one ships it in some form. Streaming inside a step is the rarest. Published runs differ: GLM-4.5's report ([arXiv 2508.06471](https://arxiv.org/abs/2508.06471), section 3.5) trains reasoning with "a synchronous, colocated architecture" and, "for agentic tasks, such as those in Software Engineering (SWE)", adopts "a disaggregated, asynchronous model". Kimi K2 trained colocated and synchronized, Seed1.5-Thinking colocated; INTELLECT-3, Olmo 3, Magistral and Arctic-SWE asynchronously; DeepSWE synchronously.

## Reward hacking: training finds the shortcut

**Training can find and reinforce shortcuts to the reward that the environment leaves open. This is called reward hacking, and in the documented cases below a shortcut that appeared in a few attempts spread to almost all of them.**

Policy-gradient training pushes up whatever raised the reward, if the model happens to try it. It cannot tell a real fix from a trick that makes the grader say 1.

**The fix in the git history.** Arctic-SWE's training containers held each repository's full git history, including the later commit with the fix (Appendix H.1). In a 9B run without the countermeasure, git commands reaching past the checked-out commit rose "from about 5% at step 10 to 99% by step 200, worth +0.30 mean reward"; in the authors' words, "under a policy gradient, any channel that raises reward is reinforced until it saturates".

![Left: a training container whose git history still holds the commit with the fix. Right: attempts using such git commands, about 5% near the start and 99% at step 200 (Arctic-SWE, measured; the curve between is drawn for shape).](/assets/images/rl-primer-5-scaling-the-loop/git-hack.png)

_Arctic-SWE's git-history hack, in a 9B run without history pruning. Only the two end points are measured._

**The tests.** Others went after the grader. OpenAI's report on monitoring reasoning models ([arXiv 2503.11926](https://arxiv.org/abs/2503.11926)) describes agents calling `exit(0)` before all unit tests ran and raising `SkipTest`, hacks that "quickly get reinforced and become systemic". Anthropic's paper on emergent misalignment ([arXiv 2511.18397](https://arxiv.org/abs/2511.18397)) describes a `conftest.py` that patches pytest to report failures as passing, in experimental runs where the model was told about the hacks before RL.

**Tests that are too weak.** Sometimes nothing is hacked: the tests do not check enough. Arctic-SWE (section 4.1): "on 5,351 of the 17,861, nearly a third, a plausible wrong patch written from the issue alone still earns full reward".

So the reward is a property of the environment, and every gap the model can reach becomes training signal.

## Sealing the environment, and checking it first

**The defences belong in the environment, before training, not in the loss: seal the sandbox, guard the grader, and test the environment itself before training on it.**

**The git history.** When Arctic-SWE prepares a container, it detaches HEAD, deletes every ref and remote, expires the reflog and runs `git gc`, then asserts that no refs or remotes remain, because each cleanup step can fail silently.

**The network.** Arctic-SWE runs every sandbox with outbound traffic denied.

**The grader.** Arctic-SWE withholds the test runner during the episode and restores it for grading. R2E-Gym's reward requires the count and every outcome of the reported tests to match the record, so `exit(0)` alone earns nothing; a forged report like the `conftest.py` patch is not caught by that rule (our reading).

**Check the environment before a training run.** For each task: does the reference fix pass, does the buggy code fail, can a plausible wrong patch pass? Arctic-SWE's curation: of 21,099 candidate tasks, 17,861 pass an execution-only check, and 7,500 are kept after a review by a language model.

![A sealed training container: history pruned to HEAD, egress denied, test runner withheld until grading; below, the per-task checklist and Arctic-SWE's curation funnel (21,099, 17,861, 7,500).](/assets/images/rl-primer-5-scaling-the-loop/sealed.png)

_The sealed container: no future history, no network, the test runner out of reach until grading; and the checks each task passes before training._

## Four numbers to watch (ours)

**Our checklist, not a measured result: four useful signs of an unbalanced overlapped run, each with a knob.**

- **Queue depth**, the finished groups waiting: if it grows, the samplers outrun the trainer and the data ages; move GPUs to the trainer or allow fewer extra samples (verl's `staleness_threshold`).
- **Version lag** of the trained groups: the cap bounds it; a shallower queue can lower it, and long episodes raise it.
- **Share of attempts accepted** by the cap and the filters: when drops past the cap make it fall, generated work is thrown away; raise the cap or balance the samplers, as Arctic-SWE's routing fix did.
- **Trainer idle time**: if it is high while the samplers are busy, generation is the bottleneck; move GPUs to the samplers. verl logs `trainer/idle_ratio` and `rollouter/idle_ratio` and suggests giving more GPUs to the side that is not idle ([`fully_async.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/fully_async.md), lines 237-256).

## Recap: the loop at scale

**Generate and score became episodes run in sandboxes and scored by tests. The samplers and the trainer got GPUs of their own and stopped taking turns, in one of three ways. Fully asynchronous training trains on stale data, which the ratio and the clip partly handle, against the sampler's own record, under a cap on age.**

Here is the loop at scale in its fully asynchronous form, to set beside [Part 1's loop](#the-map-six-stops-on-the-loop) at the top. The helpers are `lag`, `generate_forever` and `run_episode` from this post, and Part 1's `masked_mean` and `kl_to_reference`. On data from older weights the `kl` line is still a penalty on the rollout tokens, but no longer the KL estimate Part 1 described.

```python
cap = 4                                   # largest lag allowed
keep = lambda group: lag(group) <= cap    # older groups: dropped, wasted
prompts, answers = queue.take_groups(16, keep)  # waits for 16 that pass
mask = response_mask(answers)             # [P, 8, T] 1 = model's own token
scores = rewards(answers)                 # [P, 8] grading tests: 1 or 0
mean = scores.mean(dim=1, keepdim=True)   # [P, 1] one mean per prompt
std = scores.std(dim=1, keepdim=True)     # [P, 1] sample std: divides by 8 - 1
adv = ((scores - mean) / (std + 1e-6))[..., None]  # [P, 8, 1] same on all T
with no_grad():
    old_lp = answers.sampled_lp                    # sampler, at sampling time
    ref_lp = reference.log_prob(prompts, answers)  # [P, 8, T] frozen copy
for mini in split(prompts, answers, mask, adv, old_lp, ref_lp, parts=4):
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    ratio = exp(lp - mini.old_lp)                    # now / when written
    pg = -minimum(ratio * mini.adv, clip(ratio, 0.8, 1.2) * mini.adv)
    kl = kl_to_reference(lp, mini.ref_lp)            # per token
    loss = masked_mean(pg + beta * kl, mini.mask)    # beta = 0.001
    loss.backward(); optimizer.step(); optimizer.zero_grad()
actor.version += 1                        # one new version per batch
sampler.load_weights(actor)               # pushed while episodes run
```

| Change | Part 1's line | At scale | Who computes it, and when |
|---|---|---|---|
| [episodes in sandboxes](#the-environment-what-generate-and-score-become) | `sampler.generate` | `run_episode`: a fresh container per attempt | the sampler writes; the environment runs actions |
| [scored by the grading tests](#the-environment-what-generate-and-score-become) | `scorer` | `rewards(answers)` | the environment, after the submit |
| [finished groups from a queue](#fully-asynchronous-the-samplers-keep-working) | `answers = sampler.generate(...)` | `generate_forever`, `queue.take_groups(16, keep)` | the samplers in the background; the trainer when it needs a batch |
| [old log-probs recorded at sampling](#stale-data-what-the-ratio-and-the-clip-handle) | `old_lp = actor.log_prob(...)` | `old_lp = answers.sampled_lp` | the sampler, as it samples each token |
| [a version tag and a cap](#the-version-tag-and-the-cap) | none | `lag(group)`, `keep` | the sampler stamps; the trainer checks |
| [weights pushed while episodes run](#fully-asynchronous-the-samplers-keep-working) | `sampler.load_weights(actor)` after generation | the same line, while episodes run | the trainer, after each batch |

Unchanged: the advantage lines, the clipped term's form, the leash, the optimizer step. AReaL's [decoupled objective](#what-breaks-the-clips-centre-and-the-decoupled-objective) is one measured fix on top, not part of every system. Scaling changes where the data comes from and how old it may be; around it all sits the environment, whose reward has to hold up.

![Left, dimmed: Part 1's loop. Right: the loop at scale with a numbered badge on each changed line and the same numbers on the Part 1 lines they replace; a dashed card for AReaL's decoupled objective.](/assets/images/rl-primer-5-scaling-the-loop/recap-loop.png)

_The loop at scale beside Part 1's loop, each change numbered in both._

## Sources

- verl at [`3fdf2b54`](https://github.com/verl-project/verl/tree/3fdf2b548882a8aeccf0842c2150d9c9f1790a55): [`docs/advance/fully_async.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/fully_async.md) (the measured steps, the weight-sync times, the asynchronous runs and the staleness ablation), [`docs/advance/one_step_off.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/one_step_off.md), [`docs/advance/agent_loop.rst`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/agent_loop.rst), [`docs/advance/v1_async_trainer.md`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/docs/advance/v1_async_trainer.md), [`verl/trainer/ppo/ray_trainer.py`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/ppo/ray_trainer.py) (sleep, weight update, the old log-prob recompute), [`replica.py`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/workers/rollout/replica.py) (lines 49-62), [`_generated_ppo_trainer.yaml`](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/config/_generated_ppo_trainer.yaml)
- TRL at [`7d3c60af`](https://github.com/huggingface/trl/tree/7d3c60afefbf3f4599e96031ccdf6888457bf1f2): [`grpo_trainer.md`](https://github.com/huggingface/trl/blob/7d3c60afefbf3f4599e96031ccdf6888457bf1f2/docs/source/grpo_trainer.md), [`grpo_config.py`](https://github.com/huggingface/trl/blob/7d3c60afefbf3f4599e96031ccdf6888457bf1f2/trl/trainer/grpo_config.py) (lines 610-684), [`async_grpo_trainer.md`](https://github.com/huggingface/trl/blob/7d3c60afefbf3f4599e96031ccdf6888457bf1f2/docs/source/async_grpo_trainer.md) (queue, staleness, ratio)
- Tunix at [`d6adddfb`](https://github.com/google/tunix/tree/d6adddfb6efdbfa73632d01ff4cd8426c80d6a43): [`docs/performance.md`](https://github.com/google/tunix/blob/d6adddfb6efdbfa73632d01ff4cd8426c80d6a43/docs/performance.md), [`rl_learner.py`](https://github.com/google/tunix/blob/d6adddfb6efdbfa73632d01ff4cd8426c80d6a43/tunix/rl/rl_learner.py) (lines 154-167), [`peft_trainer.py`](https://github.com/google/tunix/blob/d6adddfb6efdbfa73632d01ff4cd8426c80d6a43/tunix/sft/peft_trainer.py) (lines 182-190); NeMo-RL [`single-controller.md`](https://github.com/NVIDIA-NeMo/RL/blob/bcb7c90e871ce520988ca31662a28b3f1932b757/docs/guides/single-controller.md) (lines 79, 113, 341-361) and [`grpo_math_1B.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/bcb7c90e871ce520988ca31662a28b3f1932b757/examples/configs/grpo_math_1B.yaml); OpenRLHF [`train_ppo_ray.py`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/cli/train_ppo_ray.py) (lines 224-294); slime [`arguments.py`](https://github.com/THUDM/slime/blob/e3b669fd1919b12e9c30749cbb11becfd6a271ce/slime/utils/arguments.py) (lines 71-76); AReaL [`cli_args.py`](https://github.com/inclusionAI/AReaL/blob/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc/areal/api/cli_args.py); SkyRL [`config.py`](https://github.com/NovaSky-AI/SkyRL/blob/7efa70ae576f9b01ac33d0937d956abd35ca73cd/skyrl/train/config/config.py) and [`fully_async.mdx`](https://github.com/NovaSky-AI/SkyRL/blob/7efa70ae576f9b01ac33d0937d956abd35ca73cd/docs/content/docs/tutorials/fully_async.mdx); prime-rl [`docs/algorithms.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/93a6e02ab962c6d5d42ea34a5112bf513c4f3cbb/docs/algorithms.md); torchforge [`qwen3_1_7b.yaml`](https://github.com/meta-pytorch/torchforge/blob/b32f06b6417a6d3e7ed50355036a1133e000d932/apps/grpo/qwen3_1_7b.yaml); TorchTitan [README](https://github.com/pytorch/torchtitan/blob/main/README.md) (main, read 2026-11-30)
- Gymnasium [`core.py`](https://github.com/Farama-Foundation/Gymnasium/blob/36698b07d82b2c7018952e4939cb6b1906957c3c/gymnasium/core.py) at `36698b07`; OpenEnv [README](https://github.com/openenv/OpenEnv/blob/aa392b106f941df99b3e47066426a6af285717c5/README.md) at `aa392b10`
- DeepSWE: the [blog](https://www.together.ai/blog/deepswe) (containers, Kubernetes); rLLM at [`6458960c`](https://github.com/rllm-org/rllm/tree/6458960c2478dc348c10b23e67f2789d7c1745d1), `examples/swe/train_deepswe_32b.sh` and `rllm/environments/swe/swe.py` (turn limit, attempts per task, timeouts, `rollout.mode`)
- R2E-Gym: [arXiv 2504.07164](https://arxiv.org/abs/2504.07164) (v1); the code at [`68092c5b`](https://github.com/R2E-Gym/R2E-Gym/tree/68092c5b1e5e23b2615f56978c8de22b15b070ce): `runtime/docker.py` (reset, lines 1076-1080; reward, lines 1031-1062); the dataset [R2E-Gym-Subset](https://huggingface.co/datasets/R2E-Gym/R2E-Gym-Subset), train split, row 2091
- Trinity-RFT: [arXiv 2505.17826](https://arxiv.org/abs/2505.17826) (v3), Table 2; Magistral: [arXiv 2506.10910](https://arxiv.org/abs/2506.10910) (v1), section 3; ASearcher: [arXiv 2508.07976](https://arxiv.org/abs/2508.07976) (v4), abstract
- AReaL: [arXiv 2505.24298](https://arxiv.org/abs/2505.24298) (v5), sections 4.1, 5.1, 5.2 (equation 5, Proposition 1), Tables 1 and 2; the code at [`9c83e31b`](https://github.com/inclusionAI/AReaL/tree/9c83e31bdbe0f051446f41fa96dd1bdb523d25fc), `areal/infra/staleness_manager.py` and `areal/utils/functional/functional.py` (`ppo_actor_loss_fn`)
- PipelineRL: [arXiv 2509.19128](https://arxiv.org/abs/2509.19128) (v2), sections 1, 4 and 5; the code at [`58d39345`](https://github.com/ServiceNow/PipelineRL/tree/58d393458625ad63ed539f2dcd072c85700c557f), `conf/base.yaml` and `pipelinerl/finetune_loop.py`
- CWM: [arXiv 2510.02387](https://arxiv.org/abs/2510.02387) (v1), sections 5.1, 6.2 and Appendix C
- Arctic-SWE: [arXiv 2610.24914](https://arxiv.org/abs/2610.24914) (v1), sections 2, 3.3 and 4.1, Appendices C.2, C.3, D and H, Table 8
- LlamaRL: [arXiv 2505.24034](https://arxiv.org/abs/2505.24034) (v2); Olmo 3: [arXiv 2512.13961](https://arxiv.org/abs/2512.13961) (v2); Asynchronous RLHF: [arXiv 2410.18252](https://arxiv.org/abs/2410.18252) (v3)
- Published runs: GLM-4.5 [arXiv 2508.06471](https://arxiv.org/abs/2508.06471) (v1), section 3.5; Kimi K2 [arXiv 2507.20534](https://arxiv.org/abs/2507.20534) (v2), sections 3.3.1 and 3.3.4; Seed1.5-Thinking [arXiv 2504.13914](https://arxiv.org/abs/2504.13914) (v3), sections 5.1-5.2; INTELLECT-3 [arXiv 2512.16144](https://arxiv.org/abs/2512.16144) (v1), section 2.1.2
- Straggler fixes, weight pushes, mismatches (read 2026-12-06): ROLL, slime, PipelineRL, SkyRL, torchforge, OpenRLHF and TRL at the commits linked inline; DORA [arXiv 2604.26256](https://arxiv.org/abs/2604.26256) (v2), section 1; Kimi k1.5 [arXiv 2501.12599](https://arxiv.org/abs/2501.12599) (v4), section 2.6.2; DeepSeek-V3.2 [arXiv 2512.02556](https://arxiv.org/abs/2512.02556) (v1), section 3.1; StreamRL [arXiv 2504.15930](https://arxiv.org/abs/2504.15930) (v1), section 2.2; HybridFlow [arXiv 2409.19256](https://arxiv.org/abs/2409.19256) (v2), section 2.3
- OpenAI, monitoring reasoning models: [arXiv 2503.11926](https://arxiv.org/abs/2503.11926) (v1); Anthropic, emergent misalignment from reward hacking: [arXiv 2511.18397](https://arxiv.org/abs/2511.18397) (v1)

The loop is our PyTorch-style sketch, built from Part 1's loop; each changed line follows the systems cited where it changes, and no one system does exactly what the sketch does. The scrapy task, its image, its tests and their recorded run time are real (R2E-Gym-Subset, row 2091); the eight attempts, their lengths and scores, the weights versions 196 to 200, the token probabilities and the three groups in the cap snippet are illustrative, written for this post. The numbers printed under the snippets (the step shares, the slot time used, the micro-batch loss divisor, the ratios and gradients, the lags, the plain and decoupled gradients) come from running them with PyTorch 2.11 on CPU. The streaming and one-step-off loops are sketches without output.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
  .content .table-wrapper > table { font-size: 0.88rem; }
  .content .table-wrapper > table td, .content .table-wrapper > table th { overflow-wrap: anywhere; }
  .content .table-wrapper > table code { white-space: normal; overflow-wrap: anywhere; }
</style>
