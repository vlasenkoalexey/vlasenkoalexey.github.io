---
title: "The RL Primer You'll Finally Understand, Part 4: Training an Agent with RL: ReTool and DeepSWE"
list_title: "The RL Primer, Part 4: Training an Agent with RL: ReTool and DeepSWE"
date: 2026-12-05 22:04:00 -0800
description: "What changes in the RL training loop when the model calls tools and the answer becomes a long episode: ReTool's one tool call, then DeepSWE, a coding agent trained with RL, followed through one real scrapy bug, seven tests and one number, line by line in PyTorch; and how to run both on verl."
categories: [Machine Learning, Reinforcement Learning]
tags: [rl-primer, pytorch, reinforcement-learning, agents, grpo, deepswe, retool, post-training]
math: true
image:
  path: /assets/images/rl-primer-4-training-an-agent-with-rl/hero.png
  alt: "The RL Primer You'll Finally Understand, Part 4: a scrapy bug, an environment where the sampler writes one episode of tool calls and replies with a mask under it, seven tests, a reward of 1, a group of eight and the actor syncing weights to the sampler."
---

> **The series**
> 1. [GRPO and DeepSeek-R1](/2026/12/rl-primer-1-grpo-deepseek-r1/)
> 2. [PPO, RLHF, DPO](/2026/12/rl-primer-2-ppo-rlhf-dpo/)
> 3. [GAE, from Games to Agents](/2026/12/rl-primer-3-from-games-to-agents/)
> 4. Training an Agent with RL: ReTool and DeepSWE (this post)
> 5. [Scaling the Loop](/2026/12/rl-primer-5-scaling-the-loop/)
> 6. [How a Reasoning Model Is Trained: DeepSeek-R1 and On-Policy Distillation](/2026/12/rl-primer-6-reasoning-model-end-to-end/)
> 
> Videos: [the RL Primer playlist](https://www.youtube.com/playlist?list=PLeIRgjzoRB9k). All parts: [posts tagged rl-primer](/tags/rl-primer/).
{: .prompt-info }

{% include embed/youtube.html id='vM8tuh6qAm4' %}

This post is about training an agent with reinforcement learning: a model that calls tools, runs code and tests, and works through a long episode before it gets a single score. Here is the kind of task it trains on. In scrapy, a Python library that handles web responses, a response whose content type is `application/json-amazonui-streaming` comes back as a plain `Response`, not as a `TextResponse`. The fix in the code is one line: add that type to a table of known types. The check is seven tests: one fails on the buggy code and must start passing, six already pass and must keep passing. The agent gets the issue text and a copy of the repository. It searches, reads files, edits them, runs commands, and decides when it is done. Then the seven tests run, and the whole episode gets one number: 1 if all seven pass, 0 if any one fails.

In Part 1's loop a model wrote one answer and a short function scored it, and [Part 3](/2026/12/rl-primer-3-from-games-to-agents/#many-turns-with-tools) only sketched answers with tool calls in them. What changes in the training loop when the answer becomes an episode? The loop of [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/) stays, and a few of its lines change, in three groups.

1. **Running an episode.** [An environment](#one-tool-call-and-the-environment) takes over generating and scoring; we meet it first with a single tool, in a model called ReTool. From the coding task on, the post follows **DeepSWE**, a coding agent trained with RL: an answer becomes [an episode of many turns](#an-episode-a-chain-of-turns), [under limits](#limits-turns-tokens-time), and [the reward comes from the task's tests](#the-reward-is-the-test-suite), all or nothing.
2. **Which tokens learn.** [Only the ones the model wrote](#whose-tokens-learn-the-mask-in-one-line).
3. **The update.** [Most groups of eight give no signal at first](#most-groups-of-eight-say-nothing-at-first), and [the advantage changes](#leave-one-out-and-no-division); DeepSWE's recipe adds a few changes for its long runs: [episodes that hit a limit are masked out](#episodes-that-hit-a-limit-are-masked-out), [the loss divides by one fixed number](#one-fixed-divisor-for-every-episode), and [the leash and the clip switch](#no-leash-a-higher-clip-one-update-per-batch).

Then [what the agent scored](#results-42-alone-59-with-a-picker), [how to run ReTool and DeepSWE on verl](#running-retool-and-deepswe-on-verl), a [recap](#recap-every-line-an-agent-changed), and an optional note on [later systems](#since-then). Formulas come first with their symbols named, then the code. The loop is a PyTorch-style sketch (ours); quoted code names its project, file and lines at a pinned commit, and the snippets with printed output were run.

## The map: what changes in the loop

**The loop stays. The environment replaces two of its lines, generate and score; then the mask, the advantage and the loss lines change. For agents whose tools reply in text, an environment that runs the tools and the mask are the necessary part; how the environment scores, and the rest, are choices of the recipe we follow.**

Here is the loop from Part 1, verbatim. It generates eight answers per prompt, scores them, turns the scores into advantages, takes a clipped update, and copies the new weights to the sampler:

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

`P` is the number of prompts, 8 the answers per prompt, `T` the tokens of an answer. The **sampler** writes the answers; the **actor** is the copy being trained, and the last line copies its new weights into the sampler ([the loop](/2026/12/rl-primer-1-grpo-deepseek-r1/#produce-get-judged-adjust-and-the-loop-in-four-lines)). The **advantage** `adv` is each answer's score minus the group's mean, divided by the group's spread ([the group baseline](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage), [the division](/2026/12/rl-primer-1-grpo-deepseek-r1/#that-is-grpo)). The **ratio** compares a token's probability now with the one recorded before the update, and the **clip** stops the push once the ratio leaves 0.8 to 1.2 in the direction the advantage pushes it ([the ratio and the clip](/2026/12/rl-primer-1-grpo-deepseek-r1/#several-updates-from-one-batch-the-ratio-and-the-clip)). The **reference** is a frozen copy of the starting model, and `kl` is the leash that keeps the actor near it ([the leash](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-leash-a-frozen-reference)). Three of Part 1's [switches](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-switches-one-line-each), one-line variants, come back here.

![The map card beside Part 1's loop: seven stops in three groups, running an episode, which tokens learn, the update, then what it scored.](/assets/images/rl-primer-4-training-an-agent-with-rl/map.png)

_The map. Running the tools (stop 1) and the mask (stop 4) are what agents with text-replying tools need; the rest are choices of the recipe this post follows (DeepSWE's)._

## One tool call, and the environment

**With a tool, generation pauses at each call, the tool runs, and its reply is pasted into the text before the model goes on. Everything the model acts on and everything that answers it is the environment; in the loop, one call to it replaces two lines, generate and score.**

The clearest example is ReTool, from a 2025 paper ([arXiv 2504.11536](https://arxiv.org/abs/2504.11536), version 2): a 32-billion-parameter model, started from Qwen2.5-32B-Instruct, that solves competition math and may write Python along the way. Take a problem shown in the paper's Figure 4, from the AIME 2025 test set (a test problem, not a training rollout):

> From an unlimited supply of 1-cent coins, 10-cent coins, and 25-cent coins, [...] Find the number of values of $$N$$ between $$1$$ and $$1000$$ inclusive for which the greedy algorithm succeeds.

(In the [full text](https://github.com/ReTool-RL/ReTool/blob/b76bcec4c56288fed5d18b9d51029dd1f0b82191/evaluation/dataset/AIME25.jsonl#L23), greedy succeeds for $$N$$ cents when no other collection of coins makes $$N$$ with fewer coins.) The model reasons in text, then writes code between two code tags (the figure elides parts of the code with `[...]`, and so do we):

```text
<code>
def test_specific_N(N_values):
   for N in N_values:
     greedy_result = greedy(N)
   [...]
test_results = test_specific_N(N_values_to_test)
print(test_results)
</code>
```

At the closing tag `</code>`, generation stops, and the code goes to a Python interpreter. Its output comes back between interpreter tags and is appended to the text. Here it is an error, because the code calls a function it never defined:

```text
<interpreter>Traceback (most recent call last):
...
NameError: name 'greedy' is not defined </interpreter>
```

The model reads it, writes "Oops, the functions need to be defined in the same scope. Let's correct that:", runs the corrected code, and later answers `<answer> \boxed{610} </answer>`, which matches the answer key. So a tool call is four steps: **pause, run, paste the reply, continue.** The paper describes its rollout the same way: "when a code termination trigger (</code>) is detected, the generation pause and the generated code c1 is parsed and send to code sandbox environment for execution".

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-4-training-an-agent-with-rl/retool-call-poster.png">
  <source src="/assets/images/rl-primer-4-training-an-agent-with-rl/retool-call.webm" type="video/webm">
  <source src="/assets/images/rl-primer-4-training-an-agent-with-rl/retool-call.mp4" type="video/mp4">
</video>

_ReTool's Figure 4 episode, call by call: blue blocks are the model's text, grey hatched blocks the interpreter's replies._

Everything the model acts on and everything that answers it is called, here, the **environment**: the task with its stored answer, the tools (for ReTool, one interpreter), and the reward. The sampler is not part of it: it is handed to the environment and still writes every token of the model's text, while the environment runs the tools between turns and computes the score at the end. In the loop, one call to the environment replaces generate and score:

```python
answers, scores, ends = env.run(sampler, prompts, n=8)  # answers = episodes
```

That one call does a lot. For every prompt in the batch it runs eight whole episodes; each episode goes on through as many tool calls as the model makes (pause, run, paste, continue), until it answers or hits a limit; then the call returns all the episodes, eight per prompt, with a score and an ending for each. This is the shape of DeepSWE's released code, rLLM: the trainer repeats every task of the batch `rollout.n` times and builds one environment and one agent per copy ([`agent_ppo_trainer.py`, lines 161-177](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/trainer/verl/agent_ppo_trainer.py#L161-L177)); the execution engine starts every episode at once and collects them as they finish ([`agent_execution_engine.py`, lines 481-526](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/engine/agent_execution_engine.py#L481-L526)); each episode is a loop of at most `max_steps` turns, one model reply and then `env.step(action)`, which runs the tool call ([lines 272-311](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/engine/agent_execution_engine.py#L272-L311)); and the step moves on to the update only when every episode has finished ([`agent_ppo_trainer.py`, lines 516-526](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/trainer/verl/agent_ppo_trainer.py#L516-L526)). rLLM itself returns no `ends`: it uses each episode's ending inside the engine, and our sketch makes that value explicit ([used later](#episodes-that-hit-a-limit-are-masked-out)).

The names `prompts` and `answers` stay so that only the lines that really change are marked: for an agent, a prompt is the task and an answer is a whole episode, the model's text and the tools' replies in order. The loop is our teaching sketch built on Part 1's GRPO; ReTool itself trained with PPO, the method of [Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/), and the paper does not state a group size.

![One prompt fans out to eight episodes of tool calls and replies, each ending in a score and an ending, one at a limit; below, the environment box, task plus tools plus reward, with the sampler outside it.](/assets/images/rl-primer-4-training-an-agent-with-rl/env-line.png)

_What one `env.run` call does: for each prompt, eight whole episodes, a score and an ending each (illustrative counts)._

## The sandbox, the mask, and plus or minus one

**ReTool's code runs in a sandbox, the interpreter's replies are read but not trained, and only the final answer earns a reward: +1 if it matches the stored answer, -1 otherwise, with nothing for code that runs.**

A **sandbox** is an isolated place, such as a container, where the model's code runs with limited access to anything else. In ReTool, "the sandbox pods function as workers in a pool, independently pulling tasks based on their current capacity"; the paper does not say what kind of sandbox, or its time and memory limits. How sandboxes are built and run at scale is the subject of Part 5.

**The mask.** The interpreter's reply stays in the context, so later tokens can read it. But the model did not write it, so, as [Part 3 showed](/2026/12/rl-primer-3-from-games-to-agents/#text-the-model-did-not-write), it gets no loss term. The paper: "We mask out the <interpreter></interpreter> feedback output from the loss computation." In the loop, the mask line changes meaning. It used to mark answer tokens against padding; now it marks the tokens the model wrote:

```python
mask = model_token_mask(answers)          # [P, 8, T] 1 = the model wrote it
```

ReTool's own training code is not released. Its framework, verl, builds this mask in its multi-turn tool loop by appending ones after each generation and zeros after each tool reply ([`tool_agent_loop.py`, lines 227 and 353](https://github.com/volcengine/verl/blob/53aed3eea159cdec3842f3281295e52417e77f68/verl/experimental/agent_loop/tool_agent_loop.py#L227), commit `53aed3ee`, October 2025; later code of that framework, not ReTool's):

```python
agent_data.response_mask += [1] * len(agent_data.response_ids)  # line 227
agent_data.response_mask += [0] * len(response_ids)             # line 353
```

**The reward.** With $$a$$ the stored answer and $$\hat{a}$$ the model's final boxed answer, ReTool's reward (the paper's equation 2) is

$$ R(a, \hat{a}) = \begin{cases} +1 & \text{if is\_equivalent}(a, \hat{a}) \\ -1 & \text{otherwise} \end{cases} $$

There is nothing for code that runs, or for calling the tool at all; the paper keeps the reward this simple "to alleviate reward hacking".

![The ReTool episode with the mask row 1 1 0 1 1 0 1 under it, 0 under the two interpreter replies; the reward card, +1 if the boxed answer matches, -1 otherwise, with no bonus for running code.](/assets/images/rl-primer-4-training-an-agent-with-rl/retool-mask-reward.png)

_The mask under the episode (replies are read, not trained) and ReTool's reward for the final answer only._

## Cold start, then RL

**ReTool does not start RL from scratch: it first imitates worked solutions that use the tool, and then RL takes over. With the tool, 400 RL steps reach 67% on AIME 2024; text-only RL on the same model reached 40% after more than a thousand.**

The first stage is called a **cold start**. Existing math solutions in plain text are rewritten so that long hand calculations become code, together with the interpreter's real output; traces whose final answer is wrong are thrown away, and Qwen2.5-32B-Instruct is fine-tuned on the rest for two epochs. Then RL, with PPO from Part 2, a KL coefficient of 0.0 (no leash) and a maximum length of 16,384 tokens; the paper does not state the group size.

The scores are pass@1: for each problem, the share of correct answers over 32 attempts, averaged over the problems. On AIME 2024, the paper's Table 1 gives 26.7% for the starting model, 40.9% after the cold start alone, and 67.0% after 400 RL steps with the interpreter. The same model with a text cold start and RL without the interpreter reached 40.0% after 1,080 steps (the cold starts differ, and a step with the tool costs more, so this is not a like-for-like cost comparison). During RL, the answers got about 40% shorter and by the end nearly 98% of them used code (Figure 3).

![A two-stage pipeline, cold start then RL with the interpreter, and AIME 2024 pass@1 bars from the paper's Table 1: 26.7, 40.9, 67.0, and text-only RL 40.0.](/assets/images/rl-primer-4-training-an-agent-with-rl/cold-start.png)

_ReTool's numbers (paper, Table 1 and Figure 3). On AIME 2025 the same table gives 49.3% for ReTool and 36.7% for text-only RL._

## One coding task: issue, repository, hidden tests

**A coding task is three things: an issue to fix, a repository in its own container, and a set of tests that are not in the agent's task message.**

From here on we follow **DeepSWE** (DeepSWE-Preview, July 2025; [blog](https://www.together.ai/blog/deepswe), [model card](https://huggingface.co/agentica-org/DeepSWE-Preview)), a coding agent. It starts from Qwen3-32B, a model that already reasons in a thinking mode; this run adds RL only, with no supervised fine-tuning stage first. How a model like Qwen3-32B is made is the subject of [Part 6](/2026/12/rl-primer-6-reasoning-model-end-to-end/).

It trains on about 4,500 tasks from **R2E-Gym** ([paper](https://arxiv.org/abs/2504.07164), [dataset](https://huggingface.co/datasets/R2E-Gym/R2E-Gym-Subset)), taken from 10 repositories; the blog: "we filtered out problems that are derived from the same repositories as SWE-Bench-Verified", the benchmark it is tested on, and "All problems map to individual Docker images." One of those tasks is our scrapy bug, row 2091 of R2E-Gym-Subset's training split.

**The issue.** After the instructions, the agent's task message holds the issue text, written by a model from the commit ("a backtranslation approach"), not by a person. Its title is "Incorrect Response Type for `'application/json-amazonui-streaming'` Content-Type", and its point is that such responses are interpreted "as a generic `Response` instead of a `TextResponse`".

**The repository**, still with the bug, sits inside its own container: the task's Docker image holds scrapy at the buggy commit. scrapy looks a content type up in a table called `CLASSES`; a type it does not find falls back to its family, `application/*`, which the table does not have either, so the lookup ends at a plain `Response`. The fix the commit made, the gold patch (its non-test part), is one added line in that table. The agent never sees this patch; it has to find the line.

```diff
diff --git a/scrapy/responsetypes.py b/scrapy/responsetypes.py
index 4880cc7b9..319656648 100644
--- a/scrapy/responsetypes.py
+++ b/scrapy/responsetypes.py
@@ -25,6 +25,7 @@ class ResponseTypes(object):
         'application/xml': 'scrapy.http.XmlResponse',
         'application/json': 'scrapy.http.TextResponse',
         'application/x-json': 'scrapy.http.TextResponse',
+        'application/json-amazonui-streaming': 'scrapy.http.TextResponse',
         'application/javascript': 'scrapy.http.TextResponse',
         'application/x-javascript': 'scrapy.http.TextResponse',
         'text/xml': 'scrapy.http.XmlResponse',
```

**The tests** are a separate copy, `r2e_tests/test_1.py`, class `ResponseTypesTest`, that the environment keeps and runs; the issue does not show them. When this post calls them "hidden", it means only that: they are not in the task message. On the buggy commit the row records "1 failed, 6 passed": `test_from_content_type`, which checks the class each of a list of content types maps to, fails, because the commit's test change added the new type, expected to map to `TextResponse`, to that list. On the fixed commit: "7 passed".

![Three cards: the issue the agent reads, the repository at the buggy commit in its container, and the seven tests, one failing and six passing; above, the lookup that falls back to a plain Response.](/assets/images/rl-primer-4-training-an-agent-with-rl/task.png)

_One task: the issue, the repository in its container, and the seven tests that are not in the task message._

## An episode: a chain of turns

**An episode is a chain of turns, and each turn is meant to have the same shape: the model thinks, calls one tool, and reads the reply. Only after the agent submits does the environment run the tests.**

The agent has four tools, defined in its system prompt ([rLLM `system_prompts.py`, lines 80-189](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/agents/system_prompts.py#L80-L189), commit `6458960c`; rLLM is the training code DeepSWE released, and the tools come from R2E-Gym): `file_editor` to view, create and edit files (`view`, `create`, `str_replace`, `insert`, `undo_edit`), `execute_bash` to run a shell command, `search` to search the repository, and `finish` to submit, which ends the episode. A call is plain text in the model's output: `<function=` and the tool's name, then one `<parameter=...>` tag per argument, then `</function>`; the system prompt says "Only call one function at a time", and the user prompt's workflow asks the agent to "Create a script ('reproduce_issue.py') to reproduce the error and execute it".

Here is an episode on our task, **written by us to show the shape; no training transcript of this task is published.** The tool names, the call syntax, the paths and the edit are real; the order and the replies are ours. Each turn is the model's call; the environment's reply follows it.

```text
turn 1  <function=search>
          <parameter=search_term>application/json</parameter>
        </function>
        reply: matches in scrapy/responsetypes.py
turn 2  <function=file_editor>
          <parameter=command>view</parameter>
          <parameter=path>/testbed/scrapy/responsetypes.py</parameter>
        </function>
        reply: the file, with the CLASSES table that maps content
               types to response classes
turn 3  <function=file_editor>
          <parameter=command>create</parameter>
          <parameter=path>/testbed/reproduce_issue.py</parameter>
          <parameter=file_text>from scrapy.responsetypes import responsetypes
cls = responsetypes.from_content_type(
    'application/json-amazonui-streaming;charset=UTF-8')
print(cls.__name__)
</parameter>
        </function>
        reply: file created
turn 4  <function=execute_bash>
          <parameter=cmd>python3 /testbed/reproduce_issue.py</parameter>
        </function>
        reply: Response
turn 5  <function=file_editor>
          <parameter=command>str_replace</parameter>
          <parameter=path>/testbed/scrapy/responsetypes.py</parameter>
          <parameter=old_str>'application/x-json': 'scrapy.http.TextResponse',
</parameter>
          <parameter=new_str>'application/x-json': 'scrapy.http.TextResponse',
        'application/json-amazonui-streaming': 'scrapy.http.TextResponse',
</parameter>
        </function>
        reply: file edited
turn 6  <function=execute_bash>
          <parameter=cmd>python3 /testbed/reproduce_issue.py</parameter>
        </function>
        reply: TextResponse
turn 7  <function=finish>
          <parameter=command>submit</parameter>
        </function>
```

The script prints `Response` before the edit and `TextResponse` after it. Seven turns make seven calls and six replies, because `finish` ends the episode and nothing replies to it (in rLLM, the finish call's tokens are added and the loop stops before any reply is, [`agent_execution_engine.py`, lines 382-398](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/engine/agent_execution_engine.py#L382-L398)). Nothing has been scored yet. Only after the submit does the environment run the tests.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-4-training-an-agent-with-rl/episode-poster.png">
  <source src="/assets/images/rl-primer-4-training-an-agent-with-rl/episode.webm" type="video/webm">
  <source src="/assets/images/rl-primer-4-training-an-agent-with-rl/episode.mp4" type="video/mp4">
</video>

_The illustrative episode: blue blocks are the model's calls, grey hatched blocks the replies; `finish` gets none, and the seven tests run only after it._

## Limits: turns, tokens, time

**Every episode runs under limits, and it can end without ever submitting: of the five ways an episode ends in DeepSWE's released code, only the submission is the model's decision.**

In the reported training run (its configuration in DeepSWE's public training logs, [W&B project](https://wandb.ai/mluo/deepswe), runs `deepswe-preview-part1` and `-part2`, and rLLM's [`swe.py`, lines 52-53](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/environments/swe/swe.py#L52-L53)), an episode has at most 50 turns and 32,768 tokens after a prompt of up to 4,096; a tool call may take 90 s, the whole episode 5,400 s (3,600 s in the second part of the run), and the final test run 300 s. The token budget counts both sides: rLLM adds `len(assistant_msg_tokens) + len(env_msg_tokens)` to the episode's length after every turn ([`agent_execution_engine.py`, lines 355-399](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/engine/agent_execution_engine.py#L355-L399)), so a long file view costs as much as the same number of tokens the model writes. An episode ends in one of five ways, each with its name in that code:

| How it ends | rLLM's name | Who decides |
|---|---|---|
| the model calls `finish` and submits | `ENV_DONE` | the model |
| the turn limit, 50 | `MAX_STEPS` | the environment |
| the token limit, 32,768 | `TRUNCATION` | the environment |
| the episode's clock has run out when it is checked after a tool call | `TIMEOUT` | the environment |
| the episode's clock runs out during a tool call | `ENV_TIMEOUT` | the environment |

The two clock endings come from the same loop ([lines 310-321 and 386-391](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/engine/agent_execution_engine.py#L310-L321)): each tool call's deadline is the time the episode has left, and if the call times out the ending is `ENV_TIMEOUT` and the loop stops; after a call returns, a check gives `TIMEOUT` if the time is up. Our reading of the code: since the model's generation has no deadline of its own, a clock that runs out almost always ends the episode as `ENV_TIMEOUT`. The reported run used an internal version of this code (its W&B config paths point to it), so this describes the released code.

Each training step runs 64 tasks, eight episodes each: "each RL iteration spawned 512 (BS=64, 8 passes) Docker containers in parallel." That is one container per episode, started from the task's image, so the eight episodes of a task cannot see each other's edits. In the sketch's terms it is one `env.run` call: 512 episodes in progress at the same time, and the call returns only when all of them have finished. How they are scheduled across machines is Part 5.

![Gauges for one episode's limits, turns, tokens and three clocks, and the five endings with rLLM's names: ENV_DONE is the model's; MAX_STEPS, TRUNCATION and TIMEOUT are masked out; ENV_TIMEOUT is not.](/assets/images/rl-primer-4-training-an-agent-with-rl/limits.png)

_The limits of one episode and its five endings; only one is the model's decision._

## The reward is the test suite

**A reward of 1 means every selected test reports exactly what it should; one failure, a missing result, or a test run over five minutes gives 0. There is no partial credit for six out of seven.**

After the agent submits, the environment runs the hidden tests against the edited repository, reads the status of each test, and compares it with a stored list, the row's `expected_output_json`, which for our task lists all seven tests as `"PASSED"`. `test_from_content_type` failed on the buggy commit, so the fix has to turn it; the other six passed before and must still pass, which catches a fix that breaks something else. With $$\text{parse}_i$$ the status of test $$i$$ read from the test output and $$\text{expected}_i$$ its status in the stored list,

$$ R = \begin{cases} 1 & \text{if the number of results equals the number expected, and } \text{parse}_i = \text{expected}_i \text{ for every test } i \\ 0 & \text{otherwise} \end{cases} $$

In R2E-Gym's reward function, `_calculate_reward_r2e` (lines 1031-1062 of `runtime/docker.py`, commit `68092c5b`), the lines that decide are these ([lines 1048-1062](https://github.com/R2E-Gym/R2E-Gym/blob/68092c5b1e5e23b2615f56978c8de22b15b070ce/src/r2egym/agenthub/runtime/docker.py#L1048-L1062), verbatim, dedented by eight spaces):

```python
if len(parse) != len(expected):
    reward = 0.0
else:
    # If ANY mismatch, reward = 0.0, else = 1.0
    match = True
    for k in parse.keys():
        if not k:
            continue
        if k not in expected:
            match = False
            break
        if parse[k] != expected[k]:
            match = False
            break
    reward = 1.0 if match else 0.0
```

`match` stays `True` only if every test name read from the output is in the stored list with the same status (an empty name is skipped). So six of seven passing gives 0, and so does a run where one test did not report at all. The blog adds the clock: "We assign no reward if the LLM's code fails on at least one test case or times out", with "our max time limit is 5 minutes". In our illustrative episode the edit turns the failing test, the six others stay green, and the score is 1. In the loop, only the comment of the environment's line changes:

```python
answers, scores, ends = env.run(sampler, prompts, n=8)  # 1 if all tests pass
```

![Test output against the stored list: six rows match and one demo row, test_from_body, FAILED, so 6 of 7 gives 0; right, the reward formula and R2E-Gym's lines.](/assets/images/rl-primer-4-training-an-agent-with-rl/reward-tests.png)

_The reward is the test suite. The failing row is a demo of a fix that breaks something else, not our episode._

## Whose tokens learn: the mask in one line

**Only the tokens the model wrote get loss terms. The environment's text stays in the context and is read, but has no loss term of its own; in DeepSWE's code that is one line, decided by the message's role.**

As the episode runs, the rollout code turns it into one token sequence: the model's turns and the tools' replies, in order. Beside it, it writes a mask, one value per token: 1 if the message's role is `assistant`, 0 otherwise. Tool replies come back under another role (`user`, in the chat format), so they get 0. The line, from rLLM ([`rllm/agents/utils.py`, lines 65-66](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/agents/utils.py#L56-L68)):

```python
mask_value = 1 if msg["role"] == "assistant" else 0
msg_mask = [mask_value] * len(msg_tokens)
```

The mask travels with the episode to the trainer, which uses it as the loss mask (DeepSWE's fork of verl swaps it in, [`dp_actor.py`, lines 387-388](https://github.com/agentica-project/verl/blob/777704aa64c5745c4ccb250ae8977469579ebfc0/verl/workers/actor/dp_actor.py#L387-L388)): every token's loss term is multiplied by it.

Why zero? The loss pushes each token it covers up or down, by the episode's advantage. A reply is a shell's output or a file's contents, which the model did not choose; pushing on it would train the model to predict the shell, not to act. The reply still shapes learning: in training, `actor.log_prob(prompts, answers)` reads the whole recorded episode in one forward pass, so each model token is scored given everything before it, tool replies included; the tools are not rerun.

Here is the line run on a toy episode (ours; words stand in for tokens, and the "loss term" is a stand-in, minus the episode's advantage, the value of `pg` at a ratio of 1). The advantage, 0.714, is the one a passing episode gets in [the group of eight below](#leave-one-out-and-no-division); any positive number shows the same pattern:

```python
import torch

# ours: a toy episode as chat messages; words stand in for tokens
messages = [
    {"role": "assistant", "content": "search application/json"},
    {"role": "user", "content": "scrapy/responsetypes.py"},           # reply
    {"role": "assistant", "content": "run reproduce_issue.py"},
    {"role": "user", "content": "Response"},                          # reply
    {"role": "assistant", "content": "finish submit"},
]
tokens, mask = [], []
for msg in messages:
    msg_tokens = msg["content"].split()                      # toy tokenizer
    mask_value = 1 if msg["role"] == "assistant" else 0      # the rLLM line
    tokens += msg_tokens
    mask += [mask_value] * len(msg_tokens)
mask = torch.tensor(mask)
for tok, m in zip(tokens, mask.tolist()):
    print(f"{m}  {tok}")
adv = 0.714                     # illustrative positive advantage, see below
pg = torch.full((len(tokens),), -adv)          # stand-in loss term per token
print("loss terms:", [round(v, 3) + 0.0 for v in (pg * mask).tolist()])
print(f"{int(mask.sum())} of {len(tokens)} tokens get a loss term")
```

```text
1  search
1  application/json
0  scrapy/responsetypes.py
1  run
1  reproduce_issue.py
0  Response
1  finish
1  submit
loss terms: [-0.714, -0.714, 0.0, -0.714, -0.714, 0.0, -0.714, -0.714]
6 of 8 tokens get a loss term
```

In our seven-turn episode, the text of all seven turns gets loss terms, and none of the six replies does. This is the code behind the line that [changed with ReTool](#the-sandbox-the-mask-and-plus-or-minus-one).

![The illustrative episode as one token row with its mask row, 1 under the model's tokens (role assistant) and 0 under the replies (role user), feeding the loop's loss line.](/assets/images/rl-primer-4-training-an-agent-with-rl/mask-loss.png)

_The mask goes into the loss: 1 on the model's tokens, 0 on the replies._

## Most groups of eight say nothing at first

**With all-or-nothing rewards, at the start of training about two groups in three carry no signal at all; later about half. Subtracting the group's own average cannot change that.**

Remember from [Part 1](/2026/12/rl-primer-1-grpo-deepseek-r1/#from-fine-tuning-to-the-advantage): when all eight answers to a prompt get the same score, every advantage is zero, and that group gives no push from the reward. (In the loop as it stands, the leash, `beta * kl`, still acts on its tokens; DeepSWE's recipe removes that term [later](#no-leash-a-higher-clip-one-update-per-batch), and then such a group adds nothing to the update.) With a reward of 1 only when every test passes, that is the common case.

DeepSWE's training logs are public ([W&B](https://wandb.ai/mluo/deepswe)). Each step runs 64 tasks and logs `batch/solve_none`, the tasks where all eight episodes scored 0, and `batch/solve_all`, the tasks where all eight scored 1 ([`agent_ppo_trainer.py`, lines 214-234](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/trainer/verl/agent_ppo_trainer.py#L214-L234)); every other group is mixed and carries signal. (A score of 0 includes episodes stopped by a limit, which are [not tested](#episodes-that-hit-a-limit-are-masked-out).) From the first part of the run (170 steps; the averages are ours):

| Steps | all 8 scored 0 | all 8 scored 1 | mixed (signal) | mean reward per episode |
|---|---|---|---|---|
| step 1 | 44 | 0 | 20 of 64 | 0.104 |
| mean over steps 161-170 | 27.1 | 5.6 | 31.3 | 0.317 |

The share of episodes that scored 1 rose from about one in ten to about one in three, but about half the groups stayed uniform (31.6 of 64 were mixed on average over all 170 steps). Arctic-SWE ([arXiv 2610.24914](https://arxiv.org/abs/2610.24914), Appendix D) saw the same on R2E-Gym tasks and explains it: "Rewards on R2E-Gym are close to deterministic per task." A task tends to be either within reach of the current model or not. Uniform groups still cost their containers and tokens; DeepSWE keeps them with advantage 0, while Arctic-SWE and CWM drop zero-advantage groups.

![64 tiles, one per task, each a row of eight chips, white for a score of 1 and grey for 0: about half mixed, the rest uniform.](/assets/images/rl-primer-4-training-an-agent-with-rl/groups.png)

_One training step as 64 groups of eight, from the logged means of steps 161-170; tile placement and chip order are illustrative._

A baseline computed from the group itself cannot change that, and neither can the variant that comes next: both only redistribute signal inside a mixed group.

## Leave one out, and no division

**For the mixed groups, DeepSWE compares each episode with the other seven, and does not divide by the spread: each episode's advantage is its score minus the average score of the other seven.**

With $$S_j$$ the score of episode $$j$$ in a group of eight (`scores`), the baseline of episode $$i$$, $$b_i$$ (`others`), is the mean of the other seven scores, and its advantage $$A_i$$ (`adv`) is its score minus that baseline:

$$ b_i = \frac{1}{7} \sum_{j \ne i} S_j \qquad A_i = S_i - b_i $$

In code, the sum of the other seven is the sum of all eight minus your own, $$\sum_{j \ne i} S_j = \sum_j S_j - S_i$$. In the loop, the three lines `mean`, `std` and `adv` become two:

```python
others = (scores.sum(1, keepdim=True) - scores) / 7  # mean of the other 7
adv = (scores - others)[..., None]        # [P, 8, 1] no std division
```

`scores.sum(1, keepdim=True)` is the sum over the group, and `- scores` takes your own score out. DeepSWE's code does the same per group ([`core_algos.py`, lines 189-227](https://github.com/agentica-project/verl/blob/777704aa64c5745c4ccb250ae8977469579ebfc0/verl/trainer/ppo/core_algos.py#L189-L227), in the DeepSWE fork of verl, commit `777704aa`; the run's config sets `algorithm.adv_estimator = loop`):

```python
loo_baseline = (total_score - score) / (group_size - 1)
scores[i] = score - loo_baseline
```

Say three of our eight episodes pass (an illustrative group, the same pattern as Part 1's). A passing episode gets $$1 - \tfrac{2}{7} = +0.714$$; a failing one $$0 - \tfrac{3}{7} = -0.429$$. Against Part 1's two versions (ours, run):

```python
scores = torch.tensor([[1., 0, 0, 1, 0, 0, 1, 0]])     # [P=1, 8]
others = (scores.sum(1, keepdim=True) - scores) / 7    # mean of the other 7
adv_loo = scores - others
mean = scores.mean(dim=1, keepdim=True)
std = scores.std(dim=1, keepdim=True)                  # divides by 8 - 1
adv_mean = scores - mean
adv_std = (scores - mean) / (std + 1e-6)
print("scores          ", scores[0].tolist())
print("others          ", [round(x, 3) for x in others[0].tolist()])
print("leave-one-out   ", [round(x, 3) for x in adv_loo[0].tolist()])
print("minus group mean", [round(x, 3) for x in adv_mean[0].tolist()])
print("mean, then / std", [round(x, 3) for x in adv_std[0].tolist()])
ratio = adv_loo / adv_mean
print("loo / mean-only ", [round(x, 3) for x in ratio[0].tolist()])
```

```text
scores           [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
others           [0.286, 0.429, 0.429, 0.286, 0.429, 0.429, 0.286, 0.429]
leave-one-out    [0.714, -0.429, -0.429, 0.714, -0.429, -0.429, 0.714, -0.429]
minus group mean [0.625, -0.375, -0.375, 0.625, -0.375, -0.375, 0.625, -0.375]
mean, then / std [1.208, -0.725, -0.725, 1.208, -0.725, -0.725, 1.208, -0.725]
loo / mean-only  [1.143, 1.143, 1.143, 1.143, 1.143, 1.143, 1.143, 1.143]
```

Part 1's group mean gave +0.625 and -0.375: the same signs and proportions, and every leave-one-out value is 8/7 = 1.143 times the old one (with binary scores and $$k$$ passes, a pass gets $$1 - \tfrac{k-1}{7}$$ and a fail $$-\tfrac{k}{7}$$, both $$\tfrac{8}{7}$$ times the group-mean values; ours). So leaving one out, on its own, rescales every advantage by the same 8/7. What it buys is that an episode's own score is not inside its own baseline; the blog says it "reduces variance for policy gradient without introducing bias", and for a fixed group of eight the practical difference from Part 1's group mean is that 8/7 scale.

**No division by the standard deviation** is the part that changes how groups are weighted against each other. Part 1's standard loop divided by the spread, which gave +1.21 / -0.72 here, and [Part 1's switches](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-switches-one-line-each) showed that the division gives a rare success on a hard prompt about twice the push. DeepSWE drops it, following Dr. GRPO ([arXiv 2503.20783](https://arxiv.org/abs/2503.20783)): "Removing reward standard deviation removes difficulty bias in GRPO's loss". The training code computes the advantage after all eight episodes of a task are scored, copies it onto every token of the episode (`[..., None]`), and the mask then zeroes it on the replies. So all the model's tokens in an episode share one advantage: the update does not know which action made the tests pass, and only many episodes, averaged, separate useful actions from incidental ones.

![A group of eight with scores 1 0 0 1 0 0 1 0 and advantage bars, +5/7 for passes and -3/7 for failures, each 8/7 times Part 1's +5/8 and -3/8.](/assets/images/rl-primer-4-training-an-agent-with-rl/leave-one-out.png)

_Leave-one-out advantages for an illustrative group with three passes._

## Episodes that hit a limit are masked out

**In DeepSWE's recipe, an episode that ends by hitting a limit is meant to be masked out: its tests are skipped, and none of its tokens gets a loss term, so that only an explicit submission can be rewarded. In the released code one ending slips through: a tool call cut off by the episode's clock.**

Why? Picture our agent adding the right line at turn five, never submitting, and wandering until the turn limit, editing other files. If the tests ran on whatever it left behind, they might pass, and all fifty of its turns, the aimless ones too, could be reinforced (whenever that episode's advantage is positive). The blog describes exactly this: "LLM agents may stumble upon correct patches and pass all tests without knowing", and reinforcing them leads "to collapse when such behaviors accumulate."

So an episode stopped by the turn limit, the token limit or the clock check after a tool call gets its whole mask set to zero, and its tests are not run. In rLLM ([`agent_execution_engine.py`, lines 403-415](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/engine/agent_execution_engine.py#L403-L415); the run's config has `agent.overlong_filter = True`), for an episode whose ending is `TRUNCATION`, `MAX_STEPS` or `TIMEOUT`:

```python
response_masks = [0] * len(response_masks)
```

and the test run is guarded by

```python
if hasattr(env, "compute_final_reward") and not masked_out:
```

**The gap.** `ENV_TIMEOUT`, the clock running out during a tool call, is not in that list, so such an episode keeps its mask and its tests run on whatever it left behind; by our reading of [the limits](#limits-turns-tokens-time), that is how a clock that runs out almost always ends an episode. So in the released code the blog's "reward is only assigned when an LLM agent deliberately submits" holds for the turn and token limits and only partly for the clock. A masked-out episode's score stays 0 (the SWE environment returns 0 at every step, and only the skipped test run could change that), and by our reading this 0 still counts in the other seven's baselines.

The blog calls this **compact filtering**, an extension of a rule from DAPO ([arXiv 2503.14476](https://arxiv.org/abs/2503.14476)) for answers cut off at the length limit; DeepSWE adds the turn limit and the clock. In the loop, it is one new line:

```python
mask[hit_limit(ends)] = 0                 # hit a limit: whole episode off
```

An episode's tokens do not say why it stopped, so `hit_limit` reads `ends`, the `[P, 8]` array of endings that `env.run` returns: it is true for `TRUNCATION`, `MAX_STEPS` and `TIMEOUT` (not `ENV_TIMEOUT`, matching the code), and indexing the `[P, 8, T]` mask with it zeroes every token of those episodes. rLLM does the same inside the rollout code; the sketch pulls the rule out so that it is visible in the loop. The cost is the compute those episodes used: in the first part of the run, about one episode in six ended at the token cap (0.16, the mean over steps, ours, of the logged per-step metric `response_length/clip_ratio`, [W&B](https://wandb.ai/mluo/deepswe)).

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/rl-primer-4-training-an-agent-with-rl/limit-hit-poster.png">
  <source src="/assets/images/rl-primer-4-training-an-agent-with-rl/limit-hit.webm" type="video/webm">
  <source src="/assets/images/rl-primer-4-training-an-agent-with-rl/limit-hit.mp4" type="video/mp4">
</video>

_An illustrative episode (ours) that fixes the bug at turn 5 and wanders to the turn limit: under the rule its tests are not run and its whole mask is 0. The muted row under the code is `ENV_TIMEOUT`, which the rule does not mask._

## One fixed divisor for every episode

**DeepSWE sums each episode's token losses and divides by one fixed number, the token limit, so the weight a token gets in the loss does not depend on how long its episode is.**

Part 1's loss, `masked_mean`, averaged over all real tokens in the mini-batch: one weight for every token, $$1/(\text{real tokens in the batch})$$, but a weight that changes with how many tokens the batch holds. Part 1 also showed [averaging within each answer first](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-switches-one-line-each), as the original GRPO paper did, and its flaw, argued by Dr. GRPO: in a long wrong answer each token gets a smaller share of the penalty, so long wrong answers are punished less per token, and they can keep growing.

DeepSWE's choice: for each episode, add up its masked token losses and divide by the token limit, the same for every episode and every batch; then average over the episodes. With $$N$$ the episodes in the batch, all of them (an episode with advantage 0 or one masked out for hitting a limit adds 0 to the sum but still counts in $$N$$), $$m_{i,t}$$ the final loss mask (`mask`: 1 if the model wrote token $$t$$ of episode $$i$$ and episode $$i$$ was not masked out, else 0), $$\ell_{i,t}$$ one token's loss term (`pg + beta * kl` at this point; the KL part goes in the next section) and $$T_{\max} = 32{,}768$$ the token limit (`t_max`):

$$ L = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{T_{\max}} \sum_{t} m_{i,t} \, \ell_{i,t} $$

In code, $$\sum_t m \, \ell$$ is `(x * mask).sum(-1)`, $$/\,T_{\max}$$ is `/ t_max`, and $$\frac{1}{N} \sum_i$$ is `.mean()`. The loop's helper `masked_mean` is replaced:

```python
for mini in split(prompts, answers, mask, adv, old_lp, ref_lp, parts=4):
    ...
    loss = sum_over_const(pg + beta * kl, mini.mask)  # beta = 0.001

def sum_over_const(x, mask, t_max=32768):  # per episode: sum / fixed size
    return ((x * mask).sum(-1) / t_max).mean()  # then mean over episodes
```

DeepSWE's run sets `loss_agg_mode = seq-mean-token-sum`, which in its verl fork is ([`core_algos.py`, lines 432-451](https://github.com/agentica-project/verl/blob/777704aa64c5745c4ccb250ae8977469579ebfc0/verl/trainer/ppo/core_algos.py#L432-L451); re-wrapped to fit: the `# token-sum` comment stands at the end of its line in the source):

```python
response_length = loss_mat.shape[-1]
# token-sum
seq_losses = torch.sum(loss_mat * loss_mask, dim=-1) / response_length
loss = torch.mean(seq_losses)  # seq-mean
```

rLLM pads every episode and its mask to the full response length, 32,768 ([`agent_ppo_trainer.py`, lines 634-638](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/trainer/verl/agent_ppo_trainer.py#L634-L638)), so `response_length` is that constant. The weight each aggregation gives one real token, measured with autograd on a short episode (600 tokens) and a long one (24,000 tokens) in a batch of two (ours, run):

```python
t_max = 32768
lengths = [600, 24000]                       # a short and a long episode
mask = torch.zeros(2, t_max)                 # padded to the token limit
for i, n in enumerate(lengths):
    mask[i, :n] = 1

def masked_mean(x, mask):                    # Part 1: over the whole batch
    return (x * mask).sum() / mask.sum()

def per_episode_mean(x, mask):               # original GRPO: per answer first
    return ((x * mask).sum(-1) / mask.sum(-1)).mean()

def sum_over_const(x, mask, t_max=32768):    # DeepSWE: sum / fixed size
    return ((x * mask).sum(-1) / t_max).mean()

for agg in (masked_mean, per_episode_mean, sum_over_const):
    x = torch.ones(2, t_max, requires_grad=True)     # one loss term per token
    agg(x, mask).backward()
    w = x.grad[:, 0]                         # the weight on one real token
    print(f"{agg.__name__:16s} short 1/{1 / w[0]:,.0f}  "
          f"long 1/{1 / w[1]:,.0f}")
```

```text
masked_mean      short 1/24,600  long 1/24,600
per_episode_mean short 1/1,200  long 1/48,000
sum_over_const   short 1/65,536  long 1/65,536
```

The factor 2 is the mean over the two episodes. Averaged per episode, a token of the short episode weighs 40 times as much as a token of the long one. Part 1's batch mean gives both 1/24,600, but that number moves with whatever else is in the batch. The fixed divisor gives every token 1/(2 x 32,768), in every batch; a token's advantage and probability still decide how hard it is pushed. The blog: "Dividing surrogate loss by max context length removes length bias present in GRPO, which increases the length of incorrect responses."

![A short and a long wrong episode, every token labelled 1/32,768, with the formula, its legend and the changed loss line.](/assets/images/rl-primer-4-training-an-agent-with-rl/fixed-divisor.png)

_One fixed divisor: every model token, short episode or long, gets the same weight._

## No leash, a higher clip, one update per batch

**The last changes are switches from Part 1's list: no leash and so no reference model, and a higher top for the clip. With one optimizer update per batch, every ratio should stay at 1 up to numerical noise, so the higher clip should almost never bind (our reading of the run's settings); the logs agree: in the first part of the run the clip acted on about 2 tokens in 10,000.**

**No leash.** The run sets `use_kl_loss = False`: no KL term, and so no reference model ([Part 1's leash](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-leash-a-frozen-reference) goes). The blog's reason, from DAPO: "Eliminating KL loss prevents the LLM from being constrained to the trust region of the original SFT model." ReTool's KL coefficient was 0.0 as well.

**A higher clip.** `clip_ratio_high = 0.28`: the top of the band goes from 1.2 to 1.28, DAPO's clip-higher, one of [Part 1's switches](/2026/12/rl-primer-1-grpo-deepseek-r1/#the-switches-one-line-each). The blog: it "encourages exploration and stabilizes entropy".

**One update per batch.** But in the reported run each batch of 512 episodes feeds exactly one optimizer update: `ppo_mini_batch_size = 64 = train_batch_size` and `ppo_epochs = 1`, where both sizes count tasks and the worker multiplies the mini-batch size by the eight episodes per task ([`fsdp_workers.py`, line 162](https://github.com/agentica-project/verl/blob/777704aa64c5745c4ccb250ae8977469579ebfc0/verl/workers/fsdp_workers.py#L162), in the DeepSWE fork of verl). The old log-probabilities are computed by the actor itself just before the update ([`agent_ppo_trainer.py`, lines 311-313](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/trainer/verl/agent_ppo_trainer.py#L311-L313)). With $$\pi_\theta$$ the actor's probability for a token now and $$\pi_{\text{old}}$$ the recorded one (`old_lp`), the ratio $$\rho_t$$ (`ratio`) is

$$ \rho_t = \exp\big(\log \pi_\theta(y_t) - \log \pi_{\text{old}}(y_t)\big) = \exp(0) = 1 $$

because the weights have not moved between the two computations. So the clip, which only acts outside 0.8 to 1.28, should be idle. The logged share of tokens whose clipped term was used, `actor/pg_clipfrac` ([W&B](https://wandb.ai/mluo/deepswe)), averages over the logged steps (ours) 0.00024 in the first part of the run and 0.00076 in the second: nearly idle, not exactly. The logs do not say why; one possible cause is that the two log-probabilities come from separate forward passes. Learning is not idle: as [Part 1 showed](/2026/12/rl-primer-1-grpo-deepseek-r1/#several-updates-from-one-batch-the-ratio-and-the-clip), the gradient of the ratio is the ratio times the gradient of the log-probability,

$$ \nabla_\theta \rho_t = \rho_t \, \nabla_\theta \log \pi_\theta(y_t) = \nabla_\theta \log \pi_\theta(y_t) \quad \text{at } \rho_t = 1 $$

so the update is the plain policy gradient (our reading of the run's configuration), and clip-higher would matter much more if a batch fed several updates.

**No entropy bonus** either, as in Part 1's loop. In the loop, `ref_lp` and `kl` go, the split becomes `parts=1`, and three lines inside the update change:

```python
for mini in split(prompts, answers, mask, adv, old_lp, parts=1):
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    ratio = exp(lp - mini.old_lp)                    # 1.0: one update only
    pg = -minimum(ratio * mini.adv, clip(ratio, 0.8, 1.28) * mini.adv)
    loss = sum_over_const(pg, mini.mask)             # no KL term
```

Two copies of the model remain: the **sampler**, which writes the model's side of every episode, and the **actor**, the only one trained; the sampler receives the actor's weights at the sync.

![The sampler and the actor, no reference; the clip band with every ratio at 1.0 and the top at 1.28, the clip almost idle; one step: 512 episodes, old log-probs from the actor, one update, sync.](/assets/images/rl-primer-4-training-an-agent-with-rl/clip-idle.png)

_One update per batch: every ratio sits at 1.0, inside the band, so moving its top to 1.28 changes almost nothing here._

## Results: 42 alone, 59 with a picker

**About 42% is what the agent solves with one attempt; 59% needs sixteen attempts and a picker, and there is an open question about the picker's training data.**

All results are on SWE-bench Verified: real issues from repositories excluded from this RL run, evaluated with up to 100 turns and a 64k context, more than in training. The model card and blog report:

| Measure | Definition | Result |
|---|---|---|
| pass@1 | one attempt per issue; the fraction of issues solved, averaged over 16 runs | 42.2% |
| pass@16 | an issue counts if any of its 16 attempts passes: the most any picker of those 16 could reach | 71.0% |
| hybrid Best@16 | a picker chooses one of the 16, and only the chosen patch counts | 59% |

The picker combines two judges (blog, section 3): a verifier model, a LoRA on Qwen3-14B "trained for 2 epochs over correct/incorrect patches", and tests written by another model and run against each patch; the blog does not spell out how the two are combined.

**One open question.** The verifier's model card names its training data, `r2e-edits/deepswe-swebv-eval-n16-verifier-v1`: DeepSWE attempts on SWE-bench Verified, the same benchmark, labelled pass or fail. The blog names attempts on the training tasks: "Generated R2E-Gym trajectories for SFT+verifier training". Neither says its data was the only data, so which data trained the picker behind 59% is unclear; read that number with this caveat. This post also has no score for the starting Qwen3-32B under the same evaluation, so it does not say how much of the 42.2% RL added. The training length is unclear too: the model card says "With just 200 steps of RL training", while the public logs show 253 steps in two parts (170 on 32 GPUs, then 83 on 64 GPUs from the step-170 checkpoint), and the released checkpoint is not named.

![SWE-bench Verified: one attempt, 42.2%; picked, 59%; right, many attempts go to a picker of two judges, which picks one patch for the official tests.](/assets/images/rl-primer-4-training-an-agent-with-rl/results.png)

_DeepSWE on SWE-bench Verified (model card and blog): the agent's own score is the single-attempt one; the picked score is a selection._

## Running ReTool and DeepSWE on verl

**Both projects trained with verl, an open-source RL framework, and both can be run on it: verl does the update, and the agent side comes from verl's ReTool recipe or from rLLM. On stock verl, this post's trainer choices are config keys; the coding environment and compact filtering are not part of it.**

### ReTool: verl's reproduction recipe

ReTool's own repository ([ReTool-RL/ReTool at `b76bcec4`](https://github.com/ReTool-RL/ReTool/tree/b76bcec4c56288fed5d18b9d51029dd1f0b82191)) releases the model weights, the evaluation code and the cold-start data, but no training code; its README points to verl's recipe instead. That recipe is [`verl-recipe/retool` at `385df518`](https://github.com/verl-project/verl-recipe/tree/385df518835f5f68d33964cf06cba86646d18f74/retool), and it pins verl 0.6.1 ([`REQUIRED_VERL.txt`](https://github.com/verl-project/verl-recipe/blob/385df518835f5f68d33964cf06cba86646d18f74/retool/REQUIRED_VERL.txt)). It has the paper's two stages:

1. **Fine-tuning.** [`run_qwen2-32b_sft.sh`](https://github.com/verl-project/verl-recipe/blob/385df518835f5f68d33964cf06cba86646d18f74/retool/run_qwen2-32b_sft.sh) trains Qwen2.5-32B-Instruct with verl's `fsdp_sft_trainer` on the authors' cold-start data, [ReTool-SFT](https://huggingface.co/datasets/JoeYing/ReTool-SFT), for 6 epochs; the paper used 2.
2. **RL** from that checkpoint, on DAPO-Math-17k: [`run_qwen2-32b_ppo.sh`](https://github.com/verl-project/verl-recipe/blob/385df518835f5f68d33964cf06cba86646d18f74/retool/run_qwen2-32b_ppo.sh) runs PPO with a critic, as the paper did; [`run_qwen2-32b_dapo.sh`](https://github.com/verl-project/verl-recipe/blob/385df518835f5f68d33964cf06cba86646d18f74/retool/run_qwen2-32b_dapo.sh) runs GRPO with 16 episodes per prompt.

The tool loop is verl's own: every dataset row sets `"agent_name": "tool_agent"` ([`retool_dataset_utils.py`, lines 29 and 37](https://github.com/verl-project/verl-recipe/blob/385df518835f5f68d33964cf06cba86646d18f74/retool/retool_dataset_utils.py#L29-L37)), so verl runs each episode with `ToolAgentLoop` ([`tool_agent_loop.py`, line 80](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/experimental/agent_loop/tool_agent_loop.py#L80), verl 0.6.1), which also writes [the mask](#whose-tokens-learn-the-mask-in-one-line). The sandbox is a service: the one tool, `code_interpreter`, is a subclass of verl's `SandboxFusionTool` that sends each piece of code to a SandboxFusion server ([`sandbox_fusion_tool_config.yaml`](https://github.com/verl-project/verl-recipe/blob/385df518835f5f68d33964cf06cba86646d18f74/retool/sandbox_fusion_tool_config.yaml): `sandbox_fusion_url: "http://localhost:8080/run_code"`). These lines of the PPO script turn on the tool loop and set the switches this post discussed (an excerpt; the variables at the top are passed to `verl.trainer.main_ppo` as the matching keys further down):

```bash
adv_estimator=gae
use_kl_in_reward=False
use_kl_loss=False
clip_ratio_low=0.2
clip_ratio_high=0.28
max_turns=8
max_response_length=16384
tool_config_path=recipe/retool/sandbox_fusion_tool_config.yaml
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
```

The reward also differs from [the paper's](#the-sandbox-the-mask-and-plus-or-minus-one): a wrong answer that used the tool loses less. From [`retool.py`, lines 69-77](https://github.com/verl-project/verl-recipe/blob/385df518835f5f68d33964cf06cba86646d18f74/retool/retool.py#L69-L77) (the signature and one call re-wrapped to fit):

```python
def compute_score(data_source, solution_str, ground_truth, extra_info,
                  **kwargs):
    # use \\boxed{...} answer
    result = math_dapo.compute_score(solution_str, ground_truth,
                                     strict_box_verify=True)

    # encourage model to call tools
    num_turns = extra_info["num_turns"]
    if result["score"] < 0:
        tool_call_reward = (num_turns - 2) / 2 * 0.1
        result["score"] = min(-0.6, result["score"] + tool_call_reward)
```

`math_dapo.compute_score` gives 1.0 for a correct boxed answer and -1.0 otherwise ([line 265](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/utils/reward_score/math_dapo.py#L265)), and `num_turns` counts the prompt, every model turn and every tool reply ([`tool_agent_loop.py`, line 177](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/experimental/agent_loop/tool_agent_loop.py#L177)), so each tool call adds 0.1 to a wrong answer's -1, up to -0.6.

To launch it: copy the recipe into a verl 0.6.1 checkout as `recipe/retool` (the collection's `install_verl.sh --recipe retool` does this), download the datasets and the model under `$DATA_ROOT` and `$HDFS_ROOT`, start a SandboxFusion server at the configured URL, then run `bash recipe/retool/run_qwen2-32b_sft.sh` and, from its checkpoint, `bash recipe/retool/run_qwen2-32b_ppo.sh`. The recipe's README reports, on AIME 2025 (mean over 30 samples per problem), 0.24 after fine-tuning, 0.55 after 250 PPO steps and 0.6 after 150 GRPO steps: the recipe's own numbers with its own evaluation, not the paper's.

### DeepSWE: rLLM, then verl

DeepSWE's release is [rLLM at `6458960c`](https://github.com/rllm-org/rllm/tree/6458960c2478dc348c10b23e67f2789d7c1745d1), and it splits the work in two. rLLM is the agent side: one R2E-Gym container per episode, [the four tools](#an-episode-a-chain-of-turns), the [limits](#limits-turns-tokens-time), the mask, compact filtering, and the `env.run` loop itself. The trainer is a fork of verl, pinned as a git submodule at [`777704aa`](https://github.com/agentica-project/verl/tree/777704aa64c5745c4ccb250ae8977469579ebfc0). Today's rLLM, at [`4092c983`](https://github.com/rllm-org/rllm/tree/4092c98335ca4c18175b534cd4e3a5565f06f556), offers stock verl as one of its trainer backends, a `verl` extra that pins `verl==0.8.0` ([`pyproject.toml`, lines 77-97](https://github.com/rllm-org/rllm/blob/4092c98335ca4c18175b534cd4e3a5565f06f556/pyproject.toml#L77-L97)), with compact filtering as an rLLM setting, `rllm.compact_filtering.enable` ([`base.yaml`, lines 111-119](https://github.com/rllm-org/rllm/blob/4092c98335ca4c18175b534cd4e3a5565f06f556/rllm/trainer/config/rllm/base.yaml#L111-L119)). That is a current integration, not the original release unchanged; rLLM's own SWE example, `examples/harbor_swe`, uses its `tinker` backend.

On stock verl ([`3fdf2b54`](https://github.com/verl-project/verl/tree/3fdf2b548882a8aeccf0842c2150d9c9f1790a55)), DeepSWE's trainer settings are config keys. `actor` below is short for `actor_rollout_ref.actor`:

| DeepSWE's setting | Stock verl key | Explained in |
|---|---|---|
| 8 episodes per task | `actor_rollout_ref.rollout.n=8` | [the environment](#one-tool-call-and-the-environment) |
| score minus the mean of the other seven, no division by the std | `algorithm.adv_estimator=rloo` ([`core_algos.py`, lines 587-638](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/ppo/core_algos.py#L587-L638)) | [leave one out](#leave-one-out-and-no-division) |
| sum each episode's token losses, divide by 32,768 | `actor.loss_agg_mode=seq-mean-token-sum-norm` and `actor.loss_scale_factor=32768` ([`core_algos.py`, lines 1181-1193](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/ppo/core_algos.py#L1181-L1193); [`actor.yaml`, lines 85-90](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/config/actor/actor.yaml#L85-L90)) | [a fixed divisor](#one-fixed-divisor-for-every-episode) |
| clip top 1.28 | `actor.clip_ratio_high=0.28` ([`actor.yaml`, line 42](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/config/actor/actor.yaml#L42)) | [no leash, a higher clip](#no-leash-a-higher-clip-one-update-per-batch) |
| no KL term, no reference model | `actor.use_kl_loss=False` and `algorithm.use_kl_in_reward=False` ([`utils.py`, lines 75-79](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/ppo/utils.py#L75-L79)) | [no leash](#no-leash-a-higher-clip-one-update-per-batch) |
| one update per batch | `actor.ppo_mini_batch_size` equal to `data.train_batch_size`, `actor.ppo_epochs=1` ([`ray_trainer.py`, lines 1352-1354](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/ppo/ray_trainer.py#L1352-L1354)) | [one update per batch](#no-leash-a-higher-clip-one-update-per-batch) |
| no entropy bonus | `actor.entropy_coeff=0`, the default ([`actor.yaml`, line 93](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/config/actor/actor.yaml#L93)) | [no leash](#no-leash-a-higher-clip-one-update-per-batch) |
| the mask | written by verl's agent loop: 1 for generated tokens, 0 for tool replies ([`agent_loop.py`, lines 608-616](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/experimental/agent_loop/agent_loop.py#L608-L616)) | [whose tokens learn](#whose-tokens-learn-the-mask-in-one-line) |
| compact filtering | none in stock verl; rLLM's `rllm.compact_filtering.enable=true` | [limit hits masked out](#episodes-that-hit-a-limit-are-masked-out) |

Two checks behind the table. `rloo` computes `scores[i] * n / (n - 1) - mean * n / (n - 1)`, which for eight episodes is the score minus the mean of the other seven, with no std. `seq-mean-token-sum-norm` divides by the length of the padded response unless `loss_scale_factor` is set, so set it to the token limit to get DeepSWE's constant; masked-out episodes stay in the count, as in DeepSWE ([`ray_trainer.py`, lines 1352-1362](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/ppo/ray_trainer.py#L1352-L1362), where `ppo_mini_batch_size` is also multiplied by `rollout.n`, since it counts prompts).

What stock verl does not have is the coding environment: its agent loop folder holds a single-turn loop and a generic tool loop ([`agent_loop/`](https://github.com/verl-project/verl/tree/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/experimental/agent_loop)), the tool loop simply stops at the length or turn limit ([`tool_agent_loop.py`, lines 288-295](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/experimental/agent_loop/tool_agent_loop.py#L288-L295)), and nothing masks an episode that hit a limit. That part comes from rLLM or another agent library, or you write it yourself, possibly wrapped in a standard environment interface such as OpenEnv (see the section on the environment in [Part 5](/2026/12/rl-primer-5-scaling-the-loop/)) and connected to verl's agent loop. verl's recipe collection also has a DeepSWE-style recipe for TPUs, [`deepswe_tpu`](https://github.com/verl-project/verl-recipe/tree/385df518835f5f68d33964cf06cba86646d18f74/deepswe_tpu), which plugs uni-agent's R2E-Gym sandboxes into verl, with a different model and different defaults (`grpo_loo`, `token-mean`, and its `mask_unfinished_episode` option off).

In stock verl, the job of `env.run` is done by the agent loop, in the same shape as rLLM's: the trainer repeats each prompt `rollout.n` times ([`ray_trainer.py`, lines 1489-1490](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/trainer/ppo/ray_trainer.py#L1489-L1490)), each worker starts one task per copy and waits for all of them ([`agent_loop.py`, lines 670-685](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/experimental/agent_loop/agent_loop.py#L670-L685)), and `ToolAgentLoop` runs each copy's episode, generate, call the tool, paste the reply, until it ends ([`tool_agent_loop.py`, lines 169-180](https://github.com/verl-project/verl/blob/3fdf2b548882a8aeccf0842c2150d9c9f1790a55/verl/experimental/agent_loop/tool_agent_loop.py#L169-L180)). Only then does the update start.

![Who supplies what: for ReTool, verl's recipe (tool loop, SandboxFusion, its own reward) on verl 0.6.1; for DeepSWE, rLLM's agent side on a verl fork, and this post's choices as stock verl keys.](/assets/images/rl-primer-4-training-an-agent-with-rl/verl.png)

_Who supplies what, at pinned commits._

## Recap: every line an agent changed

**Generating and scoring became one call to an environment; the mask marks the model's own tokens, and episodes that hit a limit are masked out; the advantage and the loss's divisor changed; the leash went, and the clip's top rose. The ratio, the optimizer step and the sync keep their form.**

Part 1's loop is [at the top](#the-map-what-changes-in-the-loop). The agent loop:

```python
answers, scores, ends = env.run(sampler, prompts, n=8)  # 1 if all tests pass
mask = model_token_mask(answers)          # [P, 8, T] 1 = the model wrote it
mask[hit_limit(ends)] = 0                 # hit a limit: whole episode off
others = (scores.sum(1, keepdim=True) - scores) / 7  # mean of the other 7
adv = (scores - others)[..., None]        # [P, 8, 1] no std division
with no_grad():                           # recorded once, before any update
    old_lp = actor.log_prob(prompts, answers)      # [P, 8, T] answer tokens
for mini in split(prompts, answers, mask, adv, old_lp, parts=1):
    lp = actor.log_prob(mini.prompts, mini.answers)  # [.., T] with grad
    ratio = exp(lp - mini.old_lp)                    # 1.0: one update only
    pg = -minimum(ratio * mini.adv, clip(ratio, 0.8, 1.28) * mini.adv)
    loss = sum_over_const(pg, mini.mask)             # no KL term
    loss.backward(); optimizer.step(); optimizer.zero_grad()
sampler.load_weights(actor)               # the sampler gets the new weights

def sum_over_const(x, mask, t_max=32768):  # per episode: sum / fixed size
    return ((x * mask).sum(-1) / t_max).mean()  # then mean over episodes
```

| Change | Part 1's line(s) | The agent loop | Formula | Necessary or a choice |
|---|---|---|---|---|
| [the environment](#one-tool-call-and-the-environment) runs each episode with tools, in a sandbox, under limits, and scores it with the task's tests | `generate`, `scorer` | `env.run(sampler, ...)`, which also returns `ends` | $$R = 1$$ if all tests pass, else 0 | running the tools between turns: needed for text-tool agents; sandbox, limits and test reward: this recipe's choices |
| [the mask](#whose-tokens-learn-the-mask-in-one-line): tool replies read, no loss term | `response_mask` | `model_token_mask` | | needed for text-tool agents |
| [limit hits masked out](#episodes-that-hit-a-limit-are-masked-out) | none | `mask[hit_limit(ends)] = 0` | | this recipe's choice (`ENV_TIMEOUT` not masked) |
| [leave one out, no division](#leave-one-out-and-no-division) | `mean`, `std`, `adv` | `others`, `adv` | $$A_i = S_i - \frac{1}{7} \sum_{j \ne i} S_j$$ | this recipe's choice |
| [a fixed divisor](#one-fixed-divisor-for-every-episode) | `masked_mean` | `sum_over_const` | $$\frac{1}{N} \sum_i \frac{1}{32{,}768} \sum_t m_{i,t} \ell_{i,t}$$ | this recipe's choice |
| [no leash, clip 1.28, one update](#no-leash-a-higher-clip-one-update-per-batch) | `ref_lp`, `kl`, `clip(.., 1.2)`, `parts=4` | gone; `clip(.., 1.28)`; `parts=1` | | this recipe's choice; the clip is nearly idle here (ours; logs: about 2 tokens in 10,000) |

How environments, sandboxes and thousands of tasks are built and run at scale is the subject of [Part 5](/2026/12/rl-primer-5-scaling-the-loop/).

![Two code panels side by side: Part 1's loop, dimmed, with ref_lp, kl and kl_to_reference struck through, and the agent loop with a bar beside every changed line, connectors joining each changed line to its counterpart. Tags: running the tools and the mask, needed for text-tool agents; the other changes, this recipe's choices (DeepSWE's).](/assets/images/rl-primer-4-training-an-agent-with-rl/recap.png)

_Part 1's loop beside the agent loop; the bars mark every line that changed._

## Going further

### Since then

**Later work kept the same shape, episodes in an environment scored by tests, and changed the details around it: the tasks, and what the reward is allowed to count.** Their one-attempt scores on SWE-bench Verified come from different setups, so they are not directly comparable. [SkyRL-Agent](https://arxiv.org/abs/2511.16108) (Nov 2025) trains the same starting model, Qwen3-32B, on 4.5K R2E-Gym tasks with RL only and reaches 39.4%, at 4,601 H100 hours against DeepSWE's 9,180 (its Table 2). [CWM](https://arxiv.org/abs/2510.02387) (Sep 2025), Meta's own 32B model, reaches 53.9%, and its reward also punishes a failing patch that looks unlike the real fix: 1 if all hidden tests pass, else 0 if the patch's similarity to the real fix is above 0.5, and -1 otherwise. [Arctic-SWE](https://arxiv.org/abs/2610.24914) (Oct 2026) trains Qwen3.5-4B (47.4% before RL) on 3,606 R2E-Gym tasks and reaches 62.0% at update 340, on a 483-problem subset (section 3.4).

Arctic-SWE's lesson is about the reward: "Do not let harness remedies pass unchecked into reward." When the **harness**, the code that turns the model's text into tool calls, repairs a malformed call, the reward checks the model's raw text ("Check the raw token output, not only the parsed call"), so a malformed episode scores zero even if the repair let it pass.

![Three cards with one-attempt scores on SWE-bench Verified from each paper: SkyRL-Agent 39.4%, CWM 53.9%, Arctic-SWE 62.0% on a subset; different setups, not directly comparable.](/assets/images/rl-primer-4-training-an-agent-with-rl/since-then.png)

_Three later systems on the same kind of task, one number each, from different setups._

## Sources

- ReTool: [arXiv 2504.11536](https://arxiv.org/abs/2504.11536) (v2): the rollout with interleaved code execution, the reward (equation 2) and the interpreter feedback mask (section 2.3), the cold start (section 2.2), Table 1 and the evaluation protocol (section 3), Figure 3 and Figure 4; the full text of the Figure 4 problem in ReTool's repository at `b76bcec4`, [`evaluation/dataset/AIME25.jsonl`](https://github.com/ReTool-RL/ReTool/blob/b76bcec4c56288fed5d18b9d51029dd1f0b82191/evaluation/dataset/AIME25.jsonl#L23), line 23
- verl, the multi-turn tool loop at [`53aed3ee`](https://github.com/volcengine/verl/tree/53aed3eea159cdec3842f3281295e52417e77f68): [`tool_agent_loop.py`](https://github.com/volcengine/verl/blob/53aed3eea159cdec3842f3281295e52417e77f68/verl/experimental/agent_loop/tool_agent_loop.py#L227), lines 227 and 353
- DeepSWE: the [blog](https://www.together.ai/blog/deepswe) (2 July 2025): data, tools, reward, compact filtering, the GRPO++ list, test-time selection; the [model card](https://huggingface.co/agentica-org/DeepSWE-Preview); the [verifier card](https://huggingface.co/agentica-org/DeepSWE-Verifier) and the dataset it names, [`r2e-edits/deepswe-swebv-eval-n16-verifier-v1`](https://huggingface.co/datasets/r2e-edits/deepswe-swebv-eval-n16-verifier-v1); the public training logs, [W&B](https://wandb.ai/mluo/deepswe) (run configurations and per-step history, including `actor/pg_clipfrac`)
- rLLM, the DeepSWE release, at [`6458960c`](https://github.com/rllm-org/rllm/tree/6458960c2478dc348c10b23e67f2789d7c1745d1): [`system_prompts.py`](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/agents/system_prompts.py#L80-L189) (the tools), [`utils.py`](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/agents/utils.py#L56-L68) (the mask), [`agent_execution_engine.py`](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/engine/agent_execution_engine.py#L355-L415) (endings, token budget, compact filtering; lines 272-416), [`swe.py`](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/environments/swe/swe.py#L52-L53) (timeouts), [`agent_ppo_trainer.py`](https://github.com/rllm-org/rllm/blob/6458960c2478dc348c10b23e67f2789d7c1745d1/rllm/trainer/verl/agent_ppo_trainer.py#L214-L234) (group counts, old log-probs, padding; the batch repeated `rollout.n` times and collected whole, lines 94-189 and 501-532)
- DeepSWE's fork of verl at [`777704aa`](https://github.com/agentica-project/verl/tree/777704aa64c5745c4ccb250ae8977469579ebfc0): [`core_algos.py`](https://github.com/agentica-project/verl/blob/777704aa64c5745c4ccb250ae8977469579ebfc0/verl/trainer/ppo/core_algos.py#L189-L227) (leave-one-out, lines 189-227; loss aggregation, lines 432-451), [`dp_actor.py`](https://github.com/agentica-project/verl/blob/777704aa64c5745c4ccb250ae8977469579ebfc0/verl/workers/actor/dp_actor.py#L387-L388) (the trajectory mask as the loss mask), [`fsdp_workers.py`](https://github.com/agentica-project/verl/blob/777704aa64c5745c4ccb250ae8977469579ebfc0/verl/workers/fsdp_workers.py#L162) (the mini-batch size times the episodes per task, line 162)
- R2E-Gym: [arXiv 2504.07164](https://arxiv.org/abs/2504.07164) (the subset, back-translated issues); the code at [`68092c5b`](https://github.com/R2E-Gym/R2E-Gym/tree/68092c5b1e5e23b2615f56978c8de22b15b070ce), [`runtime/docker.py`](https://github.com/R2E-Gym/R2E-Gym/blob/68092c5b1e5e23b2615f56978c8de22b15b070ce/src/r2egym/agenthub/runtime/docker.py#L1031-L1062) (the reward, lines 1031-1062, quoted lines 1048-1062); the dataset [R2E-Gym-Subset](https://huggingface.co/datasets/R2E-Gym/R2E-Gym-Subset), train split, row 2091 (data commit `e8b9fcbc`): the issue, the gold patch, the test results and `expected_output_json`
- Running both on verl: verl's recipe collection at [`385df518`](https://github.com/verl-project/verl-recipe/tree/385df518835f5f68d33964cf06cba86646d18f74), [`retool/`](https://github.com/verl-project/verl-recipe/tree/385df518835f5f68d33964cf06cba86646d18f74/retool) (README, `REQUIRED_VERL.txt`, the launch scripts, `retool.py`, `retool_dataset_utils.py`, the SandboxFusion tool) and [`deepswe_tpu/`](https://github.com/verl-project/verl-recipe/tree/385df518835f5f68d33964cf06cba86646d18f74/deepswe_tpu); verl v0.6.1 ([`d62da495`](https://github.com/verl-project/verl/tree/d62da4950573d7a4b7ef2362337952e7ab59e78d)): `tool_agent_loop.py`, `math_dapo.py`; stock verl at [`3fdf2b54`](https://github.com/verl-project/verl/tree/3fdf2b548882a8aeccf0842c2150d9c9f1790a55): `core_algos.py` (`rloo`, `agg_loss`), `actor.yaml`, `ppo_trainer.yaml`, `ppo/utils.py`, `ray_trainer.py`, `agent_loop.py`, `tool_agent_loop.py`; current rLLM at [`4092c983`](https://github.com/rllm-org/rllm/tree/4092c98335ca4c18175b534cd4e3a5565f06f556): `pyproject.toml`, `rllm/trainer/config/rllm/base.yaml`, `examples/harbor_swe`; ReTool's repository at `b76bcec4` (README and file tree)
- Dr. GRPO: [arXiv 2503.20783](https://arxiv.org/abs/2503.20783); DAPO: [arXiv 2503.14476](https://arxiv.org/abs/2503.14476)
- SkyRL-Agent: [arXiv 2511.16108](https://arxiv.org/abs/2511.16108) (v1), abstract, section 4, Table 2; CWM: [arXiv 2510.02387](https://arxiv.org/abs/2510.02387) (v1), sections 5 and 7; Arctic-SWE: [arXiv 2610.24914](https://arxiv.org/abs/2610.24914) (v1), sections 3.2 and 3.4, Appendix D, Table 8

The loop is our PyTorch-style sketch, built line by line from Part 1's. The scrapy episode, the group of eight, the short and long episodes and the episode that hits the turn limit are illustrative, written for this post; the tool names, call syntax, paths, the edit, the issue, the patch and the tests are real. The numbers printed under the snippets come from running them, in order, as one script with PyTorch 2.11 on CPU. The group counts, the 0.16 cap share and the clip fractions are read from DeepSWE's public logs; averages over steps are ours.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
  .content .table-wrapper > table { font-size: 0.88rem; }
  .content .table-wrapper > table td, .content .table-wrapper > table th { overflow-wrap: anywhere; }
  .content .table-wrapper > table code { white-space: normal; overflow-wrap: anywhere; }
</style>
