---
title: "The 6ND Rule: Why Did 27 Days of Math Take 78?"
date: 2026-12-28 12:02:00 -0800
description: "The rule C = 6ND says the arithmetic of Llama 3.1 405B fits in 27 days on 16,384 GPUs. Meta's model card comes to 78. What the rule leaves out, what model FLOPs utilization measures and how attention is counted in it, what interruptions cost, and the same division for twelve published runs from GPT-3 to 2026."
categories: [Machine Learning, Training]
tags: [how-large-models-are-trained, mfu, goodput, attention, llama, training]
math: true
image:
  path: /assets/images/the-6nd-rule-why-did-27-days-of-math-take-78/hero.png
  alt: "The 6ND rule: why did 27 days of math take 78? Two bars on one axis of days: the arithmetic at the GPUs' peak rate, 27 days, and the training, 78 days on the same 16,384 GPUs."
---

> **The series: How Large Models Are Trained**
> 1. [Scaling Laws: Does Anyone Still Train by the Rule?](/2026/12/scaling-laws-does-anyone-still-train-by-the-rule/)
> 2. The 6ND Rule: Why Did 27 Days of Math Take 78? (this post)
>
> Videos: [How Large Models Are Trained playlist](https://www.youtube.com/playlist?list=PLbCfs8LJxJ78). All posts: [posts tagged how-large-models-are-trained](/tags/how-large-models-are-trained/).
{: .prompt-info }

{% include embed/youtube.html id='M_nj-cHIuww' %}

Training a language model takes about six operations for every parameter, for every training token. For Llama 3.1 405B, with 405 billion parameters and 15.6 trillion tokens, that is $$3.8 \times 10^{25}$$ operations, the number [Meta's paper](https://arxiv.org/abs/2407.21783v3) states. On the 16,384 H100 GPUs Meta used, at their peak rate, it would take 27 days. [Meta's model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md) lists 30.84 million GPU-hours, which is 78 days on the same GPUs.

I work on training and serving large models, and I wanted to see where those days go, as far as published numbers allow. Three questions:

1. What does the rule count, and what does it leave out?
2. How much of its peak does the hardware deliver on a real model?
3. Where does the rest of the time go?

The post follows the accompanying video and stands on its own. Inputs are published numbers, linked where they are used. The divisions are mine, done by a short Python script that is quoted below.

## From operations to days

Write $$N$$ for the number of parameters, $$D$$ for the number of training tokens and $$C$$ for the arithmetic, counted in floating-point operations (FLOPs). A chip has a peak rate, the most operations it can do in a second. Divide the arithmetic by the rate of all the chips together and you have seconds:

$$ C = 6\,N\,D, \qquad \text{days} = \frac{C}{\text{peak} \times \text{chips} \times 86400} $$

```python
DAY = 86400.0
H100 = 989.5e12            # FLOP/s, BF16, dense


def train_flops(N, D):
    # 2 FLOPs per parameter forward, twice that backward
    return 6 * N * D


def days_at_peak(C, peak, chips):
    # every chip at its peak rate, all the time
    return C / (peak * chips) / DAY


C = train_flops(405e9, 15.6e12)      # 3.8e25
days_at_peak(C, H100, 16384)         # 27.1 days

30.84e6 / 16384 / 24                 # 78.4 days, from the card's
                                     # 30.84M GPU-hours
```
{: file="Python, written for this post" }

![Two bars on an axis of days. The arithmetic at peak ends at 27.1 days. The model card's bar ends at 78.4 days, and the hatched part between them is marked x 2.9: where does it go? On the left, the two divisions, and the share of peak: 34.5 percent.](/assets/images/the-6nd-rule-why-did-27-days-of-math-take-78/27-against-78.png)
_The gap this post follows: a factor of 2.9._

Read the 78 as GPU-hours counted on 16,384 GPUs, not as a calendar. Part of the run used 8,192 GPUs, so the real calendar was longer. The card also does not say what its hours include.

### Which peak?

The H100's peak in the code, 989.5 trillion operations a second, needs two labels. The first is the number type. It is the rate for bf16, the sixteen-bit format in which Meta reports this run's utilization. NVIDIA's [datasheet](https://i.dell.com/sites/csdocuments/App-Merchandizing_Documents/en/us/h100-gpu.pdf) prints 1,979 for it, with a footnote that this is with sparsity, a mode where part of the weights are zero, and that without sparsity the figure is half.

The second label is that it is a declared peak, and the H100 does not hold it. The open book [ML Engineering](https://github.com/stas00/ml-engineering/blob/f3f23069709dd779867eabd791ca4e5190af990e/compute/accelerator/README.md) measured H100s doing nothing but bf16 matrix multiplies. The best short burst reached 86 percent of the peak. Held at the power limit, the rate was about 80 percent, or 786 trillion operations a second.

So why divide by a number the chip cannot hold? Because it is printed by the vendor and does not depend on who runs the test. A measured rate depends on the matrix shapes, the software version, the cooling and how long you measure. The papers quoted here divide by the declared peak, so their figures can be compared. The choice does not change how long the run takes. It only moves days from one step to the next:

| Divide by | Arithmetic takes | The GPUs then deliver | Days at the delivered rate |
|---|---|---|---|
| declared peak, 989.5 | 27.1 days | 40% of it | 67 |
| measured, held, 786 | 34.1 days | 51% of it | 67 |

The delivered rate in the third column is 400 trillion operations a second per GPU, which Meta reports; we get to it below. For the rest of the post, "peak" means the declared one.

## What does 6ND count?

The multiplications with the model's weights. Each weight does one multiplication and one addition per token on the forward pass, and the backward pass costs about twice that again. The PaLM paper states it with the reason:

> "Excluding self-attention, an N-parameter decoder-only model requires 6N matmul FLOPs per token seen (2N for forward and 4N for backward), because each matmul performs one multiplication and one addition per pair of input values, and the backward pass includes two matmuls for each one in the forward pass [...]"
>
> [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311v5), Google, 2022, Appendix B
{: .prompt-info }

What it leaves out is attention, as the first words of the quote say. Attention compares tokens with each other, and that work does not go through a weight matrix, so counting parameters misses it. Per layer it is two matrix multiplies: one scores the tokens against each other ($$Q K^T$$), the other mixes their values by those scores. Two multiplies, two operations each, and three passes' worth of work (one forward, a backward that costs twice as much) make twelve. Per token:

$$ \text{attention} = 12 \times L \times d \times T $$

where $$L$$ is the number of layers, $$d$$ the width of the model and $$T$$ the length of the context.

```python
def attention_flops_per_token(L, d, T):
    # forward plus backward, the term 6N leaves out
    return 12 * L * d * T


# Llama 3.1 405B: L = 126, d = 16384; share of 6N
# T =     8,192    +8%
# T =   131,072    +134%
# T = 1,048,576    +1069%  (hypothetical for this model)
```
{: file="Python, written for this post" }

At long contexts attention outgrows everything else (for this model, comparing every token with every token), which is one reason recent long-context models limit how many earlier tokens each token reads. For this run it matters less. Only about five percent of the tokens were at long contexts, so averaged over the run the correction is somewhere between 8 and 15 percent. That moves 27 days to about 30, not to 78.

## What does the hardware deliver?

The PaLM paper also introduced the standard measure for this, **model FLOPs utilization**, or MFU: the arithmetic the model needs for the tokens it processed in a second, over what the chips could have done in that second.

$$ \text{MFU} = \frac{\text{tokens per second} \times (6N + \text{attention})}{\text{peak} \times \text{chips}} $$

```python
def mfu(tokens_per_s, N, peak, chips):
    # model FLOPs the run delivers per second,
    # over what the chips could do at peak
    return tokens_per_s * 6 * N / (peak * chips)


mfu(238.3e3, 540e9, 275e12, 6144)    # PaLM 540B: 45.7%
```
{: file="Python, written for this post" }

The code counts only the $$6N$$ part, which gives 45.7 percent for PaLM. With attention the paper reports 46.2.

The numerator counts what the *model* needs, not what the chip executed. A chip can be busy with work that does not move training forward, such as computing activations a second time to save memory. PaLM's own figures show the difference: 58 percent counting every operation performed, 46 percent counting the model's.

### The attention term depends on who counts

Draw attention as a square grid. Each row is a token, each column is a token it could look at, and a filled cell is one pair compared. The work is the number of filled cells:

$$ \text{attention} = 12 \times L \times d \times \frac{\text{filled cells}}{T} $$

![Four attention masks of 16 by 16 tokens. Full square: every token against every token, all cells filled. Causal: itself and the tokens before it, the lower triangle. Sliding window: only the last W tokens, a band along the diagonal. Sparse (top-k): at most K chosen earlier tokens, scattered cells below the diagonal.](/assets/images/the-6nd-rule-why-did-27-days-of-math-take-78/four-masks.png)
_The same formula, four counts of filled cells. The window and top-k drawings use 4 tokens per row._

The formula in the previous section fills the whole square, as PaLM did. But a language model may not look ahead, so half of the square is never needed. [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/blob/30968f9bbd225ba6d1aeeeb0ee060de394b23083/megatron/core/transformer/attention.py) and [MaxText](https://github.com/AI-Hypercomputer/maxtext/blob/7d843620d65ee1668e6595e93cf3542f02afb0ef/src/maxtext/utils/maxtext_utils.py) count only the causal half. [TorchTitan](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/flops.py) counted the square until [a change in November 2026](https://github.com/pytorch/torchtitan/pull/6325). The reason given there is an impossible number: on a model trained with a million tokens per row, the old count reported 113 percent of peak. The new count gives 40 percent for the same run, partly because each row held two or three separate documents, and tokens do not look across documents.

In code, the masks differ in one line:

```python
def keys_seen(T, limit=None):
    # query at position p sees itself and the p tokens before it
    keys = [p + 1 for p in range(T)]
    if limit is not None:                # window or top-k
        keys = [min(k, limit) for k in keys]
    return sum(keys)                     # filled cells


def attention_per_token(L, d, T, cells):
    # cells / T: how many keys an average token is compared with
    return 12 * L * d * cells / T


T = 131072
T * T / T                 # 131,072 keys per token: the square
keys_seen(T) / T          #  65,536: the causal half
keys_seen(T, 1024) / T    #   1,020: a window of 1,024
```
{: file="Python, written for this post" }

The choice matters when you compare two reports. DeepSeek [printed both](https://arxiv.org/abs/2505.09343v2) for its V3 model, at the same speed: 44 percent with the square, 39 with the triangle.

### Windows, sparse attention and experts

Newer models change the mask or the parameter count, and the formula has to follow:

- **Sliding window.** In [Gemma 3](https://arxiv.org/abs/2503.19786v1), five layers out of six see only the last 1,024 tokens. Count those layers with the window and the sixth with the full triangle, then add them. For the 27B model at a context of 128K, that is about a sixth of what it would be if every layer saw everything.
- **Sparse attention.** In [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556), each token reads at most 2,048 earlier tokens, wherever they are. The count is the same as for a window of that size. But something has to choose those tokens, and that scoring step still looks at every earlier token, so it keeps growing with the context. By my count it is about five times cheaper than full causal attention, and at 128K it still costs more than the reading itself.
- **Mixture of experts.** Here $$6N$$ changes. A token uses only a few experts, so $$N$$ is the number of active parameters: 37 billion for [DeepSeek-V3](https://arxiv.org/abs/2412.19437v2), not 671. Use the total and that term comes out eighteen times too big.

So before comparing two MFU figures, ask three things: which parameters, which cells, and which peak.

### Llama 3.1 405B

Meta cites PaLM's definition and reports 41 percent on 16,384 GPUs, or 400 trillion operations a second on each. (400 over 989.5 is 40.4 percent; Meta prints 41. I use 40.4 in the arithmetic.) Divide by that rate instead of the peak, and 27 days becomes 67. The whole gap was 78 - 27 = 51 days, and this step explains 40 of them.

![The ladder of days. The arithmetic at peak: 27.1 days. Step by step, at the delivered 400 TFLOPs per GPU: 66.9 days, with the part added by hardware below peak marked as 39.8 of 51.3 days. The model card: 78.4 days, with 11.5 days still open.](/assets/images/the-6nd-rule-why-did-27-days-of-math-take-78/delivered-rate.png)
_The biggest step: from the peak rate to the rate the GPUs delivered. The hatched stub and the box with a question mark stand for the attention work, which Meta's 400 may or may not include; more on that below._

Why only 41? Meta publishes no breakdown. The clearest one I found is older, from DeepMind's [Gopher paper](https://arxiv.org/abs/2112.11446v2), for a 280 billion parameter model on TPUs. About half of the accelerator time went to the linear layers, the part 6ND counts. The rest went to attention, recomputing activations, passing data between chips and the optimizer.

![A stacked bar of Gopher's accelerator time: linears 51 percent, attention 8, optimiser 3, model parallelism 7, rematerialisation 17, pipelining 9, other 5.](/assets/images/the-6nd-rule-why-did-27-days-of-math-take-78/gopher-time.png)
_One published breakdown (Gopher, Table A27). A different model and system, not Llama._

## Where does the rest go?

So far the job has run without stopping. On sixteen thousand GPUs it does not. In one 54-day stretch Meta counted 466 interruptions, 47 of them planned. That is one about every two and three-quarter hours. Meta measures the cost as **effective training time**:

$$ \text{effective training time} = \frac{\text{time spent on useful training}}{\text{time elapsed}} $$

> "Despite these challenges, for Llama 3, we achieved higher than 90% effective training time while supporting automated cluster maintenance, such as firmware and Linux kernel upgrades [...], which resulted in at least one training interruption daily."
>
> [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783v3), Meta, 2024, section 3.3.4
{: .prompt-info }

Meta's [April 2024 announcement](https://ai.meta.com/blog/meta-llama-3/), made while the 405B was still training, said more than 95 percent. At 90 percent, 67 days becomes 74. At 95 it would be 70.

![Left: a 54-day timeline with 466 interruption ticks, 47 planned and 419 unexpected, and the formula for effective training time. Right: the ladder of days, where the step by step bar now ends at 74.4 days, with a mark at 95 percent, next to the model card's 78.4.](/assets/images/the-6nd-rule-why-did-27-days-of-math-take-78/interruptions.png)
_Interruptions add the second step. The ticks are drawn evenly; the dates are not published._

Google reports a very similar ratio as **goodput**. The [Gemini 1.0 report](https://arxiv.org/abs/2312.11805v5) says goodput on its largest job went from 85 to 97 percent when recovery stopped relying on checkpoints in storage and used copies of the model state kept in memory.

### What counts as lost time

Google also publishes [a library that measures goodput](https://github.com/google/cloud_tpu_goodput), and [its documentation](https://docs.cloud.google.com/tpu/docs/goodput) sorts a job's time into causes. The good part is narrow: steps that finished and were kept. The rest I group like this:

- **Starting up:** preparing the chips, loading the model, compiling the program.
- **Stalling:** waiting for input data, or for a checkpoint to be written.
- **Failing:** the downtime, the start-up costs again, and the steps since the last checkpoint. Those steps ran and looked like training, but they have to be done again.

![One job drawn as a timeline: start-up blocks, green steps completed and kept with short checkpoint gaps, an amber hatched stretch of steps that ran and were wasted, a failure, downtime, start-up again, and more green steps including one slow step that still counts as good.](/assets/images/the-6nd-rule-why-did-27-days-of-math-take-78/lost-time.png)
_One job from start to finish (schematic). Triangles mark saved checkpoints. A slow step is not lost time._

The last cause makes the checkpoint interval a trade: save rarely and each failure wastes more, save often and you may stall more. And a slow step is in none of these groups. It counts as good time, and shows up in MFU instead. You need both numbers.

### What the published numbers cannot settle

At 90 percent we have 74 days, and the card says 78. Whether anything is really left depends on something Meta does not state: does its 400 count the attention work? Both answers below also assume that the card's hours include downtime, which Meta does not state either.

- **If not**, the 67 days are already all of the work, and four to eight days stay unexplained, depending on whether effective time was 90 or 95 percent.
- **If yes**, each token costs more of that 400. Counted as PaLM does, with the full square, the work alone takes 72 to 77 days, and the card implies an effective time of 92 to 98 percent. With the causal half it is 70 to 72 days and 89 to 92 percent. That is close to what Meta reports, with little or nothing left over.

The published numbers do not say which one it is.

## Is it always three times?

Here is the same division for twelve of the runs that publish enough to do it, counting active parameters for every mixture-of-experts model.

![Twelve runs as bars, training time as a multiple of the arithmetic at peak. GPT-3 5.1, Gopher 3.3, PaLM 3.3, LLaMA 65B 2.1, Llama 2 70B 2.3, Llama 3.1 405B 2.9, DeepSeek-V3 2.9; then 2025 and 2026: Olmo 3 32B 3.3, Trinity Large 9.9, MAI-Base-2 5.6, Beam 7.8, next Olmo 3.8.](/assets/images/the-6nd-rule-why-did-27-days-of-math-take-78/twelve-runs.png)
_Two to ten times. Read it as a range, not a ranking: some hours include restarts, others are tokens divided by measured speed. Six more recent runs I checked fall between 3.4 and 7.6. Solar Open 2 gives 15, but its hours may include post-training. Beam is divided by its report's own peak of 2,250; NVIDIA's GB300 page gives 2,500, which would make it 8.7._

The older runs sit between two and five. The recent ones are [Olmo 3 32B](https://arxiv.org/abs/2512.13961v2), Arcee's [Trinity Large](https://www.arcee.ai/blog/trinity-large), Microsoft's [MAI-Base-2](https://microsoft.ai/pdf/Frontier-Pre-training-at-Microsoft-AI.pdf), Reflection AI's [Beam](https://arxiv.org/abs/2611.26358v1) and a [preview of the next Olmo](https://cloud.google.com/blog/products/ai-machine-learning/co-designing-the-next-olmo-model-on-google-cloud-tpus), and several of them went up. Many well-known models are missing because their reports give no pretraining hours. [Kimi K2](https://arxiv.org/abs/2507.20534v2) and [GLM-4.5](https://arxiv.org/abs/2508.06471v1) are two examples.

A few reports publish both factors, so the two steps can be checked against the calendar. If nothing else is going on, the time should be $$1 / (\text{MFU} \times \text{goodput})$$ times the arithmetic at peak:

| Run | MFU | Goodput | Predicted | Published time |
|---|---|---|---|---|
| Llama 3.1 405B (2024) | 41% | over 90% | up to x 2.8 | x 2.9 |
| MAI-Base-2 (2026) | 21% | 89% | x 5.4 | x 5.6 |
| Beam (2026) | 18% | 77% | x 7.2 | x 7.8 |
| next Olmo (2026) | 29 to 31% | 95% | x 3.4 to 3.7 | x 3.8 |
| [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf) (2026) | 36% | 94% | x 3.0 | no token count |

The two factors account for most of the time in every row where they can be checked. Beam's gap closes if its 77 percent leaves out the 1.7 days when the cluster did other work. That is my reading; the report can be read either way. The next Olmo's goodput is my figure: its published 96.3 percent, with a planned pause of six hours added to the time. The MFU column mixes conventions: Beam leaves attention out, Mistral counts it, and Microsoft does not say.

What moved most is MFU: the first two 2026 runs report about half of Llama's. That does not mean each GPU does less work. The newer GPUs have a higher peak. Microsoft's 21 percent of 2,500 is 525 trillion operations a second, and Beam's 18 percent of 2,250 is 405. Llama's was 400. Nor is it a fixed price of using experts: Mistral reports 36 percent on the same kind of GPU as Microsoft.

## The final run is not the whole bill

The 78 days are one run, the last one. The [first LLaMA paper](https://arxiv.org/abs/2302.13971v1) gives both numbers: about 2,000 GPUs for about five months of development, of which the four final runs are about a quarter. DeepSeek says the same about its own cost figure:

> "Note that the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data."
>
> [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437v2), 2024
{: .prompt-info }

## A rule to plan with

I would keep 6ND and add the two factors:

$$ \text{days} = \frac{6\,N\,D}{\text{peak} \times \text{chips} \times \text{MFU} \times \text{effective time} \times 86400} $$

```python
def days(C, peak, chips, mfu, effective_time):
    # planning version: two factors below peak
    return C / (peak * chips * mfu * effective_time) / DAY


days(C, H100, 16384, 0.404, 0.90)    # 74.4 days

1 / (0.40 * 0.90)    # 2.8 times the arithmetic at peak
1 / (0.20 * 0.90)    # 5.6 times, at the lower MFU of 2026
```
{: file="Python, written for this post" }

Take both factors from a run like yours. MFU alone differs by a factor of two between reports. Use the same MFU convention on both sides: if the MFU you borrow counts attention, add attention to $$C$$ as well. And the result is one pretraining run, not the development before it or the training after it.

**What does 6ND count?** The multiplications with the model's weights. It leaves out attention, which for this model is small at 8K tokens and larger than everything else at 128K, if you count the whole square.

**What does the hardware deliver?** About 40 percent of its declared peak for this run, and that is most of the gap: 27 days to 67.

**Where does the rest go?** Into interruptions, which take 67 days into the seventies. What is left after that, if anything, is not published.

6ND tells you how much arithmetic a model needs. It does not tell you how long you will wait.

## Sources

- Rule and utilization: [PaLM](https://arxiv.org/abs/2204.02311v5) (section 4.1, Table 3, Appendix B), [Gopher](https://arxiv.org/abs/2112.11446v2) (Table A27), [Insights into DeepSeek-V3](https://arxiv.org/abs/2505.09343v2) (Table 4), [torchtitan PR 6325](https://github.com/pytorch/torchtitan/pull/6325)
- Llama 3.1 405B: [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783v3) (Table 4, section 3.3), [model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md), [Llama 3 announcement](https://ai.meta.com/blog/meta-llama-3/)
- Peak rates: [H100 datasheet](https://i.dell.com/sites/csdocuments/App-Merchandizing_Documents/en/us/h100-gpu.pdf), [NVIDIA's technical blog](https://developer.nvidia.com/blog/accelerating-large-scale-mixture-of-experts-training-in-pytorch/) (989 stated directly), [ML Engineering](https://github.com/stas00/ml-engineering/blob/f3f23069709dd779867eabd791ca4e5190af990e/compute/accelerator/README.md) (measured)
- Attention masks: [Gemma 3](https://arxiv.org/abs/2503.19786v1), [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)
- Goodput: [Gemini 1.0](https://arxiv.org/abs/2312.11805v5), [cloud_tpu_goodput](https://github.com/google/cloud_tpu_goodput), [Cloud TPU documentation](https://docs.cloud.google.com/tpu/docs/goodput)
- Other runs on the chart: [GPT-3's training time](https://arxiv.org/abs/2104.10350v3), [LLaMA](https://arxiv.org/abs/2302.13971v1), [Llama 2](https://arxiv.org/abs/2307.09288v2), [DeepSeek-V3](https://arxiv.org/abs/2412.19437v2), and the reports linked in the text

The code blocks were written for this post. They are plain arithmetic on published constants, and every number in a code comment above was printed by running them.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells; let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
