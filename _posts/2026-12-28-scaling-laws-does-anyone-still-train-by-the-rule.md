---
title: "Scaling Laws: Does Anyone Still Train by the Rule?"
date: 2026-12-28 12:01:00 -0800
description: "What the 2020 and 2022 scaling laws say about splitting a training budget between model size and training tokens, where the rule of twenty tokens per parameter comes from, and what the published models actually did: the law as a formula with code, the record on one map, and why small models are trained far past the rule."
categories: [Machine Learning, Training]
tags: [how-large-models-are-trained, scaling-laws, chinchilla, llama, training, inference]
math: true
image:
  path: /assets/images/scaling-laws-does-anyone-still-train-by-the-rule/hero.png
  alt: "Scaling laws: does anyone still train by the rule? A log-log map of parameters against training tokens with the line D = 20 x N, large models of 2020 to 2022 below it and small recent models far above it."
---

> **The series: How Large Models Are Trained**
> 1. Scaling Laws: Does Anyone Still Train by the Rule? (this post)
> 2. [The 6ND Rule: Why Did 27 Days of Math Take 78?](/2026/12/the-6nd-rule-why-did-27-days-of-math-take-78/)
>
> Videos: [How Large Models Are Trained playlist](https://www.youtube.com/playlist?list=PLbCfs8LJxJ78). All posts: [posts tagged how-large-models-are-trained](/tags/how-large-models-are-trained/).
{: .prompt-info }

{% include embed/youtube.html id='M64vFT8uosg' %}

A scaling law tells you how to spend a training budget. You may know it as a rule of thumb: train on about twenty tokens for every parameter. For a model with 8 billion parameters that is about 160 billion tokens. Meta trained [Llama 3 8B](https://ai.meta.com/blog/meta-llama-3/) on about 15 trillion, roughly ninety times the rule, and says it did so on purpose.

I used to think the rule explained numbers like that one. It does not, so this post asks three questions:

1. What does the law actually say?
2. Where does the twenty come from?
3. Of the models that publish their numbers, which were trained by it?

The post follows the accompanying video. It keeps the formulas, the code and the main numbers, and leaves the step-by-step animations to the video.

A note on the numbers. Parameter and token counts are as published in each model's paper or model card. Every comparison against the law (a "multiple of the line", a predicted loss) is my own arithmetic on those published numbers, done by a short Python script that is quoted below. The script is plain arithmetic and I ran it; it trains nothing.

## Three numbers and one equation

Three numbers describe a training run:

- $$N$$, the number of parameters: how big the model is.
- $$D$$, the number of training tokens: how much text it reads.
- $$C$$, the compute: how much arithmetic the run costs, counted in floating-point operations (FLOPs).

One equation ties them together:

$$ C = 6\,N\,D $$

The six is an estimate for dense models. In a matrix multiply each weight costs one multiply and one add per token, so two operations on the forward pass. Backpropagation costs about twice the forward pass, so four more. The estimate leaves out part of attention and the embeddings.

```python
def train_flops(N, D):
    # 2 FLOPs per parameter forward, twice that backward
    return 6 * N * D

train_flops(174.6e9, 300e9)   # GPT-3: about 3.1e23 FLOPs
```
{: file="Python, written for this post" }

Now read the equation the other way. If the compute $$C$$ is fixed, that is your budget, then $$N \times D$$ is fixed too, and you have a choice between a big model that reads little and a small model that reads a lot. On a chart with parameters across and tokens up, both on log scales, every budget is a straight falling line.

![A log-log map of parameters N against training tokens D. Three parallel falling lines are budgets: one budget D = C / (6 x N) through the GPT-3 dot, then 10 x C and 100 x C. A question mark sits on one line: which point on each budget line has the lowest loss?](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/budget-lines.png)
_Every budget is a falling line. A scaling law says which point on each line gives the lowest loss._

A **scaling law** answers one question: on each budget line, which point gives the lowest loss?

## Two laws, two answers

The first answer came in 2020, in OpenAI's paper [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361v1). It trained many small models, found that their losses follow power laws, and concluded that extra compute should go mostly into the model. In its headline fit the best model size grows as the compute to the power 0.73.

Two years later DeepMind's [Chinchilla paper](https://arxiv.org/abs/2203.15556v1) asked the same question with more than 400 training runs. The method that is easiest to picture: fix a compute budget $$C$$, train several model sizes $$N$$ on it (so a bigger model gets fewer tokens), and plot the final loss against size. The curve is U-shaped. A model that is too small cannot use the data it reads; one that is too large has not read enough. The bottom of the U is the best size for that budget.

![Two charts of final loss against model size on a log scale. Left: one budget, 1e22 FLOPs, gives a U-shaped curve. The left arm is marked too small, the right arm too few tokens, and the minimum is at 9 billion parameters and 184 billion tokens. Right: curves for compute budgets C of 1e22, 1e23, 1e24 and 1e25 FLOPs, with their minima joined by a line that moves right, from 9 to 29, 96 and 312 billion parameters.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/u-curves.png)
_`C` on each curve is its compute budget, the total training FLOPs, not the model size. Model size `N` runs along the bottom, and every point on one curve costs the same. These curves are my computation from the loss formula introduced below, with constants refitted in 2024; the measured runs are in Figure 3 of the [Chinchilla paper](https://arxiv.org/abs/2203.15556v1), at budgets up to 3e21 FLOPs._

Repeat at larger budgets and the bottom moves right. It moves so that size and tokens grow at about the same rate: the exponent is 0.5, not 0.73. In the chart, ten times the budget moves the best size by about 3.2 times.

Both answers have the same form, and one number separates them, the exponent $$a$$:

$$ N_{opt} \propto C^{a}, \qquad D_{opt} = \frac{C}{6\,N_{opt}} \propto C^{1-a} $$

Here $$N_{opt}$$ and $$D_{opt}$$ are the best model size and token count for a budget $$C$$, and $$\propto$$ means "grows in proportion to". The exponent $$a$$ says how much of any extra compute goes into a bigger model; what is left, $$1 - a$$, goes into more tokens. At $$a = 1$$ all of it would go into the model, at $$a = 0$$ all of it into data. The 2020 fit gives $$a = 0.73$$, the 2022 one $$a = 0.5$$. For ten times the budget:

```python
def growth(k, a):
    # The budget C grows k times. How much do N and D grow?
    # a: the law's exponent, N_opt ~ C**a: the share of the
    #    extra compute (on a log scale) that goes into model size
    model = k ** a            # N_opt ~ C**a
    tokens = k ** (1 - a)     # D_opt = C / (6 * N_opt) ~ C**(1 - a)
    return model, tokens      # model * tokens == k: budget all spent


growth(10, a=0.73)    # 2020 law: model x 5.4, tokens x 1.9
growth(10, a=0.5)     # 2022 law: model x 3.2, tokens x 3.2
```
{: file="Python, written for this post" }

![Left: the 2022 law as formulas, N_opt and D_opt both proportional to C to the power 0.5, with the code line growth = 10**a, 10**(1 - a) for a = 0.5 giving (3.16, 3.16): ten times the compute means model x 3.2 and tokens x 3.2. Right: the map with three budget lines, the steep 2022 law line D ~ 20 x N, the shallow 2020 law line, and GPT-3, Gopher and MT-NLG below the 2022 line.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/two-laws.png)
_The two laws on the map: the 2020 line runs mostly sideways, toward bigger models; the 2022 line moves right and up at the same rate._

The 2020 advice shaped the models of its time. [GPT-3](https://arxiv.org/abs/2005.14165v4), [Gopher](https://arxiv.org/abs/2112.11446v2) and [Megatron-Turing NLG](https://arxiv.org/abs/2201.11990) have very different sizes, 175 to 530 billion parameters, and all were trained on about 300 billion tokens: between half a token and two tokens per parameter. Chinchilla then tested its own law at full scale. On what the paper counts as Gopher's budget, it trained a model four times smaller on more than four times the data, and that model outperformed Gopher on a large range of tasks.

### Why did the 2020 law say otherwise?

Language models did not change between the two papers. A 2024 NeurIPS paper, [*Resolving Discrepancies in Compute-Optimal Scaling of Language Models*](https://arxiv.org/abs/2406.19146v4), went back to the 2020 setup, reproduced a similarly steep law, and then changed three choices one at a time:

1. The 2020 count of compute left out the output layer, which is a large share of a small model's compute.
2. One long warmup was used for every size, so the smallest models spent much of their training still warming up.
3. The learning rate and batch size were not tuned for each size.

At the budget of the Chinchilla model, the reproduced law asks for about 3 trillion parameters. With all three choices changed it asks for 77 billion, next to the 70 billion that Chinchilla actually has.

![A staircase of four bars: the predicted best model size at the Chinchilla model's budget falls from 3T parameters (2020 setup reproduced) to 787B (count the output layer), 292B (warmup scaled to the model) and 77B (learning rate and batch size tuned per size). On the map, a dot slides along the budget line to sit beside the Chinchilla dot.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/three-corrections.png)
_Three choices in the experiment, changed one at a time, turn the 2020 answer into the 2022 one._

All three choices matter most for small models, and small models are where the slope was fitted.

## The law as a formula

The [Chinchilla paper](https://arxiv.org/abs/2203.15556v1) also wrote the law as a formula for the loss, and this is the part people quote. The loss $$L$$ of a model with $$N$$ parameters trained on $$D$$ tokens is a sum of three terms:

$$ L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} $$

- $$E$$ estimates the floor: the loss that would remain for any model, however large and however long it trains.
- $$A / N^{\alpha}$$ is the price of a model that is too small. Grow the model and this term shrinks.
- $$B / D^{\beta}$$ is the price of too little data. Read more tokens and this term shrinks.

So there are two ways to buy a lower loss, and the budget $$6ND = C$$ makes you choose between them. The lowest loss on a budget line has a closed-form answer. Substitute $$D = C / (6N)$$, set the derivative with respect to $$N$$ to zero, and you get

$$ N_{opt} = G \left(\frac{C}{6}\right)^{a}, \qquad D_{opt} = \frac{1}{G} \left(\frac{C}{6}\right)^{b}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}} $$

with $$a = \beta / (\alpha + \beta)$$ and $$b = \alpha / (\alpha + \beta)$$. The two powers $$\alpha$$ and $$\beta$$ decide how the split changes as the budget grows: if they are equal, $$a = b = 0.5$$ and model and data both grow with the square root of the compute. The constants $$A$$ and $$B$$ set the ratio between them through $$G$$. In code:

```python
def loss(N, D, E, A, alpha, B, beta):
    # E: the floor; A / N**alpha: model too small;
    # B / D**beta: too little data
    return E + A / N**alpha + B / D**beta


def optimum(C, A, alpha, B, beta):
    # minimize loss(N, D) subject to 6 * N * D == C
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    a = beta / (alpha + beta)    # share of the exponent for model size
    b = alpha / (alpha + beta)   # share of the exponent for tokens
    N = G * (C / 6) ** a
    D = (C / 6) ** b / G
    return N, D
```
{: file="Python, written for this post" }

The paper fits five numbers, and four of them decide the answer, because $$E$$ only shifts the whole curve. Everything depends on fitting $$A$$, $$\alpha$$, $$B$$ and $$\beta$$ well. That turns out to matter in the next section.

## Where does twenty come from?

Search the [Chinchilla paper](https://arxiv.org/abs/2203.15556v1) for "twenty tokens per parameter" and you will not find it. What the paper has is a table (its Table 3): for each model size, the compute-optimal number of tokens, from the first of its three methods. Divide tokens by parameters, row by row:

| Parameters | FLOPs | Tokens | Tokens / parameters |
|---|---|---|---|
| 1B | 1.21e20 | 20.2B | 20.2 |
| 10B | 1.23e22 | 205.1B | 20.5 |
| 67B | 5.76e23 | 1.5T | 22.4 |
| 175B | 3.85e24 | 3.7T | 21.1 |
| 1T | 1.27e26 | 21.2T | 21.2 |

Five of the table's nine rows are shown; the first three columns are the paper's, the last is my division. Across all nine rows the ratio stays between 20.0 and 22.4, and the Chinchilla model itself, 1.4 trillion tokens over 70 billion parameters, is exactly 20. So the rule is that table, divided out.

The paper's formula tells a different story. Put the four constants printed in the paper into `optimum`, on Gopher's budget:

```python
# constants as printed in the Chinchilla paper
N, D = optimum(5.76e23, A=406.4, alpha=0.34, B=410.7, beta=0.28)
D / N    # 92.6 tokens per parameter, for a 32B model

# constants refitted in 2024 from the paper's own plot
N, D = optimum(5.76e23, A=482.01, alpha=0.3478, B=2085.43, beta=0.3658)
D / N    # 18.4 tokens per parameter, for a 72B model
```
{: file="Python, written for this post" }

The printed constants ask for about 93 tokens per parameter, where the table in the same paper says 22. A 2024 replication by Epoch AI, [*Chinchilla Scaling: A replication attempt*](https://arxiv.org/abs/2404.10102v2), reported what went wrong with the formula's fit: the curve-fitting routine had stopped before it found the best fit, and the printed constants were rounded, which at these scales moves the answer a lot. Fitted again on data read off the paper's own plot, the formula gives about 18, back in the range of the table.

![Left: the optimum code with the 2024 refit constants and a results table for Gopher's budget: constants as printed give 32.2B parameters and 92.6 tokens per parameter, the unrounded constants 59.1, the paper's own table 22.4, the 2024 refit 18.4. Right: the map with the 2022 line and, on the budget line of 1e26 FLOPs, a marked range between 4 and 40 tokens per parameter.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/where-twenty.png)
_The same budget under four sets of constants, and the replication's range at a very large budget._

The refit also comes with realistic error bars. At very large budgets the data only pin the ratio down to somewhere between 4 and 40 tokens per parameter. Twenty is the middle of a wide range, not a sharp optimum.

## The record: the published models on one map

That is the law, fitted on small runs. Now the record. Each dot below is a model whose report gives both its parameters and its training tokens. The blue line is the Chinchilla table. For each model, hold its size fixed and divide its tokens by the tokens the line gives at that size:

$$ \text{multiple of the line} = \frac{D}{D_{opt}(N)} $$

A multiple of 1 means the model is on the line. $$D_{opt}(N)$$ is the table, interpolated in log-log space:

```python
# Chinchilla Table 3 as (parameters, tokens) pairs; d_opt_for_n
# interpolates it log-log for a model of N parameters
multiple = D / d_opt_for_n(N)

# LLaMA 7B (6.7B on 1T):       d_opt = 137B  -> x 7.3
# Llama 3 8B (8B on 15T):      d_opt = 164B  -> x 92
# Chinchilla (70B on 1.4T):    d_opt = 1.56T -> x 0.90
```
{: file="Python, written for this post" }

The large models first, up to early 2024:

![The map with only the large dense models, each with its multiple of the line D ~ 20 x N. Far below the line: GPT-3 at 0.08, Gopher at 0.05 and PaLM 540B at 0.07. On the line or just above it: Chinchilla at 0.90, LLaMA 65B at 0.96, Llama 2 70B at 1.28 and DeepSeek LLM 67B at 1.33.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/record-large.png)
_The large models. The three from 2020 to early 2022 are far below the line; the four after them are close to it._

Then the small and mid-size models, added to the same map:

![The full map of published models, parameters from 1B to 1T against training tokens from 100B to 100T, with the line D ~ 20 x N and parallel lines at 10 and 100 times it. GPT-3, Gopher and PaLM 540B are far below the line; Chinchilla, LLaMA 65B, Llama 2 70B and DeepSeek LLM 67B are on or just above it; small models from 1B to 10B, among them Llama 3 8B, Gemma, phi-3 and several Chinese models, sit 7 to about 175 times above it.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/record-map.png)
_The full record, with the small open models of 1 to 10 billion parameters in the shaded band. Parameters and tokens as published; multiples of the line are my computation._

A caveat before the numbers: these are tokens processed. Tokenizers differ, repeated data counts again, and some runs include images or learn from a teacher model. Read the multiples as orders of magnitude, not as a ranking.

| Model | Parameters | Tokens | Multiple of the line |
|---|---|---|---|
| [GPT-3](https://arxiv.org/abs/2005.14165v4) (2020) | 175B | 300B | 0.08 |
| [Gopher](https://arxiv.org/abs/2112.11446v2) (2021) | 280B | 300B | 0.05 |
| [Chinchilla](https://arxiv.org/abs/2203.15556v1) (2022) | 70B | 1.4T | 0.90 |
| [LLaMA 65B](https://arxiv.org/abs/2302.13971v1) (2023) | 65B | 1.4T | 0.96 |
| [Llama 2 70B](https://arxiv.org/abs/2307.09288v2) (2023) | 70B | 2T | 1.3 |
| [DeepSeek LLM 67B](https://arxiv.org/abs/2401.02954v1) (2024) | 67B | 2T | 1.3 |
| [Llama 3.1 405B](https://arxiv.org/abs/2407.21783) (2024) | 405B | 15.6T | 1.8 |
| [LLaMA 7B](https://arxiv.org/abs/2302.13971v1) (2023) | 6.7B | 1T | 7 |
| [Llama 2 7B](https://arxiv.org/abs/2307.09288v2) (2023) | 7B | 2T | 14 |
| [Gemma 7B](https://arxiv.org/abs/2403.08295) (2024) | 8.5B | 6T | 34 |
| [Phi-3 mini](https://arxiv.org/abs/2404.14219v4) (2024) | 3.8B | 3.3T | 43 |
| [Llama 3 8B](https://ai.meta.com/blog/meta-llama-3/) (2024) | 8B | over 15T | about 92 |

Three groups stand out. The large models up to early 2022 sit far below the line, at less than a tenth of the prescribed tokens. The largest model of each early Llama generation, and DeepSeek's first dense model, sit on it or just above. And the small models sit far above it: among the open models of 1 to 10 billion parameters since 2023 that state a definite token count, even the lowest is about seven times the line.

The Llama dots also line up in horizontal rows. Llama 2 uses 2 trillion tokens for every size from 7 to 70 billion parameters. Llama 3 uses about 15 trillion for the 8 and 70 billion models, and the 405 billion model that followed got about the same. Once the token count is fixed for the whole family, tokens per parameter simply follows from the model's size, and the smaller the model, the further above the line it lands.

![The same map with the Llama families highlighted. Llama 2 7B, 13B and 70B sit in a horizontal row at 2 trillion tokens, at 14, 7.4 and 1.28 times the line. Llama 3 8B, Llama 3 70B and Llama 3.1 405B sit in a row at about 15 trillion, at about 92, about 9.6 and 1.8 times the line.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/llama-rows.png)
_One token count per family gives horizontal rows. Only the largest size of each family comes near the line._

Which brings back the question the law seemed to settle. If twenty tokens per parameter is compute-optimal, why give a small model ninety times that?

## What the law leaves out: serving

Meta gives the reason itself:

> "Larger models can match the performance of these smaller models with less training compute, but smaller models are generally preferred because they are much more efficient during inference."
>
> Meta, [Introducing Meta Llama 3](https://ai.meta.com/blog/meta-llama-3/), April 2024
{: .prompt-info }

Why does inference come into a question about training? Because the size of a model is decided when you train it, and you pay for that size again on every token it ever serves. The law does not see that cost. It asks one thing: for a fixed amount of *training* compute, which model has the lowest loss? The first LLaMA paper said so in 2023, about the objective of the scaling laws:

> "However, this objective disregards the inference budget, which becomes critical when serving a language model at scale. In this context, given a target level of performance, the preferred model is not the fastest to train but the fastest at inference [...]"
>
> [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971v1), Meta, 2023
{: .prompt-info }

So ask the question the other way round. Fix the quality you need and ask what it costs in total. Many models reach the same loss: a larger one gets there on fewer tokens, a smaller one needs more tokens and so trains for longer. Training costs six operations per parameter per token; serving runs only the forward pass, so two:

$$ C_{total} = 6\,N\,D_{train} + 2\,N\,D_{infer} $$

Here $$D_{train}$$ is the number of training tokens and $$D_{infer}$$ is the number of tokens the model serves over its life.

```python
def total_flops(N, D_train, D_infer):
    # training: 6 per parameter per token;
    # serving: forward pass only, 2 per parameter per token
    return 6 * N * D_train + 2 * N * D_infer
```
{: file="Python, written for this post" }

A 2024 ICML paper, [*Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*](https://arxiv.org/abs/2401.00448v3), projects cases like this from a fitted loss formula. Take one of its cases: you expect to serve 10 trillion tokens. The table below walks along one curve of equal predicted loss, using the constants that paper uses. The 70B row is the model that is cheapest to train, which is the law's choice.

| Parameters | Training tokens | Training FLOPs | Serving FLOPs | Total |
|---|---|---|---|---|
| 150B | 2.3T | 2.07e24 | 3.00e24 | 5.07e24 |
| 70B | 4.26T | 1.79e24 | 1.40e24 | 3.19e24 |
| 41.6B | 7.92T | 1.98e24 | 8.32e23 | 2.81e24 |
| 30B | 13.4T | 2.42e24 | 6.00e23 | 3.02e24 |
| 15B | 84.9T | 7.64e24 | 3.00e23 | 7.94e24 |

The 41.6B model needs almost twice the data and costs about a tenth more to train. It costs about 40 percent less to serve, and in total it is 12 percent cheaper for the same predicted loss. Go smaller still and the training cost takes over again. These are projections from a fitted formula, not trained models, and the rows other than the two the paper prints are my computation with its constants.

![Left: the formula total = 6 N D_train + 2 N D_infer with its code. Right: the map with an amber curve of equal predicted loss running from large models on few tokens to small models on many tokens; a blue ring marks the cheapest model to train, 70B on 4.26T, and a second point further up the curve marks 41.6B on 7.92T. Below, two stacked bars compare training plus serving cost: 3.19e24 against 2.81e24 FLOPs, 12 percent less.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/serving-curve.png)
_One curve of equal predicted loss. The law picks the point that is cheapest to train; the total picks a smaller model._

Counted in dollars instead of operations, the paper's best choice for this case is a still smaller model at roughly half the bill, under its assumption that generating tokens uses the hardware far below its peak.

So the real question is not how long to train. It is how small a model you can make good enough, because the smaller one is cheaper on every token it serves. The trade has three sides: quality, training cost and serving cost.

### Does more data keep paying?

That trade only works if a small model keeps improving while you keep feeding it. The law's own formula says it does, with diminishing returns. Hold $$N$$ fixed and only the data term $$B / D^{\beta}$$ can shrink. It shrinks more slowly with every token, and the loss can never go below the floor $$E + A / N^{\alpha}$$ set by the model's size.

Put an 8 billion parameter model into the refitted formula:

```python
REFIT = dict(E=1.8172, A=482.01, alpha=0.3478, B=2085.43, beta=0.3658)

loss(8e9, 160e9, **REFIT)    # 2.157 at 20 tokens per parameter
loss(8e9, 1.6e12, **REFIT)   # 2.062 at 200
loss(8e9, 15e12, **REFIT)    # 2.022 at 1,875 (Llama 3 8B's count)
# floor for an 8B model, E + A / N**alpha: 1.990
```
{: file="Python, written for this post" }

The first ten times more data takes off about a tenth of a unit of loss. Almost ten times more again takes off four hundredths. At that point the formula puts the 8B model level with a compute-optimal model of about 34 billion parameters, for five and a half times the training compute. In return, every token served costs about a quarter. This is my projection, far outside the range where the formula was fitted, so take the shape from it and not the digits.

What the labs report points the same way:

> "[...] while the Chinchilla-optimal amount of training compute for an 8B parameter model corresponds to ~200B tokens, we found that model performance continues to improve even after the model is trained on two orders of magnitude more data. Both our 8B and 70B parameter models continued to improve log-linearly after we trained them on up to 15T tokens."
>
> Meta, [Introducing Meta Llama 3](https://ai.meta.com/blog/meta-llama-3/), April 2024
{: .prompt-info }

The [Gemma 2 report](https://arxiv.org/abs/2408.00118v3) describes its small models as trained on "more than 50x the compute-optimal quantity predicted by the theory" (those models also learn from a larger model's predictions, which changes what each token teaches). Over-training is the law's diminishing returns, accepted on purpose. It pays off only when it lets you serve a smaller model at the quality you need.

## Who says they sized a model by a law?

Two labs, each about specific models at specific dates.

**Google, Gemini 1.0 (December 2023).** Hoffmann et al. is the Chinchilla paper, and Touvron et al. the first LLaMA paper:

> "The number of tokens used to train the largest models were determined following the approach in Hoffmann et al. (2022). The smaller models are trained for significantly more tokens to improve performance for a given inference budget, similar to the approach advocated in Touvron et al. (2023a)."
>
> [Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/abs/2312.11805v5), Google, 2023
{: .prompt-info }

Earlier that year the [PaLM 2 report](https://arxiv.org/abs/2305.10403v3) repeated the experiment and found again that "D and N should grow in equal proportions as the FLOPs budget increases". Neither report publishes the sizes or token counts of its released models, so they cannot be placed on the map.

**Meta, Llama 3.1 405B (July 2024).** This is the case we can follow, because the [paper](https://arxiv.org/abs/2407.21783v3) shows its steps:

1. Start from a compute budget: $$3.8 \times 10^{25}$$ FLOPs.
2. Do not take Chinchilla's table. Run the same U-shaped experiment on small budgets and fit your own line.
3. Extend the fit to the full budget. Meta reports that it suggests about 402 billion parameters on 16.55 trillion tokens.
4. Build 405 billion and train on 15.6 trillion tokens.

That is about 40 tokens per parameter, twice the rule. Chinchilla's table at the same budget would have asked for a larger model on less data, about 547 billion parameters on 11.6 trillion tokens by my interpolation.

![Left: a five-step ladder for Llama 3.1 405B: budget 3.8e25 FLOPs, own equal-compute experiment, the fit's projection of 402B parameters on 16.55T tokens, as trained 405B on 15.6T, and the ratio 38.5 tokens per parameter. Right: the map zoomed to the upper right with the budget line, Meta's reported projection, the model as trained beside it, and Chinchilla's table at the same budget lower on the line at 547B on 11.6T.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/llama-405b.png)
_Llama 3.1 405B step by step, and what Chinchilla's table would have chosen on the same budget._

Meta notes why the choice is forgiving: the curves "become flatter around the minimum as the compute budget increases". In the Gopher-budget example above, moving a factor of four in model size in either direction changes the predicted loss by about 0.02, on a loss of about 2.

Both statements are about those models at those dates. They do not say what either lab does today. And not every family's largest model is near the line: the largest Gemma 2, at 27 billion parameters, is about 22 times above it.

## Mixture of experts: which N?

A mixture-of-experts model uses only part of its parameters for each token. [DeepSeek-V3](https://arxiv.org/abs/2412.19437v2) has 671 billion parameters in total and 37 billion active per token. Which $$N$$ goes into the law?

For compute, count the active ones, since they do the arithmetic:

```python
train_flops(37e9, 14.8e12)   # DeepSeek-V3 on active parameters: 3.3e24
```
{: file="Python, written for this post" }

The research papers that fit scaling laws for these models ([1](https://arxiv.org/abs/2402.07871v1), [2](https://arxiv.org/abs/2501.12370v3), [3](https://arxiv.org/abs/2502.05172v2)) do the same, and the dense twenty-to-one rule does not carry over to them. On active parameters DeepSeek-V3 sits at 400 tokens per parameter, far above the line.

Counted on *total* parameters it lands on the line, and so do seven other very large models, among them Kimi K2, Ling-1T and DeepSeek-V4-Pro:

![The map from 10B to 2T parameters with mixture-of-experts models placed by their total parameters. Close to the line: Hunyuan-Large, Qwen3-Coder 480B, A.X K1, Hunyuan-TurboS, DeepSeek-V3, Ling-1T, Kimi K2 and DeepSeek-V4-Pro. Above it: GLM-4.5, MiniMax-M2, DeepSeek-V4-Flash at 5.3 times and Qwen3-235B at 7.3 times. A band marks 10 to 20 trillion tokens, which the line reaches at 470 billion and 940 billion parameters. DeepSeek-V3 is also shown at its 37 billion active parameters, far above the line.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/moe-large.png)
_The very large models, placed by total parameters. Eight of the 56 in my count are within 0.7 to 1.4 times the line, all of them above 380 billion parameters. The green band, 10 to 20 trillion tokens, is a common range and not a limit: several models are above it._

That looks like a rule, but it is mostly arithmetic: the token count hardly depends on the size. Here are the 26 large models of 2025 and 2026 in my count, from smallest to largest:

![A chart with one row per model: total parameters, active parameters, release month, a bar for its pretraining tokens, and its multiple of the Chinchilla law on total and on active parameters. Two rows from 2024 for reference: Llama 3.1 405B at 15.6T and DeepSeek-V3 at 14.8T. Then 26 mixture-of-experts models of 2025 and 2026 from Solar Open (102B total, 20T tokens) to DeepSeek-V4-Pro (1.6T total, 33T tokens). The bars show no trend with size; their median is 20T and the middle half runs from 15.6T to 26.5T. Blue marks for the tokens the law asks for grow steadily from about 2T to 34T, and meet the bars only near the largest models. On active parameters every model is 9.9 to 160 times the law.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/large-models-tokens.png)
_Bars: tokens as published. Blue marks: tokens the Chinchilla law asks for at that total size. The bars do not grow with the model; the marks do. Only models that publish both counts can be shown, so most closed models are missing._

**Counted on active parameters, every one of these 26 models is far past the law: from about 10 to 160 times, typically about 40.** That does not mean they were trained 40 times too long. The law was fitted on dense models, which use every parameter for every token. Here the active parameters set the compute per token, but what the model learns is spread over all of its experts.

The typical large model is trained on about 20 trillion tokens, and half of them fall between about 16 and 26 trillion. The line asks for that many tokens at roughly 0.7 to 1.2 trillion total parameters, so models near that size land on it. The [Ling family](https://arxiv.org/abs/2510.22115v2) shows it: three sizes on one budget of 20 trillion tokens, with the largest on the line and the smallest sixty times above it. No report says that ratio was the goal.

![Left: a count card: 56 mixture-of-experts models trained from scratch publish both counts; 8 are within 0.7 to 1.4 times the line on total parameters, all above 380B total; the median of all 56 is 5.3 times the line. Right: the map with a band from 10T to 20T tokens that crosses the line between 470B and 940B parameters, and the three Ling 2.0 models in a row at 20T tokens: Ling-mini 16B, Ling-flash 103B at x 8.9, and Ling-1T on the line.](/assets/images/scaling-laws-does-anyone-still-train-by-the-rule/moe-which-n.png)
_One token budget, three sizes: only the largest lands on the line. Comparisons against the dense line are my computation._

What the total does cost is memory. Every expert has to be loaded to serve the model, even though each token uses only a few.

## What the map does not count

Every token count on the map is pretraining: predicting the next token of text. Reasoning models add a stage after that, reinforcement learning, where the model is trained on its own attempts at problems whose answers can be checked. The scaling laws in this post say nothing about that stage.

Few labs have published what it cost. The clearest figure is from DeepSeek: 147 thousand GPU-hours for [R1](https://www.nature.com/articles/s41586-025-09422-z), about five percent of what it took to train V3, the model underneath it. [OpenAI says](https://openai.com/index/introducing-o3-and-o4-mini/) o3 pushed "an additional order of magnitude in both training compute and inference-time reasoning" over o1, and [xAI describes](https://x.ai/news/grok-4) Grok 4's reinforcement learning as "at pretraining scale"; neither gives a number. For how to split that compute between model size and data there is no published rule. A [2025 study of scaling reinforcement learning](https://arxiv.org/abs/2510.13786v1) names such laws as future work.

So the map covers the stage with published numbers, and it is silent on the stage that labs say they are now scaling.

## Three answers

**What does the law say?** For the lowest loss on a fixed *training* budget, grow the model and the data together. Later replications agree.

**Where does twenty come from?** From a table in the Chinchilla paper, divided out, not from its formula. The refitted formula now agrees with the table, with a wide range around it.

**Who trained by it?** Two labs say they sized specific models by a scaling law: Google for Gemini 1.0 in 2023, and Meta for Llama 3.1 405B in 2024, with its own fit. Chinchilla and the largest Llama of each generation up to that one land between 20 and 40 tokens per parameter. Small models train far past it, and several reports say that is on purpose. For the large mixture-of-experts models of 2025 and 2026, the token count says more than the ratio: typically about 20 trillion, whatever the size.

Two things this post did not ask. All of it is pretraining, not what comes after. And $$C = 6ND$$ counts the arithmetic of a run; how long that takes on real hardware is a separate question, and the subject of the next part.

As for the rule: if I had to plan a run, I would not start from twenty tokens per parameter. I would start from two other numbers. How many tokens will this model serve, and what quality does it need?

## Sources

- *Scaling Laws for Neural Language Models* (OpenAI, 2020): [arXiv 2001.08361v1](https://arxiv.org/abs/2001.08361v1)
- *Training Compute-Optimal Large Language Models* (the Chinchilla paper, DeepMind, 2022): [arXiv 2203.15556v1](https://arxiv.org/abs/2203.15556v1), Table 3, equations 2 and 4
- *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* (2024): [arXiv 2406.19146v4](https://arxiv.org/abs/2406.19146v4)
- *Chinchilla Scaling: A replication attempt* (Epoch AI, 2024): [arXiv 2404.10102v2](https://arxiv.org/abs/2404.10102v2)
- *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws* (2024): [arXiv 2401.00448v3](https://arxiv.org/abs/2401.00448v3), Table 2
- *Problems with Chinchilla Approach 2* (2026): [arXiv 2603.22339v3](https://arxiv.org/abs/2603.22339v3)
- Model reports: [GPT-3](https://arxiv.org/abs/2005.14165v4), [Gopher](https://arxiv.org/abs/2112.11446v2), [PaLM](https://arxiv.org/abs/2204.02311v5), [LLaMA](https://arxiv.org/abs/2302.13971v1), [Llama 2](https://arxiv.org/abs/2307.09288v2), [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783v3) (section 3.2.1), [Meta's Llama 3 announcement](https://ai.meta.com/blog/meta-llama-3/) (April 2024), [Gemini 1.0](https://arxiv.org/abs/2312.11805v5), [PaLM 2](https://arxiv.org/abs/2305.10403v3), [Gemma 2](https://arxiv.org/abs/2408.00118v3), [Phi-3](https://arxiv.org/abs/2404.14219v4), [DeepSeek LLM](https://arxiv.org/abs/2401.02954v1), [DeepSeek-V3](https://arxiv.org/abs/2412.19437v2)
- Also on the map: [Megatron-Turing NLG](https://arxiv.org/abs/2201.11990), [Gemma](https://arxiv.org/abs/2403.08295), [Ling 2.0](https://arxiv.org/abs/2510.22115v2)
- Large models of 2025 and 2026 in the token chart: [Solar Open](https://arxiv.org/abs/2601.07022v1), [Ling 2.0](https://arxiv.org/abs/2510.22115v2), [Llama 4](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama4/MODEL_CARD.md), [Nemotron 3 Super](https://arxiv.org/abs/2604.12374v1), [dots.llm1](https://arxiv.org/abs/2506.05767v1), [Step 3.5 Flash](https://arxiv.org/abs/2602.10604v2), [MiniMax-M2](https://arxiv.org/abs/2605.26494v2), [Qwen3](https://arxiv.org/abs/2505.09388v1), [K-EXAONE](https://arxiv.org/abs/2601.01739v2), [Nex N3-266B](https://arxiv.org/abs/2612.19608v1), [DeepSeek-V4](https://arxiv.org/abs/2606.19348v1), [Ling-Plus](https://arxiv.org/abs/2503.05139v2), [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780v2), [Motif 3](https://arxiv.org/abs/2608.09119v1), [GLM-4.5](https://arxiv.org/abs/2508.06471v1), [Trinity Large](https://arxiv.org/abs/2602.17004v1), [Qwen3-Coder](https://qwenlm.github.io/blog/qwen3-coder/), [A.X K1](https://arxiv.org/abs/2601.09200v5), [Nemotron 3 Ultra](https://arxiv.org/abs/2606.15007v1), [Hunyuan-TurboS](https://arxiv.org/abs/2505.15431v3), [LongCat-Flash](https://arxiv.org/abs/2509.01322v2), [GLM-5](https://arxiv.org/abs/2602.15763v2), [Kimi K2](https://arxiv.org/abs/2507.20534v2)
- Mixture-of-experts scaling laws: [arXiv 2402.07871v1](https://arxiv.org/abs/2402.07871v1), [arXiv 2501.12370v3](https://arxiv.org/abs/2501.12370v3), [arXiv 2502.05172v2](https://arxiv.org/abs/2502.05172v2)
- Reinforcement learning stage: [DeepSeek-R1 in Nature](https://www.nature.com/articles/s41586-025-09422-z) (supplement), [OpenAI on o3](https://openai.com/index/introducing-o3-and-o4-mini/), [xAI on Grok 4](https://x.ai/news/grok-4), [ScaleRL](https://arxiv.org/abs/2510.13786v1)

The code blocks were written for this post. They are plain arithmetic on published constants; every number in a code comment above was printed by running them. Loss values are predictions of a fitted formula, not measured losses of the models named.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells; let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
