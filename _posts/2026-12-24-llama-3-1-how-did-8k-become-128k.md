---
title: "Llama 3.1: How Did 8K Become 128K?"
date: 2026-12-24 17:00:00 -0800
description: "Llama 3.1 reads 131,072 tokens with the block of Llama 3, which was trained on 8,192. How rotary positions (RoPE) work, one score at a time and then in Meta's code; why a model trained at 8K falls apart right after it; the one function Llama 3.1 adds to slow the slow rotations; what our runs on the released weights say about the speeds versus the training; and the layout mistake that survives a quick check when weights are ported."
categories: [Machine Learning, Model Architectures]
tags: [model-architectures, llama-3, transformers, attention, llm]
math: true
image:
  path: /assets/images/llama-3-1-how-did-8k-become-128k/hero.png
  alt: "Llama 3.1: how did 8K become 128K? A dial with 64 hands, turned by position, above a ruler of context lengths drawn to scale: 8,192 tokens for Llama 3 and 131,072 for Llama 3.1."
---

> **The series: The Evolution of Model Architectures**
> 1. [GPT-2: How Much of the Transformer Is Attention?](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/)
> 2. [BERT: How Does a Model Read in Both Directions?](/2026/12/bert-how-does-a-model-read-in-both-directions/)
> 3. [Llama 3: How Much Can a Dense Model Do?](/2026/12/llama-3-how-much-can-a-dense-model-do/)
> 4. Llama 3.1: How Did 8K Become 128K? (this post)
>
> Videos: [The Evolution of Model Architectures playlist](https://www.youtube.com/playlist?list=PLMq0mLmm2bto). All posts: [posts tagged model-architectures](/tags/model-architectures/).
{: .prompt-info }

{% include embed/youtube.html id='wIvhu2k0l4Q' %}

Llama 3 was trained to read 8,192 tokens. Llama 3.1, three months later, reads 131,072, sixteen times more, with the same transformer block. Give Llama 3 a text of sixteen thousand tokens and it predicts well up to position 8,192 and falls apart right after it. Llama 3.1 on the same text shows no change at that point.

![The next-token loss of two models over 16,384 tokens of a public-domain novel, in 16 buckets. Llama 3 8B stays near 2 up to the marker at 8,192, the end of its training length, then climbs to between 6 and 7. Llama 3.1 8B stays near 2 over the whole range. Perplexity before and after 8,192: Llama 3 8B from 7.9 to 550, Llama 3.1 8B from 7.9 to 7.1.](/assets/images/llama-3-1-how-did-8k-become-128k/cliff.png)

_The loss of every next token over 16,384 tokens of a novel, from our runs on the released weights. Llama 3 breaks where its training length ends; Llama 3.1 does not._

Nothing in the arithmetic stops Llama 3 at 8,192. Unlike GPT-2, it has no learned position table with a last row: its positions come from a formula that works for any length. What ends at 8,192 is the range of positions it saw in training. So this post answers two questions: how does the model know where each token is, and what had to change for it to know that sixteen times further?

It builds on the [GPT-2 post](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/) (the position table, the table of attention scores) and the [Llama 3 post](/2026/12/llama-3-how-much-can-a-dense-model-do/#positions-without-a-table), which showed Llama's position mechanism, rotary positions, in a few lines and left the explanation for here. The code is Meta's and Hugging Face's where it exists, and the measurements come from our runs on the released weights.

## The model in one picture

![The Llama 3.1 8B model drawn bottom to top as one column, each part named with its module in the code: text, the tokenizer (BPE, tiktoken), the token embedding tok_embeddings, then one block drawn out on its residual stream inside a frame marked x 32: RMSNorm attention_norm and grouped-query attention (with a small rotary mark) on a branch that is added back to the stream, then RMSNorm ffn_norm and the SwiGLU feed-forward on a second branch, added back; above the block the final RMSNorm norm and the output layer output, then next-token logits. On the right, one line per stage: text is cut into tokens; each token becomes 4,096 numbers; rotary positions, to 131,072 tokens; each token is transformed alone; a score for each of 128,256 tokens.](/assets/images/llama-3-1-how-did-8k-become-128k/model.png)

_Llama 3.1 8B, bottom to top. It is the graph of Llama 3 8B: the same modules in the same order, 32 times._

### Three sizes

Llama 3.1 was released in three sizes. They share the block, the head width of 128, the 8 key/value heads, the vocabulary and the 131,072-token context, and all three use the rescaled rotary speeds described below. A larger model adds width, layers and query heads:

| | Llama 3.1 8B | Llama 3.1 70B | Llama 3.1 405B |
|---|---:|---:|---:|
| `dim` (model width) | 4,096 | 8,192 | 16,384 |
| `n_layers` | 32 | 80 | 126 |
| `n_heads` (query heads) | 32 | 64 | 128 |
| `n_kv_heads` (key/value heads) | 8 | 8 | 8 |
| feed-forward width | 14,336 | 28,672 | 53,248 |
| parameters | 8,030,261,248 | 70,553,706,496 | 405,853,388,800 |
| weights in bfloat16 | 15 GiB | 131 GiB | 756 GiB |
| cache per token | 131,072 B | 327,680 B | 516,096 B |
| cache at 131,072 tokens | 16 GiB | 40 GiB | 63 GiB |
| QuALITY (long documents) | 81.0 | 90.5 | 95.2 |
| InfiniteBench En.MC (whole books) | 65.1 | 78.2 | 83.4 |

_Architecture from Meta's published arguments (meta-llama/llama-models at 0e0b8c5). Parameter counts, weight sizes and cache sizes are computed from them; the 8B count equals its checkpoint's metadata. The last two rows are the paper's Table 21, for the post-trained models. Meta's list also has a 405B variant with 16 key/value heads; this column is the one with 8._

Since the head width and the number of key/value heads do not change, the cache per token grows only with the number of layers. At full context one sequence takes 16 GiB on the 8B model, more than its weights, and 63 GiB on the 405B.

The rest of this post uses the 8B model, the one we ran.

### Next to Llama 3

Put the 8B models of the two releases side by side and every number of the architecture is the same (the 70B pair matches in the same way, and the 405B exists only in 3.1):

| | Llama 3 8B | Llama 3.1 8B |
|---|---:|---:|
| layers, width, heads | 32, 4,096, 32 (8 key/value) | the same |
| parameters | 8,030,261,248 | the same |
| base of the rotary speeds | 500,000 | 500,000 |
| rotary speeds rescaled | no | yes, by up to 8 |
| context | 8,192 | 131,072 |

Meta's published architecture arguments differ in one setting, `use_scaled_rope`, which rescales the rotary speeds (both are explained below). But the weights are not the same: each of the eight matrices we sampled differs between the two releases. So two things changed, the rotation speeds and the weights, and the [experiment below](#the-speeds-or-the-training) tries to tell their effects apart.

## How the model knows where a token is

### The score table, and what is missing from it

Attention computes one score for every query against every key. For a head of width 128 (the model width 4,096 over 32 heads), the score of the token at position $$m$$ reading the token at position $$n$$ is

$$
S(m, n) = \frac{Q[m] \cdot K[n]}{\sqrt{128}}
$$

where $$Q[m]$$ is the query vector of token $$m$$ and $$K[n]$$ the key vector of token $$n$$, 128 numbers each. Scores above the diagonal are then set to minus infinity (the causal mask), and a softmax along each row turns the rest into weights.

Nothing in that dot product knows $$m$$ or $$n$$. Our running example is one head in the first layer of the released model on a sentence of nine tokens, positions 0 to 8: `<|begin_of_text|>`, then "The transformer block is the reference design." With the position mechanism switched off, "block" at position 3 reading "The" at position 1 scores 7.20. It still scores 7.20 after the words are shuffled so that the two sit three apart, not two.

![A 9 by 9 table of attention scores for the sentence The transformer block is the reference design, with the rotation switched off: rows are the token that reads (m, the query), columns the token being read (n, the key); cells above the diagonal are blank, masked. The cell of block reading The is lit and reads 7.20. Beside it: wanted, the score may depend on m minus n, how many tokens back the key sits; an arc under the sentence from block back to The, 2 tokens back; and the requirement S(Q, K, m + c, n + c) = S(Q, K, m, n).](/assets/images/llama-3-1-how-did-8k-become-128k/score-table.png)

_The scores of one head in the first layer of Llama 3.1 8B with the rotation switched off. What is wanted is a score that also depends on how many tokens back the key sits._

What we want is that the score also depends on $$m - n$$, the number of tokens back from the query to the key. On the table that is a diagonal: the main diagonal is a token reading itself, the next one down is one token back, and so on. Stated as a requirement: keep the query and the key as they are, move both positions by the same amount, and the score must not change.

GPT-2 and BERT added a learned vector per position to each token, once, at the input. Llama adds nothing at the input. Before the scores are computed in each attention layer, every token's query and key are turned by an amount set by that token's position. This is the **rotary position embedding** (RoPE), from the RoFormer paper of 2021.

### Why a turn

The dot product of two arrows in a plane depends on their lengths and on the angle between them, and on nothing else. Turn one arrow and the dot product changes. Turn both by the same angle and it does not change at all. Rotary positions are built on that second fact.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/llama-3-1-how-did-8k-become-128k/why-a-turn-poster.png">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/why-a-turn.webm" type="video/webm">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/why-a-turn.mp4" type="video/mp4">
</video>

_Two arrows with fixed lengths (silent clip from the video). Turning one changes their dot product; turning both by the same angle leaves it where it was._

A single feature is one number and cannot be turned, but two features read as the x and y of an arrow can. So the 128 features of a query are taken two at a time and make 64 arrows, each in its own **plane**, numbered 0 to 63. The key is cut into the same 64 planes. Which two features share a plane is only a convention: the figures and the sketch in this post pair feature $$j$$ with feature $$j + 64$$, as the Hugging Face copy of the weights does, and Meta's code pairs neighbours ([both below](#two-ways-to-write-the-turn-and-two-layouts)). Turning an arrow $$(x, y)$$ by an angle $$a$$ is

$$
x' = x\cos a - y\sin a, \qquad y' = x\sin a + y\cos a
$$

Since a dot product of two 128-vectors is the sum of 64 dot products of 2-vectors, every score is a sum of 64 contributions, one per plane, each depending only on the two arrows in that plane.

![One query and one key of 128 numbers, each drawn as two halves so that feature j sits above feature j + 64; the two together are one arrow, and the 64 arrows are drawn on 64 small dials, plane 0 to plane 63, each holding the query's arrow and the key's arrow. On the right the turn formula, x' = x cos(a) - y sin(a), y' = x sin(a) + y cos(a), with its two lines of PyTorch, and the shapes Q [9, 128], K [9, 128], S [9, 9].](/assets/images/llama-3-1-how-did-8k-become-128k/planes.png)

_One query and one key, each cut into 64 arrows, one per plane._

### Turn by position

Each plane has a **speed** $$w_j$$: a fixed angle per position, in radians per token. It is the same for every token and it is never trained. Plane 0 turns by 1 radian per token, plane 1 by 0.81, and each later plane is slower; the formula comes in the next section. The rule is about vectors, not about scores: the query and the key of the token at position $$p$$ are turned, in plane $$j$$, by the angle $$p \times w_j$$. That is done once per vector, and then the table is computed exactly as before.

Now take the cell where "block" (token 3) reads "The" (token 1) and look at one plane. The query's arrow was turned by $$3 w$$ and the key's by $$1 w$$. No length changed. The angle between the two arrows, measured from the key's to the query's, grew by $$3w - 1w = 2w$$. For any cell,

$$
\text{angle after} = \text{angle before} + (m - n)\,w_j
$$

and so the score, with the turns in place, is

$$
S(m, n) = \frac{1}{\sqrt{128}} \sum_{j=0}^{63} \lvert Q[m, j]\rvert\,\lvert K[n, j]\rvert \cos\big(\alpha_j + (m - n)\,w_j\big)
$$

where $$Q[m, j]$$ and $$K[n, j]$$ are the two arrows in plane $$j$$ (each a pair of numbers, with $$\lvert\cdot\rvert$$ its length) and $$\alpha_j$$ is the angle between them before turning. The positions never appear on their own. The code never computes $$m - n$$ either: it only turns each vector by its own position, and the difference appears when the dot product is taken.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/llama-3-1-how-did-8k-become-128k/turn-by-position-poster.png">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/turn-by-position.webm" type="video/webm">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/turn-by-position.mp4" type="video/mp4">
</video>

_Plane 0 of one real cell (silent clip, sped up). The query's arrow is turned by 3 times the speed, the key's by 1 times the speed, and the angle between them grows by 2 times the speed. Plane 0 turns one radian (57.3 degrees) per token, so the contribution goes from 0.40 to -0.08._

Two quantities are easy to mix up here. The distance is counted in tokens, and it is the same in every plane. The change in angle is the distance times the plane's speed, so the same cell changes by 2 radians in plane 0 and by 1.63 radians in plane 1, which is slower.

The requirement from the start of this section now holds. Give both tokens positions a thousand higher, and both arrows get the same extra turn:

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/llama-3-1-how-did-8k-become-128k/shift-both-poster.png">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/shift-both.webm" type="video/webm">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/shift-both.mp4" type="video/mp4">
</video>

_The same query and key at positions 1,003 and 1,001 (silent clip). Both arrows spin a long way and stop with the same angle between them, so the contribution is the same._

Here is all of it as a sketch that runs, with the requirement checked at the end:

```python
import math
import torch

T, d = 9, 128                        # tokens, head width
Q = torch.randn(T, d)                # one query per token (one head)
K = torch.randn(T, d)                # one key per token


def speeds(base=500000.0, d=128):
    j = torch.arange(d // 2).float()         # plane number 0 .. 63
    return 1.0 / base ** (2 * j / d)         # [64] radians per token


def turn(x, pos, w):
    # x: [T, 128] = [tokens, head width]; plane j holds features j, j + 64
    a = pos[:, None].float() * w[None, :]    # [T, 64] = [tokens, planes]:
    #                                          angle = position x speed
    x1, x2 = x[:, :64], x[:, 64:]            # the x and y of each arrow
    return torch.cat([x1 * a.cos() - x2 * a.sin(),      # new x
                      x1 * a.sin() + x2 * a.cos()],     # new y
                     dim=-1)


def scores(Q, K, pos, w):
    # turn every query and key by its own position, then the usual table:
    # [T, T] = [token that reads, token being read]
    return turn(Q, pos, w) @ turn(K, pos, w).T / math.sqrt(d)


w = speeds()
pos = torch.arange(T)                        # 0 .. 8
S = scores(Q, K, pos, w)
S_far = scores(Q, K, pos + 1000, w)          # every position + 1000
print((S - S_far).abs().max())               # 3.1e-05: float rounding
```

_PyTorch written for this post and run with PyTorch 2.10.0 on random vectors. In the same run, the angle in plane 0 of cell (3, 1) changes by exactly 2 radians and no vector changes length._

### Why 64 different speeds

The speeds come from one formula and one number in the config, the base (`rope_theta`, 500,000 in Llama 3):

$$
w_j = \frac{1}{\text{base}^{\,2j/128}}, \qquad j = 0, \dots, 63
$$

Plane 0 turns by exactly one radian per token, and each plane after it is about 81% as fast as the one before, down to a few millionths of a radian per token in plane 63. It is the same kind of ladder as the sine waves of the 2017 transformer.

Why not one speed? Freeze a query and a key and slide the distance between them. Each plane's contribution is then a wave in the distance, and plane 0 repeats every 6.3 tokens. If all 64 planes had that speed, their sum would be one wave of that length: whatever the model learned, the score would repeat about every six tokens, and a key two tokens back would look almost like one eight or fourteen back. With different speeds the waves have different lengths, and their sum can have a shape that does not repeat.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/llama-3-1-how-did-8k-become-128k/distance-slide-poster.png">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/distance-slide.webm" type="video/webm">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/distance-slide.mp4" type="video/mp4">
</video>

_One query and one key of the released model, frozen, with only the distance between them changing (silent clip, sped up). The score starts at 7.20, peaks two tokens back and falls away in ripples._

![The score of block reading The against the distance between them, 0 to 64 tokens back, from the released model: the whole score starts at 7.2, peaks two tokens back and falls in ripples. The curve is split in two: the fast planes 0 to 34 carry all of the shape (from 1.6 to 10.7); the slow planes 35 to 63 are a flat line (-1.90 to -1.92). Below, single planes on the same axis: plane 0 repeats every 6.3 tokens, plane 12 every 73.6 tokens, plane 40 is flat here (about 183,000 tokens).](/assets/images/llama-3-1-how-did-8k-become-128k/distance-curve.png)

_The same curve split in two. The fast planes carry the shape; over 64 tokens the slow planes have barely turned and act as a plain dot product._

So the planes do different jobs. The model learns its queries and keys with the turns already in place, and it can put a match that should depend sharply on distance into fast planes and a match that should hold at any distance into slow ones. In the cell above, switching the rotation on moves the score from 7.20 to 8.79, and almost all of that change comes from planes 0 to 28; the slowest planes barely move over two tokens. (The measurements in this section are from Llama 3.1, so they use its rescaled speeds, described further down; the fast planes are the same in both models.)

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/llama-3-1-how-did-8k-become-128k/rotation-on-poster.png">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/rotation-on.webm" type="video/webm">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/rotation-on.mp4" type="video/mp4">
</video>

_The same cell on the released Llama 3.1 8B weights, with the rotation switched on (silent clip): 64 contributions that add up to the score. At a distance of two tokens only the fast planes move, and the sum goes from 7.20 to 8.79._

![The speeds of the 64 planes as a table, in radians per token. From the config: rope_theta = 500000, the base, and head_dim = 128, so 64 planes. The formula w_j = 1 / base^(2j / 128) and Meta's line that computes it. Two columns of values, Llama 3 (the formula as written) and Llama 3.1 (after rescaling): planes 0 to 3 are 1.0000, 0.8146, 0.6636, 0.5406 in both; plane 40 is 0.00027425 against 0.00003428; plane 63 is 0.000002455 against 0.0000003069.](/assets/images/llama-3-1-how-did-8k-become-128k/speeds.png)

_The speeds, from the config and one line of code. Llama 3.1 starts from the same numbers and then slows the slow ones, as shown further down._

## The code

Meta's code does this in four operations:

```python
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    # dim = 128 (head width), end = 2 x max_seq_len, theta = 500000 (base)
    # 1. the 64 speeds, radians per token: [64] = [planes];
    #    arange(0, dim, 2) is 2j for the planes j = 0 .. 63
    freqs = 1.0 / (
        theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)
    )
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    # 2. every position times every speed: [end, 64] = [positions, planes]
    #    of ANGLES. The name freqs is reused: from here on it means angles.
    freqs = torch.outer(t, freqs)
    # 3. each angle as cos + i sin, a complex number of length 1:
    #    [end, 64]; row p holds the turns for a token at position p
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def apply_rotary_emb(xq, xk, freqs_cis):
    # xq: [B, T, 32, 128] = [batch, tokens, query heads, head width]
    # xk: [B, T, 8, 128]  = [batch, tokens, key heads, head width]
    # read neighbouring features (0, 1), (2, 3), ... as one complex number:
    # [B, T, heads, 64] = [batch, tokens, heads, planes]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    # the caller passes rows start_pos .. start_pos + T - 1, so each
    # token meets the row of its own position: [T, 64] -> [1, T, 1, 64]
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    # 4. one complex multiplication turns all 64 arrows of every vector;
    #    queries and keys use the SAME table: same position, same turn
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
```

_meta-llama/llama3 at a0940f9, `llama/model.py` lines 49-54 and 65-75; the type annotations of `apply_rotary_emb` were dropped and the first line of `precompute_freqs_cis` re-wrapped to fit. Comments added for this post._

Multiplying $$x + iy$$ by $$\cos a + i\sin a$$ gives $$(x\cos a - y\sin a) + i\,(x\sin a + y\cos a)$$, which is the turn formula in compact form. Queries and keys stay real numbers; the complex type only stores each (x, y) pair and does the turn in one multiplication. The table is computed once for twice the maximum length, and the model takes the rows it needs.

Three things to notice. Only queries and keys are turned, not values. Nothing is added to the token's vector. And this runs in every one of the 32 layers, for every head. In generation nothing else changes: the new token's query is turned for its position, and every cached key was turned for its own position when it was stored.

### Two ways to write the turn, and two layouts

Hugging Face's code looks nothing like Meta's:

```python
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]      # features 0 .. 63
    x2 = x[..., x.shape[-1] // 2 :]      # features 64 .. 127
    return torch.cat((-x2, x1), dim=-1)  # (x, y) -> (-y, x) in each plane

# in apply_rotary_pos_emb; cos, sin: cosine and sine of the angle table,
# [T, 128], each angle repeated for both halves of the head
q_embed = (q * cos) + (rotate_half(q) * sin)
k_embed = (k * cos) + (rotate_half(k) * sin)
```

_huggingface/transformers at f441076, `models/llama/modeling_llama.py` lines 130-134 and 158-159 (dedented). Comments added for this post._

For one plane this is $$x\cos a - y\sin a$$ and $$y\cos a + x\sin a$$, the same turn written out in real arithmetic. So how the turn is written is one choice, and it does not matter. A second, separate choice is which features form a plane, and there the two do differ. Meta puts neighbours in one plane, features 0 and 1, 2 and 3. Hugging Face pairs each feature with the one half a head away, 0 with 64, 1 with 65.

When Meta's weights are converted to the Hugging Face format, the rows of the query and key matrices are therefore reordered inside each head so that partners stay partners:

```python
# permute for sliced rotary
def permute(w, n_heads, dim1=dim, dim2=dim):
    # w: [dim1, dim2], rows = output features, grouped by head.
    # inside each head: rows (0, 1, 2, 3, ...) -> (0, 2, 4, ..., 1, 3, 5, ...)
    return (w.view(n_heads, dim1 // n_heads // 2, 2, dim2)
            .transpose(1, 2).reshape(dim1, dim2))
```

_huggingface/transformers at f441076, `models/llama/convert_llama_weights_to_hf.py` lines 219-221, re-wrapped to fit; the first comment is the original's. It is applied to the query and key matrices only._

![A 2 by 2 card: how the turn is written, Meta complex multiplication, Hugging Face cosine and sine; which features form a plane, Meta neighbours (0, 1), (2, 3), Hugging Face the two halves (0, 64), (1, 65); the checkpoint has to match the second row only. Below, one head of 128 features with arcs joining partners in both layouts, and the rows of a query matrix reordered from 0 1 2 3 4 5 6 7 to 0 2 4 6 1 3 5 7 with partners staying linked.](/assets/images/llama-3-1-how-did-8k-become-128k/two-layouts.png)

_Two independent choices. Only the second, which features share a plane, has to match the checkpoint._

The reorder only moves rows, the same way for queries and keys, so every dot product keeps its value and nothing is retrained. With the rows in the order each expects, the two ways of writing the turn agree on a real query to float rounding.

## Why a model trained at 8K breaks

Rotary positions have no parameters and no learned table with a last row, but that does not make a model work at lengths it never trained on. Count how far each plane turns within 8,192 positions:

$$
\text{turns}_j = \frac{8192 \times w_j}{2\pi}
$$

With Llama 3's speeds, 35 planes sweep through at least one full turn, so training shows the model every angle they can take. The other 29 never get round. The slowest covers a third of one percent of its circle.

<video controls loop muted autoplay playsinline preload="metadata" width="100%" poster="/assets/images/llama-3-1-how-did-8k-become-128k/past-8k-poster.png">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/past-8k.webm" type="video/webm">
  <source src="/assets/images/llama-3-1-how-did-8k-become-128k/past-8k.mp4" type="video/mp4">
</video>

_What 8,192 positions of training show each plane, and what happens beyond (silent clip, sped up). The slow planes reach angles marked in red that training never showed them; by 131,072 they have swept 16 times their trained arc._

The slow planes are not a small part of the model: in our sample, those 29 hold about two thirds of a query's squared length. Past 8,192 they move on to angles the model has never seen, as the clip above shows. A 2023 paper on extending context windows (position interpolation, the first method below) showed how a sum of rotations can stay small inside the trained range and grow very large just beyond it, which is the likely cause of the cliff at the top of this post.

There are three known ways to extend the range. All of them slow the rotation down, so that a long text lands on angles the model already knows:

1. **Position interpolation**: slow every plane by the same factor. The fast planes then no longer separate neighbouring tokens the way the model learned.
2. **Raise the base**: this slows the slow planes more than the fast ones. Llama 3 already did this once, before training, when it went from 10,000 to 500,000.
3. **By parts** (the YaRN paper): leave the fast planes alone, slow the slowest fully, and blend in between.

![Three bar charts of the slowdown per plane for a context 8 times longer, plane 0 on the left to plane 63 on the right. 1, position interpolation: every bar at 8; plane 0 goes from 1 radian per position to 0.125, neighbours blur. 2, raise the base: a smooth ramp from 1 to 8. 3, by parts: 1 for the fast planes, a short ramp, 8 for the slow planes; fully slowed are exactly the 29 planes that never completed a turn, and 6 more are partly slowed. A quote from the YaRN paper: if the wavelength is much smaller than the context size, we do not interpolate.](/assets/images/llama-3-1-how-did-8k-become-128k/three-repairs.png)

_Three ways to slow the rotation. Llama 3.1's code matches the third; that it follows YaRN is our reading, since Meta's sources do not name it._

## What Llama 3.1 changes

The change is one function. In Meta's newer repository, `precompute_freqs_cis` calls `freqs = apply_scaling(freqs)` between its steps 1 and 2 when `use_scaled_rope` is set, so the 64 speeds are changed before the table of angles is built. It measures each plane's **wavelength**, the number of positions one full turn takes, and treats three ranges differently:

$$
\lambda_j = \frac{2\pi}{w_j}
$$

```python
def apply_scaling(freqs: torch.Tensor) -> torch.Tensor:
    # freqs: [64], the speeds, radians per token
    # Values obtained from grid search
    scale_factor = 8
    low_freq_factor = 1
    high_freq_factor = 4
    old_context_len = 8192  # original llama3 length

    low_freq_wavelen = old_context_len / low_freq_factor     # 8192
    high_freq_wavelen = old_context_len / high_freq_factor   # 2048

    wavelen = 2 * torch.pi / freqs       # [64] positions per full turn
    # slower than one turn per 8,192 positions: speed / 8 (29 planes)
    new_freqs = torch.where(wavelen > low_freq_wavelen,
                            freqs / scale_factor, freqs)
    # smooth: 1 at wavelength 2,048, 0 at 8,192
    smooth = ((old_context_len / wavelen - low_freq_factor)
              / (high_freq_factor - low_freq_factor))
    return torch.where(
        # between 2,048 and 8,192: a blend of the two rules (6 planes)
        (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen),
        (1 - smooth) * new_freqs / scale_factor + smooth * new_freqs,
        new_freqs,     # faster than 2,048 per turn: unchanged (29 planes)
    )
```

_meta-llama/llama-models at 0e0b8c5, `models/llama3/model.py` lines 45-62, with two lines re-wrapped to fit. The first comment and the one on `old_context_len` are the original's; the others were added for this post. Run on the 64 speeds with PyTorch 2.10.0: 29 unchanged, 29 slowed by exactly 8, and 6 blended, by 1.21 to 5.26._

The planes slowed by 8 are exactly the 29 that never completed a turn in training. Over 131,072 tokens they now sweep twice the arc they swept at 8,192, not sixteen times. The distance property survives, because in each plane the angle still grows by a fixed amount per position. But the same distance now gives a different score than it did, so the weights have to adapt.

![The 64 planes at position 131,071 with Llama 3.1's speeds, in three bands: seen every angle at 8K, keep (29); in between, blend (6); never completed a turn, divide by 8 (29). Bars show positions per turn on a log scale against lines at 2,048, 8,192 and 131,072. Below, the code of apply_scaling and the formula wavelength = 2 pi / speed.](/assets/images/llama-3-1-how-did-8k-become-128k/apply-scaling.png)

_`apply_scaling` on the 64 planes: keep the 29 with a wavelength under 2,048 positions, divide the 29 slowest by 8, blend the six between._

Why 8, for a context 16 times longer? The code's only comment is that the values come from a grid search, and the Llama 3 paper does not mention this rescaling at all; it appears only in the code and the configs.

## The speeds, or the training?

Which of the two made long context work? The paper does not test it, but with both sets of released weights we can, up to 16,384 tokens. Each model is run with each set of speeds on the same text, and the table gives the mean next-token loss before and after position 8,192:

| weights | speeds | before 8,192 | after 8,192 |
|---|---|---:|---:|
| Llama 3 | Llama 3 (released) | 2.07 | 6.31 |
| Llama 3 | Llama 3.1 | 2.19 | 2.23 |
| Llama 3.1 | Llama 3 | 2.08 | 1.98 |
| Llama 3.1 | Llama 3.1 (released) | 2.07 | 1.95 |

![The loss chart of the opening with four curves, and a 2 by 2 grid of weights against speeds giving the mean loss before and after 8,192: Llama 3 weights with Llama 3 speeds 2.07 to 6.31; Llama 3 weights with Llama 3.1 speeds 2.19 to 2.23; Llama 3.1 weights with Llama 3 speeds 2.08 to 1.98; Llama 3.1 weights with Llama 3.1 speeds 2.07 to 1.95. Two summary lines: the speeds alone, no cliff but a cost everywhere; 3.1 weights with the 3.1 speeds, best of the four.](/assets/images/llama-3-1-how-did-8k-become-128k/four-runs.png)

_Four runs on 16,384 tokens of a novel, our runs on the released weights, not in the paper._

Giving Llama 3's weights the new speeds, with no training, removes the cliff. But the model is then a little worse everywhere, before 8,192 too, because the rescaling changes the scores at many distances. Llama 3.1's weights do almost as well with the old speeds at this length: they were trained on long sequences, and 16,384 tokens is only twice the old limit.

So on this text the speeds alone remove the cliff, and the newer weights with the new speeds predict best. The two releases differ in more than their long-context training, so the causes cannot be separated further this way, and we did not run 131,072 tokens.

## How it was trained to 128K

The rotation has nothing to train; what learns is the matrices that produce the queries and keys. The paper gives the recipe for its largest model, the 405B, and says the smaller ones follow similar recipes:

- Long context is a stage near the end of pretraining, after the initial stage at 8K. It comes late because attention's cost grows with the square of the length.
- The length grows in six steps from 8K to 128K, over about 800 billion tokens.
- The model moves up a step only when two checks pass: its short-context scores have fully recovered, and it solves a needle-in-a-haystack test at that length.
- Documents packed into one long sequence are masked from each other ([the document mask](/2026/12/llama-3-how-much-can-a-dense-model-do/#the-document-mask) of the Llama 3 post), and the paper finds that this matters most at long lengths.
- In fine-tuning for chat, short conversations alone made long-context scores fall, so 0.1% of that data is synthetic long examples, such as a question written from one part of a long document with the whole document as context.

The paper does not give the intermediate lengths, or the point in training at which the rescaled speeds were switched on.

## What 128K costs

The paper names what the long context is for: answering questions about long documents, summarizing them, and reasoning over whole code repositories. On its needle-in-a-haystack test the post-trained models retrieve perfectly at every length and depth, and the [table of sizes](#three-sizes) gives two of its long-document scores.

The price is paid in generation. The cache per token is what it was in Llama 3, 131,072 bytes, but a full context is sixteen times longer, so one sequence at full context takes 16 GiB on the 8B model where Llama 3 8B took 1 GiB. The work shifts too. For one new token at 8,192 tokens of context, attention's score and value tables are about a fifth of the compute. At 131,072 they are over 80% of about 84 billion floating-point operations.

![The numbers card for Llama 3.1 8B at 131,072 tokens: parameters 8,030,261,248, all active per token; KV cache per token 131,072 bytes; KV cache at full context 17,179,869,184 bytes (16.00 GiB); forward FLOPs per token 83,728,793,600; released weights bfloat16. Beside it two bars: who owns the parameters, feed-forward 70.20%, attention 16.71%; who spends the compute at 131,072 tokens, attention 82.1%, block weights 16.7%, output layer 1.3%.](/assets/images/llama-3-1-how-did-8k-become-128k/numbers.png)

_The parameters sit in the feed-forward layers; at full context the compute is in attention. Computed from the published config, matrix multiplies only._

Slower rotations and more training were enough to reach 128K. Beyond that, the limit is this cost and not the positions: the cache grows with the length, and so does attention's share of every new token's compute.

## Porting: the check that hides the mistake

What if the row reordering of the [two layouts](#two-ways-to-write-the-turn-and-two-layouts) is skipped, and Meta's weights are run by code that pairs the two halves of a head? We tried it on the small Llama 3.2 1B, which Meta released in both formats.

![Two loading paths for Llama 3.2 1B: Meta's query and key matrices, permute rows, rotate-half code, loss 2.74 on a short text; and the same with the permute step struck out, loss 5.57. Below, a corner of the raw score table of layer 0, head 0 for both: the diagonal cells are identical (difference 7.6e-06), the cells off the diagonal differ by up to 21.9. A card: degraded, not destroyed; next token after The Eiffel Tower is located in the city of: the, then Paris at rank 2.](/assets/images/llama-3-1-how-did-8k-become-128k/porting-trap.png)

_Skipping the reorder on Llama 3.2 1B: the loss doubles, the scores on the diagonal are unchanged._

The loss on a short text doubles, but the model does not turn to noise. Asked which city the Eiffel Tower is in, it still ranks Paris second. And a token's score with itself is unchanged, because at distance zero the two turns cancel in either layout. So a quick check that compares scores on the diagonal passes. With the rows in the right order, the outputs of the two formats match (a logit difference of 0.0 in our run). So the test to run compares scores between different positions, or the final outputs on a fixed text.

## What to watch

Later models kept the rotation and changed how it is used. Llama 4 leaves positions out of some of its layers. DeepSeek V3's attention rotates only a small, separate part of each query and key. Qwen's vision models split the planes between time and the two image coordinates.

If I had to run or port Llama 3.1, I would watch three things. Which features share a plane has to match the weights, and a check on the diagonal will not catch a mismatch. The rescaling constants belong to the checkpoint, like a weight: for the small Llama 3.2 models the Hugging Face configs give a factor of 32 where Meta's code has 8. And the length actually used matters: a runtime that lets you go past the trained range gives no warning and no guarantee.

Two later posts take Llama 3.1 405B as their example: [Scaling Laws: Does Anyone Still Train by the Rule?](/2026/12/scaling-laws-does-anyone-still-train-by-the-rule/) on how Meta chose its size and token count, and [The 6ND Rule: Why Did 27 Days of Math Take 78?](/2026/12/the-6nd-rule-why-did-27-days-of-math-take-78/) on how long the training took.

## Sources

Papers:

- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783v3) (arXiv v3): sections 3.2, 3.4, 4, Table 21
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864v5)
- [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595v2); [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071v2) (sections 3.1, 3.2)
- [Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039v3); [Attention Is All You Need](https://arxiv.org/abs/1706.03762v7)

Code, weights and configs:

- meta-llama/llama3 at [a0940f9](https://github.com/meta-llama/llama3/tree/a0940f9cf7065d45bb6675660f80d305c041a754): [`llama/model.py`](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L49-L75) (the speeds, the table of turns, `apply_rotary_emb`)
- meta-llama/llama-models at [0e0b8c5](https://github.com/meta-llama/llama-models/tree/0e0b8c519242d5833d8c11bffc1232b77ad7f301): [`models/llama3/model.py`](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama3/model.py#L45-L72) (`apply_scaling`), [`models/sku_list.py`](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/sku_list.py) (published architecture arguments)
- huggingface/transformers at [f441076](https://github.com/huggingface/transformers/tree/f4410762062c274fb53471e551e62b377df44cc1): [`modeling_llama.py`](https://github.com/huggingface/transformers/blob/f4410762062c274fb53471e551e62b377df44cc1/src/transformers/models/llama/modeling_llama.py#L113-L160) (`rotate_half`, `apply_rotary_pos_emb`), [`convert_llama_weights_to_hf.py`](https://github.com/huggingface/transformers/blob/f4410762062c274fb53471e551e62b377df44cc1/src/transformers/models/llama/convert_llama_weights_to_hf.py#L219-L253) (`permute`)
- Weights: [meta-llama/Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) at 8cde5ca, [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) at d04e592, [meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) at 4e20de3
- Text for the long-context runs: Project Gutenberg [#76100](https://www.gutenberg.org/ebooks/76100) (public domain), its first 16,384 tokens

All measured results come from our runs on the released weights, loaded with transformers. Scores, contributions and the distance curve are from layer 0, query head 0 of Llama 3.1 8B on one nine-token sentence; the share of squared query length is from a 207-token sample at four layers. The loss curves and the four-run table use Llama 3 8B and Llama 3.1 8B on the same 16,384 tokens. The porting test uses Llama 3.2 1B in Meta's and Hugging Face's formats on a 98-token text. Speeds, turns, cache sizes and FLOPs are computed from the published configs. The benchmark results and the training recipe are the paper's. Readings of single cells and single texts are mine and hold for those inputs.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
