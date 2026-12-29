---
title: "Llama 3: How Much Can a Dense Model Do?"
date: 2026-12-23 17:30:00 -0800
description: "Llama 3 8B read the way an engineer reads a model: what changed from GPT-2 and why, each change in PyTorch from the official code (RMSNorm, the gated SwiGLU feed-forward, grouped-query attention and what the cache stores, rotary positions, the vocabulary), then 15 trillion tokens of training, the chat format, fine-tuning on replies, and where its 8,030,261,248 parameters sit."
categories: [Machine Learning, Model Architectures]
tags: [model-architectures, llama-3, transformers, attention, llm]
math: true
image:
  path: /assets/images/llama-3-how-much-can-a-dense-model-do/hero.png
  alt: "Llama 3: how much can a dense model do? The GPT-2 block and the Llama 3 block side by side with the same wiring; dotted lines join the four slots that changed: MLP to SwiGLU feed-forward, both LayerNorms to RMSNorm, self-attention to grouped-query attention with a rotary marker. Caption: same wiring, four slots refilled."
---

> **The series: The Evolution of Model Architectures**
> 1. [GPT-2: How Much of the Transformer Is Attention?](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/)
> 2. [BERT: How Does a Model Read in Both Directions?](/2026/12/bert-how-does-a-model-read-in-both-directions/)
> 3. Llama 3: How Much Can a Dense Model Do? (this post)
> 4. [Llama 3.1: How Did 8K Become 128K?](/2026/12/llama-3-1-how-did-8k-become-128k/)
>
> Videos: [The Evolution of Model Architectures playlist](https://www.youtube.com/playlist?list=PLMq0mLmm2bto). All posts: [posts tagged model-architectures](/tags/model-architectures/).
{: .prompt-info }

{% include embed/youtube.html id='soP15k9zBjg' %}

Five years after GPT-2, Llama 3 is still the same kind of model: a stack of identical blocks that predicts the next token. The 8B model has sixty-five times GPT-2 small's parameters and eight times its context, and its paper says that the architecture "does not deviate significantly" from the earlier Llamas, with the gains coming from data and scale.

So the design problem was not a new architecture but quality for what the model costs to run. Meta's answer has two halves. Keep the model small enough to serve and train it on far more text than the compute-optimal amount (the token count that gives the best model for a fixed training budget), and keep it a dense transformer rather than a mixture of experts, in the paper's words "to maximize training stability".

This post builds on the [GPT-2 post](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/) (attention, the mask, the cache, a training step) and the [BERT post](/2026/12/bert-how-does-a-model-read-in-both-directions/) (norm placement, fine-tuning) and covers what differs. The code is Meta's official PyTorch where it exists and PyTorch written for the video where it does not, and the measured results come from our runs on the released April 2024 weights. The video also covers the lineage, one forward pass shape by shape, and the small Llama 3.2 models.

## The model in one picture

![The Llama 3 8B model drawn bottom to top as one column, each part named with its module in the code: text, the tokenizer (BPE, tiktoken), the token embedding tok_embeddings, then one block drawn out on its residual stream inside a frame marked x 32: RMSNorm attention_norm and grouped-query attention (with a small rotary mark) on a branch that is added back to the stream, then RMSNorm ffn_norm and the SwiGLU feed-forward on a second branch, added back; above the block the final RMSNorm norm and the output layer output, then next-token logits. On the right, one line per stage: text is cut into tokens; each token becomes 4,096 numbers; reads earlier tokens, rotary positions; each token is transformed alone; a score for each of 128,256 tokens.](/assets/images/llama-3-how-much-can-a-dense-model-do/model.png)

_Llama 3 8B, bottom to top: the token embedding, one block drawn out (normalize, attend, add; normalize, feed-forward, add) and repeated 32 times, then a final RMSNorm and an output layer of its own, not tied to the embedding._

Read it bottom to top. Text becomes token ids from a vocabulary of 128,256 entries, and each id selects a row of the token embedding, with nothing added for position. Thirty-two identical blocks refine every token's vector of 4,096 numbers, each one normalizing, attending and adding, then normalizing, running a feed-forward layer and adding, as in GPT-2. At the top, a final RMSNorm and a separate output matrix give one score per vocabulary entry.

The constants of the three Llama sizes, next to GPT-2 small:

| constant | GPT-2 small | Llama 3 8B | Llama 3 70B | Llama 3.1 405B |
|---|---:|---:|---:|---:|
| `dim` (model width) | 768 | 4,096 | 8,192 | 16,384 |
| `n_layers` | 12 | 32 | 80 | 126 |
| `n_heads` (query heads) | 12 | 32 | 64 | 128 |
| `n_kv_heads` (key/value heads) | 12 | 8 | 8 | 8 |
| head width `dim / n_heads` | 64 | 128 | 128 | 128 |
| feed-forward width | 3,072 | 14,336 | 28,672 | 53,248 |
| `vocab_size` | 50,257 | 128,256 | 128,256 | 128,256 |
| context | 1,024 | 8,192 | 8,192 | 131,072 |
| parameters | 124,439,808 | 8,030,261,248 | 70,553,706,496 | 405,853,388,800 |

_From the published configs. The Llama sizes share one block: the head width stays at 128 and the number of key/value heads at 8, so a larger model adds query heads, width and depth. The 405B model belongs to the 3.1 generation, hence its longer context; its parameter count is ours, computed from its config with the same formula that reproduces the published counts of the other two._

### Next to GPT-2

Now the comparison. Put the whole model next to GPT-2 small, and the path is the same: tokens, an embedding, a stack of identical blocks, a final norm, an output layer. GPT-2's position table is gone, and the output layer is no longer tied to the embedding.

![GPT-2 small (2019) and Llama 3 8B (2024) drawn bottom to top at one scale. GPT-2: text, byte-level BPE, token embedding plus position embedding, 12 pre-norm blocks (LayerNorm, causal attention, LayerNorm, GELU MLP), final LayerNorm, an output layer tied to the token embedding. Llama 3: text, BPE (tiktoken), token embedding with no position embedding, 32 dense blocks (RMSNorm, GQA with a rotary marker, RMSNorm, SwiGLU), final RMSNorm, an output layer of its own. On the right, the shared path: tokens, an embedding table, a stack of identical blocks, a final norm, an output layer.](/assets/images/llama-3-how-much-can-a-dense-model-do/model-map.png)

_GPT-2 small and Llama 3 8B at one scale: the same path, without GPT-2's position table and tied output layer._

The block keeps GPT-2's wiring and changes what sits in its slots:

![The GPT-2 block (x 12) and the Llama 3 block (x 32) side by side with the same residual wiring; GPT-2 slots LayerNorm ln_1, self-attention attn, LayerNorm ln_2, MLP mlp, each with a struck-through bias mark; Llama 3 slots RMSNorm attention_norm, grouped-query attention with a rotary marker, RMSNorm ffn_norm, SwiGLU feed_forward. On the right, five numbered rows: 1 train a deep stack stably (RMSNorm in front of each part), 2 more from each parameter (gated, three matrices), 3 cheap generation (32 query heads share 8 key/value heads), 4 past the position table (rotary, in every layer), everywhere no bias terms (GPT-2 small had 102,144), 5 from text predictor to assistant (post-training). Below: vocabulary 128,256; output layer not tied.](/assets/images/llama-3-how-much-can-a-dense-model-do/block-slots.png)

_The GPT-2 block and the Llama 3 block: same wiring, four slots changed, no bias terms anywhere._

1. The norm is RMSNorm, still in front of each part ([stable training](#stable-training-pre-norm-and-rmsnorm)).
2. The feed-forward is gated, with three matrices (SwiGLU), and no layer has a bias ([more from each parameter](#more-from-each-parameter-the-gated-feed-forward)).
3. Attention uses 32 query heads that share 8 key/value heads, which shrinks the cache ([cheap generation](#cheap-generation-grouped-query-attention)).
4. Positions are rotations of queries and keys inside every attention layer, not a table ([positions](#positions-without-a-table)).
5. The vocabulary is larger, and the output layer is no longer tied to the embedding ([vocabulary](#the-vocabulary-and-the-output-layer)).
6. The rest is training: [15 trillion tokens](#training-15-trillion-tokens), then [post-training](#from-base-model-to-assistant) into a chat model.

## Stable training: pre-norm and RMSNorm

A deep stack trains stably only if the activations keep a manageable size. GPT-2 already normalized the input of each part of the block, the **pre-norm** layout. The [BERT post](/2026/12/bert-how-does-a-model-read-in-both-directions/#the-block-and-what-comes-out) shows the alternative, a norm after each add, which needed a careful learning-rate warm-up. Llama keeps pre-norm, and the first Llama paper's stated reason is training stability.

```python
# TransformerBlock.forward; x: [B, T, 4096] = [batch, tokens, dim]
h = x + self.attention(self.attention_norm(x), start_pos, freqs_cis, mask)
out = h + self.feed_forward(self.ffn_norm(h))
# Transformer.forward, after the last of the 32 blocks:
h = self.norm(h)                  # one final RMSNorm
output = self.output(h).float()   # logits [B, T, 128256]
```

_meta-llama/llama3 at a0940f9, `llama/model.py` lines 246-247 and 300-301 (dedented). Comments added for this post._

What changed is the norm itself. Layer norm subtracts each token's mean, divides by its standard deviation, multiplies by a learned gain and adds a learned bias. **RMSNorm** keeps two of the four steps. It divides the vector by its root mean square and multiplies by the gain:

$$
\mathrm{RMSNorm}(x) = g \odot \frac{x}{\sqrt{\frac{1}{n}\sum_{i} x_i^2 + \epsilon}}
$$

$$x$$ is one token's vector of $$n$$ = 4,096 features, $$g$$ the learned gain (`self.weight`, one number per feature), $$\epsilon$$ a small constant (`norm_eps`, 1e-5) and $$\odot$$ element-wise multiplication. Here is GPT-2's layer norm written out, beside the official RMSNorm:

```python
# What nn.LayerNorm computes (GPT-2), written out for comparison.
# Each token's vector is normalized on its own, over its features:
def layer_norm(x, gain, bias, eps=1e-5):       # x: [B, T, dim]
    mean = x.mean(dim=-1, keepdim=True)        # DROPPED in RMSNorm
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    x = (x - mean) / torch.sqrt(var + eps)     # recenter, then rescale
    return gain * x + bias                     # bias: DROPPED in RMSNorm


class RMSNorm(torch.nn.Module):                # Llama 3, official
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps                         # the config passes 1e-5
        self.weight = nn.Parameter(torch.ones(dim))   # the gain g, [4096]

    def _norm(self, x):
        # x times 1 / sqrt(mean(x^2) + eps), per token over its 4096
        # features: rescale only, the mean stays where it was
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)  # in float32, cast back
        return output * self.weight                # times the gain
```

_`layer_norm` is written for this post and gives the same result as `nn.LayerNorm`. `RMSNorm` is meta-llama/llama3 at a0940f9, `llama/model.py` lines 35-46. Comments added for this post._

The RMSNorm paper's hypothesis is that the rescaling is what makes layer norm work and the recentering can go. It reports comparable quality with less running time, and each norm has half a layer norm's parameters. In the released model the residual stream grows by about two orders of magnitude from the first block to the last, and each norm brings its input back to unit size before the gain scales it.

![LayerNorm and RMSNorm one above the other. LayerNorm (GPT-2): the formula g (x - mean(x)) / sqrt(var(x) + eps) + b and its written-out PyTorch, with the mean line, the minus mean and the plus bias struck in red; four step chips with subtract the mean and add a bias struck. RMSNorm (Llama 3): g x / sqrt(mean(x^2) + eps) and the two official lines, the rsqrt line highlighted. Footer: 4 steps -> 2; LayerNorm at width 768 has 1,536 parameters, RMSNorm at 4,096 has 4,096 gains and no bias.](/assets/images/llama-3-how-much-can-a-dense-model-do/rmsnorm.png)

_LayerNorm above RMSNorm: the two steps RMSNorm drops are struck through (on the left, the block with only its norms changed so far)._

## More from each parameter: the gated feed-forward

The feed-forward layers hold most of the parameters, so that is where quality per parameter counts. GPT-2's MLP has two matrices with a GELU between them, and Llama's has three. The input is projected twice, by `w1` and `w3`. The first result goes through **SiLU** (also called Swish), its input times its own sigmoid. The two results are multiplied element by element, and `w2` projects the product back:

$$
\mathrm{FFN}(x) = W_2\left(\mathrm{SiLU}(W_1 x) \odot W_3 x\right), \qquad \mathrm{SiLU}(z) = z\,\sigma(z)
$$

$$W_1$$, $$W_3$$ and $$W_2$$ are `w1`, `w3` and `w2`, $$\sigma$$ is the logistic sigmoid and $$\odot$$ element-wise multiplication. This form is **SwiGLU**, a gated linear unit with Swish as its activation:

```python
# What F.silu computes, written out:
def silu(z):
    return z * torch.sigmoid(z)       # z times its own sigmoid


# FeedForward.forward; x: [B, T, 4096] = [batch, tokens, dim]
#   self.w1(x), self.w3(x): [B, T, 14336] (hidden width, see below)
#   F.silu(self.w1(x)): the gate, one number per hidden feature
#   * : element-wise, the gate scales each feature of self.w3(x)
#   self.w2(...): [B, T, 14336] -> [B, T, 4096]; no layer has a bias
return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

_`silu` is written for this post (it matches `F.silu` up to float rounding in our check). The `return` line is meta-llama/llama3 at a0940f9, `llama/model.py` line 219. Comments added for this post._

One projection gates the other: for each token and hidden feature, the gate sets how much of the other projection's value passes, and since SiLU dips below zero for negative inputs, it can also flip a sign. For one token in one block of the released model, about a third of the gates are near zero, four in five are negative, and a few exceed one. The paper that introduced SwiGLU found it better than ReLU and GELU at equal parameter count and offers no explanation why.

### Where the hidden width comes from

GPT-2's hidden layer is four times the model width. Llama computes it from two constants in each model's config, a multiplier `ffn_dim_multiplier` and a rounding step `multiple_of`, in four lines:

```python
# TransformerBlock.__init__ passes four times the width:
hidden_dim=4 * args.dim,                  # 4 x 4096 = 16384
# FeedForward.__init__:
hidden_dim = int(2 * hidden_dim / 3)      # 2/3 of it: 10922
# custom dim factor multiplier
if ffn_dim_multiplier is not None:        # 1.3 in the 8B config
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)    # 14198
# round up to a multiple of multiple_of (1024 in the 8B config): 14336
hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
```

_meta-llama/llama3 at a0940f9, `llama/model.py` line 231 and lines 202-206 (dedented); the `# custom dim factor multiplier` comment is the original's, the others were added for this post._

The two thirds keeps three matrices at the cost of two full-width ones. The multiplier and the step are per model:

| step | Llama 3 8B | Llama 3 70B | Llama 3.1 405B |
|---|---:|---:|---:|
| `dim` (config) | 4,096 | 8,192 | 16,384 |
| `ffn_dim_multiplier` (config) | 1.3 | 1.3 | 1.2 |
| `multiple_of` (config) | 1,024 | 4,096 | 4,096 |
| 1. `4 * dim` | 16,384 | 32,768 | 65,536 |
| 2. two thirds of that | 10,922 | 21,845 | 43,690 |
| 3. times the multiplier | 14,198 | 28,398 | 52,428 |
| 4. rounded up to `multiple_of` | **14,336** | **28,672** | **53,248** |
| as a multiple of `dim` | 3.5 | 3.5 | 3.25 |

![The four official lines with a reading beside each (as in GPT-2; three matrices at 2/3 about two at full size; the config's multiplier, highlighted; round up to the config's step), above a table: Llama 3 8B 4,096, 1.3, 1,024, 16,384, 10,922, 14,198, 14,336, 3.5 x; Llama 3 70B 8,192, 1.3, 4,096, 32,768, 21,845, 28,398, 28,672, 3.5 x; Llama 3.1 405B 16,384, 1.2, 4,096, 65,536, 43,690, 52,428, 53,248, 3.25 x. Two cards: 2/3 explained, three matrices at 2/3 cost about what two cost at full size; 1.3 no reason given, first in Llama 2 70B, the first model with grouped-query attention, whose ablation widened the feed-forward x 1.3 to keep the parameter count (our reading).](/assets/images/llama-3-how-much-can-a-dense-model-do/ffn-width.png)

_The same four lines in the video, with the two thirds explained and the 1.3 not (published configs, our arithmetic)._

One 8B feed-forward layer has 3 x 4,096 x 14,336 = 176,160,768 parameters, about 1.3 times a GPT-style MLP at four times the width.

No Meta source explains the 1.3. It first appears in Llama 2 70B, the first Llama with grouped-query attention, and the Llama 2 ablation widened the feed-forward of its grouped-query variant by 1.3 to keep the multi-head model's parameter count. Linking the two is our reading.

### No biases

No layer of Llama 3 has a bias. Every linear layer is created with `bias=False` and RMSNorm has only a gain, where GPT-2 small carried 102,144 bias numbers. The Llama papers do not mention the change, but PaLM made the same choice and gives its reason: "No biases were used in any of the dense kernels or layer norms. We found this to result in increased training stability for large models."

## Cheap generation: grouped-query attention

### Why the cache is the cost

In generation each layer keeps the key and value of every earlier token in a **KV cache**, as the [GPT-2 post](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/#generation-the-kv-cache-and-sampling) explains. Per token the cache holds

$$
\text{numbers per token} = n_{\text{layers}} \times 2 \times n_{\text{kv heads}} \times d_{\text{head}}
$$

where 2 counts keys and values and $$d_{\text{head}}$$ is the head width, 128. With ordinary multi-head attention, 32 key/value heads, that is 262,144 numbers per token, or 4 GiB for one sequence at the full context of 8,192 tokens at two bytes per number. The weights are about 15 GiB, but they are loaded once and shared by every sequence the server runs, while the cache is paid again for each one. At this size the cache, not the weights, limits how many conversations fit on a device. Each step also reads the whole cache from memory, and the multi-query paper names that memory traffic as what makes step-by-step decoding slow.

![The cache formula, cached per token = n_layers x 2 x n_kv x d_head, with GPT-2 small 12 x 2 x 12 x 64 = 18,432 and Llama 3 with 32 key/value heads 32 x 2 x 32 x 128 = 262,144; below, two bars to scale at 8,192 tokens and 2 bytes per number: weights, 15 GiB, shared by all sequences, and a row of multi-head caches of 4 GiB each, sequences 1 to 4, the fourth crossing the end of the weights bar.](/assets/images/llama-3-how-much-can-a-dense-model-do/cache-vs-weights.png)

_With multi-head attention, four full-context caches outweigh the one shared copy of the weights (computed from the published config, ours)._

### One module, two numbers

**Multi-query attention** (2019) lets all heads share one set of keys and values. Each head keeps its own queries, so it still chooses where to look, but all of them read the same keys and values. A later paper found that this can cost quality and training stability, and proposed the middle setting, **grouped-query attention** (GQA): split the query heads into groups and give each group one key head and one value head.

All three are one module with two numbers, `n_heads` query heads and `n_kv_heads` key/value heads. Their ratio is the group size, `n_rep = n_heads / n_kv_heads`, and one rule says which key/value head a query head reads:

$$
g(h) = \left\lfloor h / n_{\text{rep}} \right\rfloor
$$

$$h$$ is the query head (0 to 31) and $$g$$ the key/value head it reads. With `n_kv_heads = n_heads` every query head has its own, which is multi-head attention, and with `n_kv_heads = 1` all heads share one, which is multi-query. Llama 3 8B sets 32 and 8, so query heads 0 to 3 read key/value head 0, heads 4 to 7 read head 1, and so on.

![Grouped-query attention with the real counts of Llama 3 8B: 32 query heads numbered 0 to 31 in 8 groups of 4, each group joined to one of 8 key/value heads; groups 0-3 and 4-7 highlighted. Below: n_heads = 32, n_kv_heads = 8, n_rep = n_heads / n_kv_heads = 4; the rule g(h) = floor(h / n_rep) with its legend; the line k = k.repeat_interleave(self.n_rep, dim=1), which turns n_kv_heads key heads into n_heads; the chip 'the official code calls this repeat_kv'; query heads 0 1 2 3 -> key head 0, query heads 4 5 6 7 -> key head 1.](/assets/images/llama-3-how-much-can-a-dense-model-do/gqa-groups.png)

_Llama 3 8B's 32 query heads in 8 groups of 4, and the rule that maps a query head to the key/value head it reads._

In code, two lines differ between the three settings:

```python
class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads                 # query heads: 32
        self.n_kv_heads = n_kv_heads           # MHA: 32  GQA: 8  MQA: 1
        self.n_rep = n_heads // n_kv_heads     # MHA: 1   GQA: 4  MQA: 32
        self.head_dim = dim // n_heads         # 4096 // 32 = 128
        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        # DIFFERS (1): keys and values have n_kv_heads x 128 outputs,
        # 4096 (MHA), 1024 (GQA) or 128 (MQA)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape                      # x: [B, T, 4096]
        # q: [B, 32, T, 128] = [batch, query heads, tokens, head width]
        q = (self.wq(x).view(B, T, self.n_heads, self.head_dim)
             .transpose(1, 2))
        # k, v: [B, n_kv_heads, T, 128] = [batch, kv heads, tokens, width]
        k = (self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
             .transpose(1, 2))
        v = (self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)
             .transpose(1, 2))
        # (a KV cache would store k and v here: n_kv_heads heads per token)
        # DIFFERS (2): copy each key/value head to the n_rep query heads
        # of its group: [B, n_kv_heads, T, 128] -> [B, 32, T, 128]
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        # from here on, attention as in GPT-2, one T x T table per query
        # head: att [B, 32, T, T] = [batch, query heads, query, key]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                     device=x.device), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))   # causal mask
        att = F.softmax(att, dim=-1)
        y = att @ v                            # [B, 32, T, 128]
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # [B, T, 4096]
        return self.wo(y)
```

_PyTorch written for the video, simplified: no rotary positions, no cache, no model-parallel split, and a boolean causal mask where Meta's code adds a table of -inf. It follows the names of Meta's `Attention` (`llama/model.py` lines 78-190) and matches `F.scaled_dot_product_attention` for all three settings in our check. Re-wrapped to fit; comments rewritten for this post._

The repeat only lines the shapes up for the unchanged attention code. Its order matters. `repeat_interleave` puts the copies of each head next to each other (0, 0, 0, 0, 1, 1, ...), which is the rule above, while `k.repeat(1, n_rep, 1, 1)` tiles the whole set (0, 1, ..., 7, 0, 1, ...) and would pair the trained query heads with the wrong keys. You will meet three spellings of the right copy:

```python
# kv: [B, n_kv, T, d] -> [B, n_kv * n_rep, T, d]; head h reads h // n_rep
# 1. repeat_interleave (the module above)
k = k.repeat_interleave(n_rep, dim=1)
# 2. expand + reshape: Meta's repeat_kv does this on its [B, T, heads, d]
#    layout (head axis 2); expand only makes a view, reshape copies
k = k[:, :, None].expand(B, n_kv, n_rep, T, d).reshape(B, n_kv * n_rep, T, d)
# 3. no explicit copy: PyTorch's fused attention reads the groups itself
y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
```

_Written for this post; the three give identical results in our check. Meta's `repeat_kv` is `llama/model.py` lines 78-87, and its docstring is `torch.repeat_interleave(x, dim=2, repeats=n_rep)`._

In Meta's code the new keys and values go into the cache with their 8 heads, and the repeat is applied to what is read back, just before the scores (`llama/model.py` lines 165-177).

### What the cache stores, and what it costs

So the cache holds 8 heads, not 32: 32 x 2 x 8 x 128 = 65,536 numbers, or 131,072 bytes in bfloat16, per token. A full sequence drops from 4 GiB to 1 GiB, and about fifteen of them now equal the weights. The smaller `wk` and `wv` also remove 805,306,368 parameters.

What does sharing cost in quality? Nobody has published Llama 3 trained both ways, and the two existing studies are small. The GQA paper converted an encoder-decoder model (T5-XXL) from multi-head attention and trained it 5% further:

| T5-XXL (GQA paper, Table 1) | average score | time per sample |
|---|---:|---:|
| multi-head | 47.2 | 1.51 s |
| multi-query | 46.6 | 0.24 s |
| grouped-query, 8 groups | 47.1 | 0.28 s |

The Llama 2 paper trained three 30B language models on 150B tokens, widening the feed-forward of the shared-head variants to keep the parameter count. Three of its eleven columns:

| Llama 2 ablation, 30B (Table 18) | MMLU | TriviaQA | HumanEval |
|---|---:|---:|---:|
| multi-head | 28.0 | 44.7 | 7.9 |
| multi-query | 26.5 | 42.8 | 7.3 |
| grouped-query, 8 heads | 26.9 | 46.2 | 7.9 |

Both point the same way: eight key/value heads lose little and a single one loses more, while in the GQA paper's measurement generation ran about five times faster.

## Positions without a table

GPT-2 added a learned position vector to each token once, at the input, from a table of 1,024 rows. Llama 3 adds nothing at the input. Instead, in every attention layer, each query and each key is rotated, one pair of features at a time, by angles proportional to its token's position, after the projections and before the scores. Values are not rotated:

```python
# Attention.forward, in each of the 32 blocks; x: [B, T, 4096]
xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
# xq: [B, T, 32, 128] = [batch, tokens, n_heads, head_dim]
xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
# xk, xv: [B, T, 8, 128] = [batch, tokens, n_kv_heads, head_dim]
xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

# rotate queries and keys by their positions; xv is left as it is
xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)
```

_meta-llama/llama3 at a0940f9, `llama/model.py` lines 154-160 (dedented). `n_local_heads` is `n_heads` on one device. Comments added for this post._

This is **rotary position embedding** (RoPE). The score between two tokens then depends on how far apart they are, not on where in the text they sit. The rotation table `freqs_cis` is computed once and has no parameters, and keys enter the cache already rotated, so a cached key is never touched again.

A single number, the base, sets the rotation speeds. Llama 2 used 10,000 and Llama 3 uses 500,000, which the paper says better supports longer contexts. How a rotation achieves this, and how Llama 3.1 stretched the context sixteen times, needs a careful explanation of its own, which is the subject of the [Llama 3.1 post](/2026/12/llama-3-1-how-did-8k-become-128k/). No table runs out, but the trained model supports 8,192 tokens.

## The vocabulary and the output layer

Llama 3 moves from Llama 2's byte-pair vocabulary of 32,000 pieces to 128,000, plus 256 special tokens: 128,256 rows in all. The paper's reason is compression (from 3.17 to 3.94 characters per token on its English sample), so that the model reads more text for the same compute. A prompt starts with the special token `<|begin_of_text|>` (id 128000).

The price is that every prediction scores 128,256 entries, and the output layer no longer reuses the embedding table as GPT-2's did:

```python
# Transformer.__init__; the parallel classes are fairscale's model-
# parallel versions of nn.Embedding and nn.Linear (same weight shapes)
self.tok_embeddings = VocabParallelEmbedding(     # [128256, 4096]
    params.vocab_size, params.dim, init_method=lambda x: x
)
...
self.output = ColumnParallelLinear(               # 4096 -> 128256,
    params.dim, params.vocab_size, bias=False, init_method=lambda x: x
)                                                 # its own weights
```

_meta-llama/llama3 at a0940f9, `llama/model.py` lines 258-260 and 267-269 (dedented). Comments added for this post._

Each of the two tables has 128,256 x 4,096 = 525,336,576 parameters, and together they are 13% of the model. None of the sources say why the output layer was untied.

## Training: 15 trillion tokens

The objective is GPT-2's, unchanged: predict the next token at every position, as in the [GPT-2 post's training step](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/#training-in-one-step). What changed is the data, and two sources describe it for different models. For the April 2024 8B and 70B models, Meta's announcement gives over 15 trillion tokens and says that while "the Chinchilla-optimal amount of training compute for an 8B parameter model corresponds to ~200B tokens", both models "continued to improve log-linearly after we trained them on up to 15T tokens". Training a small model about seventy-five times past the compute-optimal amount costs more to train but gives a better model for the same serving cost, the first half of the answer at the top. A separate post, [Scaling Laws: Does Anyone Still Train by the Rule?](/2026/12/scaling-laws-does-anyone-still-train-by-the-rule/), covers where that compute-optimal amount comes from and which published models followed it.

The detailed recipe is in the Llama 3 paper of July 2024, which describes the 3.1 generation. Its final data mix is about half general knowledge, a quarter math and reasoning, 17% code and 8% other languages, chosen by training small models on candidate mixes and extrapolating with scaling laws.

### The document mask

Long training sequences are filled by packing several documents one after another. With only the causal triangle, every token of a later document reads the earlier, unrelated ones. Both sources say Llama 3 adds a mask so that a token reads only earlier tokens of its own document. Take "The cat sat down." and "Paris is big.", each starting with `<|begin_of_text|>`, packed into 11 tokens:

```python
# doc: [T] the document index of each token: [0]*6 + [1]*5 for T = 11
doc = torch.tensor(doc_id)
# causal: [T, T], True where row i may read column j (j <= i)
causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
# True where token i and token j are in the same document
same_doc = doc[:, None] == doc[None, :]
docmask = causal & same_doc    # may read: earlier AND same document
```

_PyTorch written for the video; Meta has not published its mask code. Comments added for this post._

`doc[:, None] == doc[None, :]` compares every row's document with every column's in one `[T, T]` table. Of the triangle's 66 open cells, the boundary blocks the 30 in which the second document reads the first, which leaves one triangle per document. The [BERT post's padding mask](/2026/12/bert-how-does-a-model-read-in-both-directions/#padding-columns-not-rows) blocked the same columns for every row, whereas here what a token may read depends on its own document. The mask exists only in training (the released inference code has none), and the paper reports that it had limited impact in standard pretraining and mattered in continued pretraining on very long sequences.

![Two documents packed into one training sequence as token chips, each starting with a begin-of-text token: The cat sat down. and Paris is big., with an 11 x 11 attention table, rows read and columns are read: the usual causal triangle has 66 open cells; the rectangle where rows of document 2 read columns of document 1 is hatched, 30 cells blocked and 36 stay open. Quote: a mask to ensure self-attention does not cross document boundaries (Meta announcement, April 18, 2024).](/assets/images/llama-3-how-much-can-a-dense-model-do/document-mask.png)

_Two documents packed into one sequence: the boundary blocks the rectangle in which the second reads the first._

## From base model to assistant

### The problem

Pretraining gives a **base model**, which only continues text. Asked "What is the capital of France?", the released base model answers "Paris, of course!", then invents another question and keeps writing. Wrapped in the chat format, special tokens that mark whose turn it is (shown in the next section), it repeats the question and loops on a single word without ending its turn. It knows the answer but not the convention of turns: in the base checkpoint the embedding rows of the chat-format tokens are exactly zero, so they were never trained. The released chat model (Instruct) answers the same prompt with "The capital of France is Paris!" and then, almost certainly, ends its turn.

![Three columns. Base model, plain question (the begin-of-text token and What is the capital of France?, 8 tokens): greedy reply Paris, of course! But what about the capital of the world? ..., labelled knows the answer; keeps writing. Base model, chat format (28 tokens): it repeats the question, then Glockenspiel Glockenspiel ..., no end of turn in 24 tokens, and the embedding rows of the start-header, end-header and end-of-turn tokens in the base checkpoint are exactly zero. Chat model (Instruct), same chat prompt: The capital of France is Paris! then the end-of-turn token with p = 0.993, stops: the end of its turn. Below, three ways to get a task out of a pretrained model: BERT, a new head per task and fine-tuning; GPT-2, the task in the prompt; a chat model, the same head, a chat format, trained on it.](/assets/images/llama-3-how-much-can-a-dense-model-do/base-vs-chat.png)

_The base model on a plain question, the base model on the chat format, and the chat model on the chat format, from our runs on the released weights._

### The chat format

A dialog starts with `<|begin_of_text|>`, and each message is a header (`<|start_header_id|>`, the role as plain text, `<|end_header_id|>`, two newlines), the content, and the end-of-turn token `<|eot_id|>`:

```python
def encode_header(self, message: Message) -> List[int]:
    tokens = []
    tokens.append(self.tokenizer.special_tokens["<|start_header_id|>"])
    # the role ("system", "user" or "assistant") as ordinary text tokens
    tokens.extend(self.tokenizer.encode(message["role"], bos=False, eos=False))
    tokens.append(self.tokenizer.special_tokens["<|end_header_id|>"])
    tokens.extend(self.tokenizer.encode("\n\n", bos=False, eos=False))
    return tokens

def encode_message(self, message: Message) -> List[int]:
    tokens = self.encode_header(message)
    tokens.extend(
        self.tokenizer.encode(message["content"].strip(), bos=False, eos=False)
    )
    tokens.append(self.tokenizer.special_tokens["<|eot_id|>"])  # 128009
    return tokens

def encode_dialog_prompt(self, dialog: Dialog) -> List[int]:
    tokens = []
    tokens.append(self.tokenizer.special_tokens["<|begin_of_text|>"])
    for message in dialog:
        tokens.extend(self.encode_message(message))
    # Add the start of an assistant message for the model to complete.
    tokens.extend(self.encode_header({"role": "assistant", "content": ""}))
    return tokens
```

_`ChatFormat`, meta-llama/llama3 at a0940f9, `llama/tokenizer.py` lines 202-229 (dedented by one level). The comment on the last call is the original's; the others were added for this post._

To ask for a reply, the prompt ends with an open assistant header. A system message and one question come to 28 tokens:

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant.<|eot_id|>
<|start_header_id|>user<|end_header_id|>

What is the capital of France?<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

```

_The 28-token prompt as text, from Meta's `ChatFormat` on the published vocabulary. The two newlines after each header are real; the line breaks after `<|eot_id|>` were added for display._

The model writes its reply and then `<|eot_id|>`, where generation stops. Special tokens have ids from 128,000 up, and the tokenizer never makes them from typed text: `<|eot_id|>` typed into a message encodes as 7 ordinary tokens.

### Fine-tuning on the replies

Training on this format is **supervised fine-tuning** (SFT), the next-token loss on the reply only. The model still reads the prompt, but its tokens carry no loss. With $$R$$ the set of reply positions and $$x_t$$ the token at position $$t$$,

$$
L_{\text{SFT}} = -\frac{1}{|R|}\sum_{t \in R} \log P(x_t \mid x_{<t})
$$

```python
def sft_loss(logits, tokens, prompt_len):
    # tokens: [B, T] ids; logits: [B, T, 128256] = [batch, tokens, vocab]
    labels = tokens.clone()
    labels[:, :prompt_len] = -100             # no loss on the prompt
    pred = logits[:, :-1, :]                  # position t predicts t + 1
    target = labels[:, 1:]                    # so targets shift by one
    # flatten to [B*(T-1), vocab] and [B*(T-1)]; -100 is skipped in both
    # the sum and the count, so the mean runs over the reply only
    return F.cross_entropy(pred.reshape(-1, pred.size(-1)),
                           target.reshape(-1), ignore_index=-100)
```

_PyTorch written for the video (re-wrapped to fit); the paper says only that SFT uses "a standard cross entropy loss on the target tokens while masking loss on prompt tokens". Comments added for this post._

-100 is the default `ignore_index` of `F.cross_entropy`, the same device as in [BERT's masked-token loss](/2026/12/bert-how-does-a-model-read-in-both-directions/#masked-language-modeling). With the 28-token prompt and a 7-token reply plus `<|eot_id|>`, 8 of the 35 targets count. Counting the end-of-turn token as a target is our assumption; the paper does not say.

### Preference training

Fine-tuning needs good replies, and the paper produces them in a loop of six rounds. Human preferences between two answers train a **reward model**. The latest chat model writes 10 to 30 answers per prompt, and the reward model keeps the best as SFT data (**rejection sampling**). Then **direct preference optimization** (DPO) trains the chat model on preference pairs against a frozen reference copy; the paper chose it over PPO for lower compute and better instruction following. Llama masks formatting tokens such as `<|eot_id|>` out of the DPO loss, where they made the model repeat itself or stop abruptly, and adds a next-token loss on the chosen answer. [The RL Primer, Part 2](/2026/12/rl-primer-2-ppo-rlhf-dpo/#dpo-why) explains reward models, PPO and DPO in full.

This loop is the paper's, for the 3.1 generation. For the April models, Meta's announcement lists SFT, rejection sampling, PPO and DPO, and the model card says only supervised fine-tuning and reinforcement learning with human feedback.

## Where the 8 billion parameters sit

Every count is a product of shapes from the published config, and the total equals the released checkpoint's metadata:

| part | formula | parameters | share |
|---|---|---:|---:|
| token embedding | 128,256 x 4,096 | 525,336,576 | 6.54% |
| attention, 32 blocks | 32 x (2 x 4,096 x 4,096 + 2 x 1,024 x 4,096) | 1,342,177,280 | 16.71% |
| feed-forward, 32 blocks | 32 x 3 x 4,096 x 14,336 | 5,637,144,576 | 70.20% |
| RMSNorm gains | (2 x 32 + 1) x 4,096 | 266,240 | under 0.01% |
| positions (rotary) | none | 0 | 0% |
| output layer (not tied) | 128,256 x 4,096 | 525,336,576 | 6.54% |
| **total** | | **8,030,261,248** | |

The feed-forward layers hold 70% of the model, against 46% in GPT-2 small, and attention fell from 23% to under 17%. For serving, the model is dense, so every token uses all 8 billion parameters, stored in bfloat16 (about 15 GiB). The KV cache takes 131,072 bytes per token, 1 GiB per sequence at the full context, and one token attending to a full context costs about 19.3 billion floating-point operations, a fifth of them in attention's tables.

### What is still open

Of the three things to watch at the end of the GPT-2 post, the position table is gone. Full attention is unchanged, so the work still grows with the square of the length, and the dense feed-forward is larger, with every token passing through all of it. The cache, not on that list, is four times smaller but still grows with every token in every layer.

Full attention and the dense feed-forward are where later models went. [Llama 3.1](/2026/12/llama-3-1-how-did-8k-become-128k/) kept this block and stretched the context to 128K tokens. Llama 4, a year later, went after both: mixture-of-experts layers, in which each token uses only part of the feed-forward, and attention that in most layers reads only a chunk of the context. If I had to serve Llama 3, I would watch two numbers: how many conversations fit beside the weights, and how long those conversations get.

## Sources

Papers:

- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783v3) (arXiv v3, the 3.1 generation): sections 1, 2, 3.1-3.4, 4.1-4.3, Table 3
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971v1): section 2.2; [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288v2): sections 2.2, 3.2.2, appendix A.2.1 and Table 18
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467v1); [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745v2)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202v1) (Table 1, section 4); [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311v5) (section 2)
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150v1); [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245v3) (sections 2-3, Table 1, appendix A)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864v5); [Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039v3)
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290v3)

Announcements and model cards:

- [Introducing Meta Llama 3](https://ai.meta.com/blog/meta-llama-3/) (Meta, April 18, 2024): training tokens, the compute-optimal comparison, the document mask, the post-training methods of the April models
- [Llama 3 model card](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/MODEL_CARD.md) (meta-llama/llama3 at a0940f9); Llama [3.1](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama3_1/MODEL_CARD.md) and [4](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama4/MODEL_CARD.md) model cards (meta-llama/llama-models at 0e0b8c5); [The Llama 4 herd](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) (Meta, April 5, 2025)

Code, weights and configs:

- meta-llama/llama3 at [a0940f9](https://github.com/meta-llama/llama3/tree/a0940f9cf7065d45bb6675660f80d305c041a754): `llama/model.py` ([RMSNorm](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L35-L46), [repeat_kv](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L78-L87), [attention and cache](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L90-L190), [feed-forward](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L193-L219), [block](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L222-L248), [model, causal mask, untied output](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L251-L302)), `llama/tokenizer.py` ([tokenizer](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/tokenizer.py#L38-L94), [chat format](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/tokenizer.py#L202-L229)), [`llama/generation.py`](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/generation.py), [LICENSE](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/LICENSE)
- meta-llama/llama-models at 0e0b8c5: [`models/sku_list.py`](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/sku_list.py) (published architecture arguments), [`models/llama4/model.py`](https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama4/model.py); Llama 2 code: [meta-llama/llama `llama/model.py`](https://github.com/meta-llama/llama/blob/689c7f261b9c5514636ecc3c5fefefcbb3e6eed7/llama/model.py) at 689c7f2
- Weights and configs: [meta-llama/Meta-Llama-3-8B at 8cde5ca](https://huggingface.co/meta-llama/Meta-Llama-3-8B/tree/8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920) ([config.json](https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920/config.json), [original/params.json](https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920/original/params.json)); [meta-llama/Meta-Llama-3-8B-Instruct at 8afb486](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct/tree/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2) ([generation_config.json](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct/blob/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2/generation_config.json)); params.json of [Meta-Llama-3-70B at c824948](https://huggingface.co/meta-llama/Meta-Llama-3-70B/blob/c82494877ce7f6d7d317c56ec081328e382c72fe/original/params.json), [Llama-3.1-405B at b906e4d](https://huggingface.co/meta-llama/Llama-3.1-405B/blob/b906e4dc842aa489c962f9db26554dcfdde901fe/original/mp8/params.json) and [Llama-2-70b at 1cb3547](https://huggingface.co/meta-llama/Llama-2-70b/blob/1cb35477a31460038a66e8942e1d7a9a9d2162cb/params.json); [openai-community/gpt2 at 607a30d](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e)

All measured results come from our runs on CPU with the released April 2024 Llama 3 weights. The base model, meta-llama/Meta-Llama-3-8B at 8cde5ca, gave the norm and gate measurements, the base model's answers and its embedding rows; the chat model, meta-llama/Meta-Llama-3-8B-Instruct at 8afb486, gave the chat answer. Both were loaded with transformers, and the runs that record their environment used PyTorch 2.10.0 and transformers 5.3.0. Token counts and the chat prompt come from Meta's own `Tokenizer` and `ChatFormat` classes on the published vocabulary file. GPT-2's bias count is from its released weights (openai-community/gpt2 at 607a30d). The attention module was checked on random weights against `F.scaled_dot_product_attention` (PyTorch 2.10.0); the three spellings of the repeat were checked for this post with PyTorch 2.15.0. Parameter counts, feed-forward widths, cache sizes and FLOPs are computed from the published configs, and the 8B total equals the checkpoint's metadata. Numbers from the Llama 3 paper describe the 3.1 generation; the announcement and the model card describe the April 2024 models. Readings of single tokens and single prompts are mine and hold for those inputs.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
