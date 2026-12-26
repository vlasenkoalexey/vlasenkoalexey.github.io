---
title: "GPT-2: How Much of the Transformer Is Attention?"
date: 2026-12-23 12:01:00 -0800
description: "GPT-2 small read the way an engineer reads a model: attention as seven lines of PyTorch, walked on one real head of the released weights, then heads, the MLP, where all 124,439,808 parameters sit, the KV cache, sampling and one measured training step."
categories: [Machine Learning, Model Architectures]
tags: [model-architectures, gpt-2, transformers, attention, llm]
math: true
image:
  path: /assets/images/gpt-2-how-much-of-the-transformer-is-attention/hero.png
  alt: "GPT-2: how much of the transformer is attention? The model drawn bottom to top, from tokenizer and embeddings through 12 pre-norm blocks to an output layer tied to the embedding, beside a parameter bar: MLP 45.5%, attention 22.8% (outlined), embedding 31.0%."
---

> **The series: The Evolution of Model Architectures**
> 1. GPT-2: How Much of the Transformer Is Attention? (this post)
> 2. [BERT: How Does a Model Read in Both Directions?](/2026/12/bert-how-does-a-model-read-in-both-directions/)
> 3. [Llama 3: How Much Can a Dense Model Do?](/2026/12/llama-3-how-much-can-a-dense-model-do/)
> 4. [Llama 3.1: How Did 8K Become 128K?](/2026/12/llama-3-1-how-did-8k-become-128k/)
>
> Videos: [The Evolution of Model Architectures playlist](https://www.youtube.com/playlist?list=PLMq0mLmm2bto). All posts: [posts tagged model-architectures](/tags/model-architectures/).
{: .prompt-info }

{% include embed/youtube.html id='kvVZUmPPN1Q' %}

The paper that introduced the transformer was called "Attention Is All You Need". Yet in GPT-2 small attention holds under a quarter of the parameters; the MLPs hold almost half and the token embedding most of the rest. Attention is still the part to understand first, because it is the only place in the model where tokens exchange information.

This post keeps to what I would come back to look up: attention walked line by line on one real head, the rest of the block, where the parameters sit, generation, and one training step. The video also covers tokenization, embeddings, layer norm and where GPT-2 came from. The code is PyTorch written for the video, equivalent to the official TensorFlow code, and the numbers come from our runs on the released weights or from the published config.

## The model in one picture

![GPT-2 small drawn bottom to top as one column: text, the tokenizer (byte-level BPE), the token embedding wte with the position embedding wpe added to it, then one block drawn out and repeated 12 times (LayerNorm ln_1, self-attention attn, add; LayerNorm ln_2, MLP mlp, add), the final LayerNorm ln_f, and the output layer, tied to the token embedding by a dashed line, giving next-token logits. One short line beside each stage: text is cut into tokens; each token becomes 768 numbers; plus a vector for its position; each token reads the ones before it; each token is transformed alone; a score for each of 50,257 tokens.](/assets/images/gpt-2-how-much-of-the-transformer-is-attention/model.png)

_GPT-2 small, bottom to top: one block repeated 12 times between the embeddings and the output layer, which reuses the token embedding table._

A language model gives a probability for every possible next token. GPT-2 small cuts text into **tokens**, pieces with integer ids from a vocabulary of 50,257. Each id selects a row of a learned table, the **token embedding** `wte` (768 numbers per token), and a second learned table, the **position embedding** `wpe` (1,024 rows), adds a vector for each position, because attention by itself does not see the order of tokens. These vectors pass up through 12 identical blocks. At the top, a final layer norm `ln_f` and the output layer turn each token's vector into 50,257 scores, the **logits**, which a softmax turns into probabilities. The output layer has no matrix of its own: it scores each token by the dot product with that token's row of `wte` (`logits = h @ self.wte.weight.T`), which saves a second table of the same size.

Our running example is the sentence "The transformer block is the reference design.", 8 tokens.

Each block has two branches, and each adds its result to its input instead of replacing it:

```python
# What self.ln_1 and self.ln_2 (nn.LayerNorm(768)) compute, written out.
# Each token's vector is normalized on its own, over its 768 features:
def layer_norm(x, gain, bias, eps=1e-5):       # x: [B, T, 768]
    mean = x.mean(dim=-1, keepdim=True)        # [B, T, 1]: one mean per token
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)   # and one variance
    x = (x - mean) / torch.sqrt(var + eps)     # now mean 0, variance 1
    return gain * x + bias                     # learned gain and bias, [768]

# x: [B, T, 768] = [batch, tokens, model width]: the stream
def forward(self, x, past=None):
    a, present = self.attn(self.ln_1(x), past)  # norm first, then attend
    x = x + a                              # add the result to the stream
    m = self.mlp(self.ln_2(x))             # norm first, then the MLP
    x = x + m                              # add again
    return x, present                      # present: this block's new K, V
```

_`Block.forward`, PyTorch written for the video; equivalent to `src/model.py` lines 126-129 of openai/gpt-2. `layer_norm` spells out the math of `nn.LayerNorm` and gives the same result; it and the comments were added for this post._

The vector `x` that runs through all the blocks is the **residual stream**. Each branch reads a normalized copy of it (`ln_1`, `ln_2` are layer norms placed before the branch, called **pre-norm**) and adds a correction; the stream itself is never normalized inside a block. Each block makes a modest correction and leaves most of the stream as it was. The first branch, attention, is the only step that moves information between positions. The second, the MLP, works on each token on its own.

## Attention in seven lines

A token's meaning depends on its context: the vector for "is" starts out knowing nothing about "block" two positions earlier. Each position needs to gather information from earlier positions, with weights that depend on what those positions contain.

Attention does it as a soft dictionary lookup. Every token makes three vectors from its input with three learned matrices: a **query** (what it is looking for), a **key** (what it offers, for others to match) and a **value** (what it hands over if chosen). Each query is compared with every key, the scores become weights that sum to one, and the result is the weighted sum of the values. GPT-2 small runs 12 of these lookups side by side in every block, called **heads**, each with its own 64-number queries, keys and values; we follow one head and come back to the others below.

The formula, from the original transformer paper:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

$$Q$$, $$K$$ and $$V$$ are the queries, keys and values of all tokens stacked as rows (for one head and our sentence, 8 rows of 64 numbers each), and $$d_k$$ is the key width, 64. In PyTorch, with the mask that the formula leaves out:

```python
# q, k, v: [B, heads, T, 64]
#   B     batch: sequences processed together
#   heads 12 lookups side by side
#   T     tokens in the sequence
#   64    width of one head's query, key or value (d_k)
att = q @ k.transpose(-2, -1)        # scores [B, heads, T, T]: the last two
                                     # axes are [token that reads (query),
                                     #           token being read (key)]
att = att / math.sqrt(k.size(-1))    # scale by sqrt(d_k) = sqrt(64) = 8
ones = torch.ones(T, T, dtype=torch.bool, device=att.device)
mask = torch.triu(ones, diagonal=1)  # True above the diagonal: blocked
att = att.masked_fill(mask, float("-inf"))  # no token reads to its right
att = F.softmax(att, dim=-1)         # each row becomes weights that sum to 1
y = att @ v                          # [B, heads, T, T] @ [B, heads, T, 64]
                                     # -> [B, heads, T, 64]: per token, a
                                     # weighted blend of the values it may read
```

_From `Attention.forward`, PyTorch written for the video (dedented); the official function is `multihead_attn`, `src/model.py` lines 91-99. `q`, `k`, `v` have shape `[B, heads, T, 64]`. Comments added for this post._

Here are those lines on one real head of the released GPT-2 small, on our sentence: layer 4, head 3, where a layer is a block and both count from 0.

### Scores

`q @ k.transpose(-2, -1)` takes the dot product of every query with every key in one matrix multiply, `[8, 64] @ [64, 8] -> [8, 8]`. A dot product is large when two vectors point the same way, so a high score means this key offers what that query is looking for. **Each row is a token that reads, each column a token being read.**

![The 8 x 8 raw scores of layer 4, head 3 on the sentence, from -35.6 to 13.0, rows the reading token, columns the token read. In the row of 'is' the cell at 'block', 1.4, is ringed; beside the table, the formula and the code with the first line lit.](/assets/images/gpt-2-how-much-of-the-transformer-is-attention/raw-scores.png)

_Raw scores of one real head: among the tokens up to "is", its row scores "block" highest._

In the row of "is", among itself and the earlier tokens, the highest score by far is at "block". This also shows why queries and keys get separate matrices. With a single matrix the score from token i to token j, $$(x_i W)\cdot(x_j W)$$, would equal the score from j to i; on this head, making the queries with the key matrix gives an exactly symmetric table. The real table is not symmetric: "is" scores "block" high, and "block" scores "is" low. Looking for something and being found are different relations.

### Scale

The second line divides every score in the table, all T x T dot products, by one fixed number: $$\sqrt{d_k}$$, the square root of the width of a key. In GPT-2 small a head is 64 wide, so each score is divided by 8. It is a constant, not a learned weight, and it is applied before the softmax.

The reason is the softmax that follows. A softmax is sensitive to the size of its inputs: scores of 1, 2 and 3 give a soft spread of weights, and scores of 10, 20 and 30 put almost everything on the largest one. And the size of a dot product depends on how many terms it adds up. A score is a sum of $$d_k$$ products, one per feature; if the entries of q and k are independent with mean 0 and variance 1, that sum has variance $$d_k$$, so a typical score is about $$\sqrt{d_k}$$ in size. Wider heads would therefore produce larger scores and sharper softmaxes for no reason other than their width.

Dividing by $$\sqrt{d_k}$$ cancels that growth: the scores come out at about the same size whatever the head width. On our head, without the division the row of "is" would put all of its weight on one token; with it, "block" gets about two thirds and the other tokens share the rest. The paper's stated reason is training: a softmax that is nearly one-hot passes almost no gradient back. (The head was trained with the division, so this is not how a model trained without it would behave.)

### Mask

GPT-2 is trained to predict the next token at every position: position 3 predicts the token at position 4, so position 3 must not read position 4. In the table, where row i reads column j, that means every cell with j greater than i has to be switched off: everything above the diagonal.

`torch.triu` builds exactly that triangle. It keeps the upper triangle of a matrix and zeroes the rest, and `diagonal=1` moves the boundary one step above the main diagonal, so the diagonal itself (a token reading itself) stays allowed. On a matrix of True values, for 4 tokens:

```python
ones = torch.ones(4, 4, dtype=torch.bool)
mask = torch.triu(ones, diagonal=1)
# tensor([[False,  True,  True,  True],    row 0 may read column 0 only
#         [False, False,  True,  True],    row 1: columns 0-1
#         [False, False, False,  True],    row 2: columns 0-2
#         [False, False, False, False]])   row 3: everything so far
```

_True marks a blocked cell. The mask is `[T, T]` and broadcasts over the batch and head axes of `att`._

`masked_fill(mask, float("-inf"))` then writes minus infinity into the blocked cells. The mask is applied to the scores, before the softmax, because the softmax turns minus infinity into a weight of exactly 0 and renormalizes the cells that remain, so every row still sums to one. Zeroing the weights after the softmax would leave rows that no longer sum to one.

The same triangle is written in several ways, and you will meet all of them:

```python
# 1. Boolean mask + masked_fill (the lines above)
att = att.masked_fill(torch.triu(ones, diagonal=1), float("-inf"))

# 2. Additive mask: 0 where reading is allowed, -inf where it is not,
#    added to the scores (Llama's reference code builds it this way)
add = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
att = att + add

# 3. Multiply and subtract, with b = 1 on and below the diagonal
#    (the official GPT-2 code; -1e10 stands in for -inf)
b = torch.tril(torch.ones(T, T))
att = att * b - 1e10 * (1 - b)

# 4. Let PyTorch do scale, mask, softmax and values in one call
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

_Four equivalent spellings, written for this post. Form 3 mirrors `mask_attn_weights` in openai/gpt-2 `src/model.py`; form 2 mirrors meta-llama/llama3 `llama/model.py`._

Many PyTorch ports also build the triangle once, for the longest context, store it as a buffer in the module and slice it to `[:T, :T]` on each call, instead of rebuilding it. The official code's -1e10 has the same effect as minus infinity at ordinary score sizes.

The triangle is used three times in this post. In the forward pass it keeps each token from reading later ones. In training it is what lets one pass make T - 1 predictions at once, because no prediction can see its own answer. And in generation it is why earlier keys and values never change and can be cached. The later sections come back to the last two.

### Softmax and values

The softmax turns each row of scores $$s_{ij}$$ into weights that sum to one, and `y = att @ v` blends the values with them:

$$
w_{ij} = \frac{\exp(s_{ij})}{\sum_{j'} \exp(s_{ij'})}, \qquad y_i = \sum_j w_{ij}\, v_j
$$

Here $$s_{ij}$$ is `att[..., i, j]` after scaling and masking, the sum runs over the row (`dim=-1`), and $$v_j$$ is token j's value. For "is": $$y = 0.06\, v_{\text{The}} + 0.23\, v_{\text{transformer}} + 0.65\, v_{\text{block}} + 0.06\, v_{\text{is}}$$.

![The 8 x 8 weights of the same head, zeros above the diagonal, every row summing to 1; row 'is' 0.06, 0.23, 0.65, 0.06. Beside it the seven code lines, each linked to the stage it produces.](/assets/images/gpt-2-how-much-of-the-transformer-is-attention/weights-times-values.png)

_The weights of the same head, and the seven lines with the stage each one produces._

Each token gets one 64-number vector: what this head gathered for it. Our attention core matches PyTorch's `F.scaled_dot_product_attention(..., is_causal=True)`, and the whole model with the released weights reproduces the logits of Hugging Face's `GPT2LMHeadModel` on our sentence up to float rounding.

## Heads, the output projection and the MLP

One head gives each token one blend, but a token may need several things at once, such as the previous word and the subject of the sentence. GPT-2 small runs 12 heads side by side. One layer, `c_attn`, makes queries, keys and values for all heads at once (768 features in, 2,304 out), and the heads become one more tensor axis:

```python
# x: [B, T, C] = [batch, tokens, model width 768]
# one matrix makes all three: [B, T, 768] -> [B, T, 2304] -> 3 x [B, T, 768]
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
# cut the width into 12 heads of 64, then move the head axis forward:
#   view:      [B, T, 768]    -> [B, T, 12, 64] = [batch, tokens, heads, d_k]
#   transpose: [B, T, 12, 64] -> [B, 12, T, 64] = [batch, heads, tokens, d_k]
# so that the matrix products below run per head, over tokens
q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
...                                   # the seven lines above, on all heads
# put the 12 heads side by side again:
#   [B, 12, T, 64] -> [B, T, 12, 64] -> [B, T, 768] = [batch, tokens, width]
y = y.transpose(1, 2).contiguous().view(B, T, C)
y = self.c_proj(y)                    # output projection, 768 -> 768
```

_From `Attention.forward`; the seven lines above run in the gap. Comments added for this post._

Each head's 64 query features are computed from all 768 input features; the split only slices the projected result. Twelve heads of 64 cost about the same as one head of 768, and they specialize: on our sentence, one head of layer 4 puts nearly all of its weight on the previous token at every position.

Merging puts the 12 results side by side, head h at features 64h to 64h + 63, which on its own would confine each head to its own slice of the stream. The **output projection**, $$W^O$$ in the paper and `c_proj` in the code (768 x 768 plus a bias), maps each head's 64 numbers to a full-width update and sums the updates; in the released weights, most of a head's update lands outside its own slice.

The **MLP** then transforms each token on its own: 768 features widen to 3,072, pass through a nonlinearity, and come back to 768. Without the nonlinearity the two matrices would collapse into one. GPT-2 uses the tanh approximation of **GELU**, $$0.5\,x\,(1 + \tanh(\sqrt{2/\pi}\,(x + 0.044715\,x^3)))$$, a smooth relative of ReLU:

```python
self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)     # 768 -> 3072
self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)   # 3072 -> 768
...
h = gelu(self.c_fc(x))         # widen and apply the nonlinearity
return self.c_proj(h)          # back to 768, to be added to the stream
```

_From the `MLP` class, PyTorch written for the video; equivalent to `src/model.py` lines 115-120. Comments added for this post._

Attention has four width-by-width matrices (queries, keys, values, output); the MLP has two, each four times as large. So every block's MLP holds almost exactly twice the parameters of its attention.

## Where the parameters sit

Every count is a product of shapes from the code, computed from the published config:

| part | formula | parameters | share |
|---|---|---:|---:|
| token embedding `wte` | 50,257 x 768 | 38,597,376 | 31.02% |
| position embedding `wpe` | 1,024 x 768 | 786,432 | 0.63% |
| attention, 12 blocks | 12 x (`c_attn` 1,771,776 + `c_proj` 590,592) | 28,348,416 | 22.78% |
| MLP, 12 blocks | 12 x (`c_fc` 2,362,368 + `c_proj` 2,360,064) | 56,669,184 | 45.54% |
| layer norms | (2 x 12 + 1) x 2 x 768 | 38,400 | 0.03% |
| output layer | tied to `wte` | 0 | 0% |
| **total** | | **124,439,808** | |

![The same accounting as a table above a bar drawn to scale: token embedding 38.6M, a thin sliver for positions, attention 28.3M, MLP 56.7M.](/assets/images/gpt-2-how-much-of-the-transformer-is-attention/parameters.png)

_Where the 124,439,808 parameters sit; the bar is to scale (computed from the published config, ours)._

In this model attention is the smallest of the three large parts. The larger released sizes stack the same block deeper and wider, up to about 1.5 billion parameters in 48 layers of width 1,600.

For serving, three more numbers matter. All parameters are active for every token. The key-value cache described next takes 2 x 12 layers x 768 x 4 bytes, about 74 KB per token in float32, the precision of the released weights, or about 75 MB for a full 1,024-token context. One forward pass for one token at full context costs about 285 million FLOPs, counting two per multiply-add.

## Generation, the KV cache and sampling

Generating text is a loop: take the logits at the last position, pick a token, append it, run again. Because of the causal mask, earlier tokens never see later ones, so their keys and values never change. The **key-value (KV) cache** keeps them for every layer, and each new step computes only the new token's query, key and value; its query then reads all cached keys and blends all cached values:

```python
# X: [B, T] token ids; logits: [B, T, 50257] = [batch, tokens, vocabulary]
logits, past = model(X)               # one full pass over the prompt
for i in range(n_new):
    logits = logits[:, -1, :] / temperature   # last position: [B, 50257]
    next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
    X = torch.cat([X, next_id], dim=1)        # append the sampled token
    if i == n_new - 1:
        break
    # feed ONLY the new token; earlier keys and values come from the cache
    logits, present = model(next_id, past=past)
    past = torch.cat([past, present], dim=-2) # grow the cache by one position
return X
```

_The body of `generate`, PyTorch written for the video (dedented); equivalent to `src/sample.py` lines 62-72, without top-k and top-p. Comments added for this post._

`past` holds keys and values with shape `[B, layers, 2, heads, T, 64]`: batch, the 12 layers, 2 for keys and values, the 12 heads, the tokens cached so far, and the head width. Only the T axis grows, and inside attention the new key and value are concatenated after the cached ones (`src/model.py` lines 104-108). On the released weights, feeding 7 tokens, keeping their keys and values and then feeding only the 8th gives the same last-row logits as one full pass over all 8, up to float rounding. The vocabulary has one special end-of-text token, which marks a document boundary, but the official sampler never stops at it; it always writes a fixed number of tokens.

**Sampling** draws the next token at random from the probabilities instead of always taking the most likely one. Three knobs shape the draw. **Temperature** $$T$$ divides the logits $$z$$ before the softmax, $$p_i = \mathrm{softmax}(z_i / T)$$. **Top-k** keeps the k most likely tokens. **Top-p** (nucleus sampling) keeps the smallest set of most likely tokens whose probabilities add up to at least p. Both then renormalize:

```python
# temperature: t < 1 sharpens the distribution, t > 1 flattens it
p = F.softmax(z / t, dim=-1)

# top-k: keep the k largest logits, push the rest to (almost) minus infinity
values, _ = torch.topk(z, k)
zk = torch.where(z < values[-1], torch.full_like(z, -1e10), z)
pk = F.softmax(zk, dim=-1)

# top-p: keep the smallest set of top tokens whose probabilities sum to p
sorted_logits = z.sort(descending=True).values
cumulative_probs = F.softmax(sorted_logits, dim=-1).cumsum(0)
n = max(int((cumulative_probs <= p).sum()) - 1, 0)   # index of the cut
z = torch.where(z < sorted_logits[n], torch.full_like(z, -1e10), z)
```

_PyTorch written for the video, three separate pieces: temperature, then top-k and top-p as in the official `top_k_logits` and `top_p_logits` (`src/sample.py` lines 5-40). `z` is the last row of logits and `t` the temperature; `p` is the probabilities in the first line and the top-p budget in the last piece. Comments added for this post._

After "The transformer block is", the most likely token, " a", has a probability of about 24% at temperature 0.7 and under 2% at 1.5. Top-k always keeps the same number of tokens, however sure the model is; here, 40 tokens cover well under half of the probability. Top-p adapts to the position: at p = 0.9 it keeps about a hundred tokens where the model is confident and many thousands where it is not.

![The probability kept by the most likely tokens against the number kept (log scale), for three positions of the sentence, with a line at p = 0.9 crossed at 116, 1,201 and 14,394 tokens and a marker at k = 40; on the right the top-p formula and code.](/assets/images/gpt-2-how-much-of-the-transformer-is-attention/top-p.png)

_Top-p sets a budget of probability instead of a count, so the kept set changes with the position._

The official code defaults to no truncation (`top_k=0`, `top_p=1`); the paper's samples used k = 40.

## Training in one step

Training runs the same forward pass, with no sampling and no cache, and corrects the model at every position. The objective, as GPT-2's predecessor GPT (2018) writes it, maximizes the log probability of each token given the ones before it:

$$
L(U) = \sum_i \log P(u_i \mid u_{i-k}, \ldots, u_{i-1}; \Theta)
$$

$$U$$ is the token sequence (`X`), $$k$$ the context window, $$\Theta$$ all parameters. In code it is cross-entropy between the logits at every position but the last and the same ids shifted left by one. The official repository has no training code, so this step is ours:

```python
logits, _ = model(X)          # one forward pass: all 7 prefixes at once
# X: [B, T] ids; logits: [B, T, n_vocab] = [batch, tokens, vocabulary]
# shift by one: the logits at position t are scored against token t + 1
#   logits[:, :-1] -> [B, T-1, n_vocab]   predictions at positions 0..T-2
#   X[:, 1:]       -> [B, T-1]            the tokens that really came next
loss = F.cross_entropy(logits[:, :-1].reshape(-1, n_vocab),
                       X[:, 1:].reshape(-1))
loss.backward()               # p.grad for every weight p
with torch.no_grad():
    for p in model.parameters(): p -= lr * p.grad   # plain SGD step
```

_One plain gradient-descent step, PyTorch written for the video (re-wrapped to fit); `n_vocab` is 50,257. Comments added for this post._

Our 8 tokens give 7 examples, each a prefix and the token that really follows, and the causal mask lets one pass compute all of them. The released model finds " is" likely after "The transformer block", so that example has a small loss, and " transformer" very unlikely after "The", so that one has a large loss.

The loss is the mean over the 7 examples. One small step lowers it on this sentence, a larger step lowers it more, and a step that is too large overshoots and makes it worse than before.

![The 7 prefixes of the sentence with each target's probability after one step, the training-step code, and loss bars: before 5.71, lr 1e-4 5.04, lr 1e-3 2.70, lr 1e-2 14.1.](/assets/images/gpt-2-how-much-of-the-transformer-is-attention/training-step.png)

_One measured step on one sentence: the mechanics of an update, not GPT-2's recipe._

Real training repeats this over billions of tokens in batches of 512 sequences of 1,024 tokens, with an optimizer that adapts the step per weight; the GPT-2 paper does not say which optimizer, learning rates or schedule it used.

## Three things to watch

If I had to run this model, I would watch three places:

- **The dense MLP**: almost half of the parameters, and every token passes through all of them.
- **Full attention**: every layer builds a T x T table per head, so the work grows with the square of the length, and the KV cache grows with every token.
- **The position table**: `wpe` has 1,024 rows, added once at the input, and there is no row 1,024.

Later models changed these slots. Llama 3 keeps GPT-2's pre-norm wiring and swaps the parts: a simpler norm (RMSNorm), positions applied as rotations of queries and keys in every layer instead of a table (rotary embeddings), key-value heads shared by several query heads (in the 8B model, 32 query heads share 8, which shrinks the cache) and a gated MLP (SwiGLU), with an untied output layer. BERT (2018) took the other branch of the 2017 design: an encoder with no causal mask, so every token reads in both directions.

## Sources

Papers:

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762v7) (arXiv v7): sections 3.1-3.5
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (GPT, 2018)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2): sections 2-3
- [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859v3); [GELUs](https://arxiv.org/abs/1606.08415v5); [Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027v3); [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745v2)
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909v5); [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473v7); [Key-Value Memory Networks for Directly Reading Documents](https://arxiv.org/abs/1606.03126v2); [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913v2)
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751v2) (top-p, 3.1); [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens); [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112v4)
- [BERT](https://arxiv.org/abs/1810.04805v2); [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783v3); [LLaMA](https://arxiv.org/abs/2302.13971v1); [RoFormer](https://arxiv.org/abs/2104.09864v5); [GQA](https://arxiv.org/abs/2305.13245v3); [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202v1); [RMSNorm](https://arxiv.org/abs/1910.07467v1)

Code and weights:

- openai/gpt-2 at [9b63575](https://github.com/openai/gpt-2/tree/9b63575ef42771a015060c964af2c3da4cf7c8ab): `src/model.py` ([mask](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/model.py#L58-L66), [attention and cache](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/model.py#L69-L112), [MLP](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/model.py#L115-L120), [block](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/model.py#L123-L130), [model and tied output](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/model.py#L147-L174)), `src/sample.py` ([top-k, top-p](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/sample.py#L5-L40), [loop](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/sample.py#L62-L93)), [`src/encoder.py`](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/encoder.py), [`src/generate_unconditional_samples.py`](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/generate_unconditional_samples.py), [README](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/README.md), [model card](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/model_card.md), [license](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/LICENSE); top-p added in [ac5d522](https://github.com/openai/gpt-2/commit/ac5d52295f8a1c3856ea24fb239087cc1a3d1131); [gpt-2-output-dataset README](https://github.com/openai/gpt-2-output-dataset/blob/b76f67c651fea691b37abe01a6de762bc43330e7/README.md) at b76f67c
- Weights and configs: [openai-community/gpt2 at 607a30d](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) ([config.json](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json), [merges.txt](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/merges.txt)); configs of [gpt2-medium](https://huggingface.co/openai-community/gpt2-medium/blob/6dcaa7a952f72f9298047fd5137cd6e4f05f41da/config.json), [gpt2-large](https://huggingface.co/openai-community/gpt2-large/blob/32b71b12589c2f8d625668d2335a01cac3249519/config.json), [gpt2-xl](https://huggingface.co/openai-community/gpt2-xl/blob/15ea56dee5df4983c59b2538573817e1667135e2/config.json)
- Llama 3: [meta-llama/llama3 `llama/model.py`](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py) at a0940f9

All measured numbers come from our runs of the PyTorch written for the video, on CPU, with the released GPT-2 small weights (openai-community/gpt2 at 607a30d). The attention tables, the output-projection check, the stream measurements, sampling and the training step used PyTorch 2.10.0 (transformers 5.3.0 for the tokenizer only). Earlier runs used PyTorch 2.15.0 and transformers 5.23.0: the comparison with `GPT2LMHeadModel`, the sampled draw, the previous-token head, and the check of the attention core (with random weights). The cache check ran on the released weights with PyTorch 2.10.0 and transformers 5.3.0. Counts, cache sizes and FLOPs are computed from the published configs. Readings of single heads are mine and hold for this sentence.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
