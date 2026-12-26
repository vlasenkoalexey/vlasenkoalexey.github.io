---
title: "BERT: How Does a Model Read in Both Directions?"
date: 2026-12-23 12:02:00 -0800
description: "BERT-Base read the way an engineer reads a model: the input built for sentence pairs, the one attention line that differs from GPT-2, what the open mask costs, masked-token pretraining with the 80/10/10 rule, fine-tuning with one small layer per task on real checkpoints, and where its 110 million parameters sit."
categories: [Machine Learning, Model Architectures]
tags: [model-architectures, bert, transformers, attention, llm]
math: true
image:
  path: /assets/images/bert-how-does-a-model-read-in-both-directions/hero.png
  alt: "BERT: how does a model read in both directions? A row of input chips, [CLS] sentence A [SEP] sentence B [SEP], with attention arcs going both ways, a bar of 12 encoder blocks above it, one vector per input chip, and a small task head on the [CLS] vector answering 'contradiction'."
---

> **The series: The Evolution of Model Architectures**
> 1. [GPT-2: How Much of the Transformer Is Attention?](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/)
> 2. BERT: How Does a Model Read in Both Directions? (this post)
> 3. [Llama 3: How Much Can a Dense Model Do?](/2026/12/llama-3-how-much-can-a-dense-model-do/)
> 4. [Llama 3.1: How Did 8K Become 128K?](/2026/12/llama-3-1-how-did-8k-become-128k/)
>
> Videos: [The Evolution of Model Architectures playlist](https://www.youtube.com/playlist?list=PLMq0mLmm2bto). All posts: [posts tagged model-architectures](/tags/model-architectures/).
{: .prompt-info }

{% include embed/youtube.html id='qe_v5FdE6Vg' %}

GPT-2 writes text, one token after another. BERT (2018) was built for a different kind of problem: read a text and decide something about it. Does this sentence contradict that one? Where in this passage is the answer? Which of these words are names? For each of them a model should see every word together with the words on both sides of it.

The answer to the title is one line of attention code: in BERT the attention mask is open in both directions, so every token reads every other token. That rules out GPT-2's training task, predicting the next token, because the next token is already in view, so BERT is trained to fill in blanks instead.

This post builds on the [GPT-2 post](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/) and only recaps what that post explains. The code is PyTorch written for the video and checked against the official code; results come from our runs on the released weights and on public fine-tuned checkpoints.

## The model in one picture

![BERT-Base drawn bottom to top as one column: text, the WordPiece tokenizer, the token embedding with the position embedding and the segment embedding added to it, a LayerNorm on the sum, then one encoder layer drawn out and repeated 12 times (self-attention, add, LayerNorm; MLP, add, LayerNorm: the norm after each add), giving one vector per token, with the pooler on [CLS] as a side branch for one vector for the whole input. One short line beside each stage: text is cut into tokens (30,522); each token becomes 768 numbers; plus its position and its sentence; each token reads all the others; each token is transformed alone.](/assets/images/bert-how-does-a-model-read-in-both-directions/model.png)

_BERT-Base, bottom to top: three embeddings summed and normalized, one layer repeated 12 times with the norm after each add, and vectors at the output: no next-token layer._

BERT is the encoder of the 2017 transformer, the half that reads the whole input; GPT and GPT-2 kept the decoder, the half that writes. Read bottom to top, WordPiece turns text into token ids, and each token starts as the sum of a token, a segment and a position embedding, normalized once. Twelve encoder layers then refine all tokens together, each with attention and an MLP. At the top come one vector per token, a pooler on the first token (a special `[CLS]` token), and a small head for the task. BERT-Base has GPT-2 small's shape, 12 layers of width 768 with 12 heads, takes at most 512 tokens and has about 110 million parameters.

### Next to GPT-2

![GPT-2 small and BERT-Base drawn bottom to top, side by side, shared parts muted. BERT: text, WordPiece, token, position and segment embeddings, a LayerNorm, 12 post-norm encoder layers, then a pooler with the NSP head and an MLM head. Five numbered markers: 1 input built for pairs, 2 mask open in both directions, 3 norm after the add, 4 vectors out with a task head on top, 5 training fills in the blanks.](/assets/images/bert-how-does-a-model-read-in-both-directions/model-map.png)

_BERT-Base next to GPT-2 small: the same parts, muted, and the five differences, numbered._

The parts that did not change are explained in the [GPT-2 post](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/). Five things differ, and each has a section below:

1. The input is built for pairs of sentences ([the input](#the-input-built-for-pairs)).
2. The attention mask is open in both directions ([attention](#attention-with-the-mask-open)).
3. The layer norm sits after each add, not before each part ([the block](#the-block-and-what-comes-out)).
4. The output is a vector per token with a task head on top, not next-token logits ([fine-tuning](#fine-tuning-one-new-layer-per-task)).
5. Training fills in blanks instead of predicting the next token ([pretraining](#pretraining-fill-in-the-blanks)).

## Four problems, one recipe

The BERT paper sorts its tasks into four layouts. We ran each on a public checkpoint fine-tuned for that task:

- **A pair of sentences to a label.** In MNLI (natural language inference) the model reads a premise and a hypothesis and answers whether the hypothesis follows (entailment), contradicts it, or neither (neutral). For "The encoder reads the whole sentence at once." and "The encoder reads one token at a time." it answers contradiction.
- **One sentence to a label**, such as a review to positive or negative.
- **A question and a passage to an answer span**, given as a start and an end position in the passage.
- **A sentence to one tag per word**, such as person, place or organization.

![The four task layouts as a 2 x 2 grid. Sentence pair to a label: entailment 0.014, neutral 0.127, contradiction 0.859. Single sentence 'this explanation is clear and useful .' to positive 1.000. Question 'what is the capital of france ?' with a passage: start and end both on 'paris'. Sentence 'Ada moved from Paris to work at Google in 2018 .' to tags PER, LOC, ORG on Ada, Paris and Google, O elsewhere.](/assets/images/bert-how-does-a-model-read-in-both-directions/tasks.png)

_The paper's four layouts, each run on a fine-tuned checkpoint. Nothing is generated._

In each of them the words on both sides help. BERT's answer is one recipe for all four: pretrain one model on plain text, then fine-tune a copy per task with one small layer on top. In 2018 that gave the best published results on eleven language tasks.

## The input, built for pairs

As in GPT-2, text becomes tokens and each token id selects a row of a learned table. BERT's tokenizer, WordPiece, cuts each word separately, so no token contains a space, and marks a piece that continues a word with `##`: "encoder" becomes `en ##code ##r`. The common checkpoint is uncased (text is lower-cased) and has 30,522 entries.

The pair tasks decide the format. BERT packs both sentences into one sequence, so that attention can compare every token of one with every token of the other:

- `[CLS]` at position 0 stands for no word; its final vector is what a sentence-level classifier reads.
- `[SEP]` closes each sentence.
- A **segment embedding** adds one learned vector to every token of sentence A (with `[CLS]` and the first `[SEP]`) and another to every token of B. A single sentence is sent as A alone.

The premise and hypothesis above become 25 tokens, 13 in segment A and 12 in B. Each token starts as the sum of three learned rows, then one layer norm:

$$
x_i = \mathrm{LayerNorm}\left(E_{\text{tok}}[t_i] + E_{\text{seg}}[s_i] + E_{\text{pos}}[i]\right)
$$

$$t_i$$ is the token id at position $$i$$ and $$s_i$$ its segment, 0 or 1. The three tables are `word_embeddings`, `token_type_embeddings` and the learned `position_embeddings`, as in the code:

```python
class Embeddings(nn.Module):           # bert.embeddings
    def __init__(self, vocab_size=30522, C=768, max_pos=512, n_seg=2,
                 eps=1e-12):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, C)    # [30522, 768]
        self.position_embeddings = nn.Embedding(max_pos, C)   # [512, 768]
        self.token_type_embeddings = nn.Embedding(n_seg, C)   # [2, 768]
        self.LayerNorm = nn.LayerNorm(C, eps=eps)

    # input_ids, token_type_ids: [B, T] = [batch, tokens], integer ids
    def forward(self, input_ids, token_type_ids):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device)  # 0 .. T-1, T <= 512
        # each lookup returns one 768-wide row per id:
        x = (self.word_embeddings(input_ids)    # [B, T, 768]
             + self.position_embeddings(pos)    # [T, 768], the same for
                                                # every sequence: broadcast
             + self.token_type_embeddings(token_type_ids))  # [B, T, 768]
        # x: [B, T, 768] = [batch, tokens, model width]
        return self.LayerNorm(x)    # normalize each token's 768 numbers


# What self.LayerNorm (nn.LayerNorm(768, eps=1e-12)) computes, written out.
# Each token's vector is normalized on its own, over its 768 features:
def layer_norm(x, gain, bias, eps=1e-12):      # x: [B, T, 768]
    mean = x.mean(dim=-1, keepdim=True)        # [B, T, 1]: one mean per token
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)   # and one variance
    x = (x - mean) / torch.sqrt(var + eps)     # now mean 0, variance 1
    return gain * x + bias                     # learned gain and bias, [768]
```

_The `Embeddings` module, PyTorch written for the video (re-wrapped to fit); equivalent to `embedding_lookup` and `embedding_postprocessor` in `modeling.py` of google-research/bert. `layer_norm` spells out the math of `nn.LayerNorm` and gives the same result; it and the comments were added for this post._

The position table has 512 rows, a hard limit on the whole input, so longer text has to be cut or split into windows.

![The 25 tokens of the pair with three rows of strips under them: token, segment (0 under the 13 tokens of A, 1 under the 12 of B) and position; below, the formula with its legend and the Embeddings.forward code.](/assets/images/bert-how-does-a-model-read-in-both-directions/input.png)

_Each token starts as its token row plus its segment row plus its position row, then one LayerNorm._

A model fine-tuned on pairs relies on the segments: on the MNLI checkpoint, giving both of our sentences segment 0 flips its answer from contradiction to entailment (one example, not a general measurement).

## Attention with the mask open

Attention is the same computation as in GPT-2: queries scored against keys, scaled, masked, a softmax per row, and a weighted sum of the values. The [GPT-2 post](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/#attention-in-seven-lines) walks through it, including [why the scores are scaled](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/#scale) and [how the causal triangle is built](/2026/12/gpt-2-how-much-of-the-transformer-is-attention/#mask). In BERT only the mask line differs:

```python
# q, k, v: [B, heads, T, 64] = [batch, heads, tokens, head width]
# mask:    [B, T] = [batch, tokens]; True for a real token, False for [PAD]
att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
# att: [B, heads, T, T]; last two axes = [token that reads (query),
#                                         token being read (key)]
att = att.masked_fill(~mask[:, None, None, :], float("-inf"))
# ~mask is True at [PAD]; [:, None, None, :] makes it [B, 1, 1, T]: the
# token axis lands on the KEY axis and is repeated over heads and query
# rows, so every row loses the same [PAD] columns
att = F.softmax(att, dim=-1)     # along each row; -inf becomes weight 0
y = att @ v                      # [B, heads, T, T] @ [B, heads, T, 64]
                                 # -> [B, heads, T, 64]
```

_From `SelfAttention.forward`, PyTorch written for the video (dedented); equivalent to `attention_layer` in `modeling.py` of google-research/bert. Comments added for this post._

In GPT-2 this line receives a `[T, T]` triangle that is True above the diagonal, so no token reads to its right. In BERT there is no triangle: with no padding the mask is all True, nothing is filled, and every token reads every token. That is the whole difference between the two attention layers.

### Padding: columns, not rows

The mask still has one job. The sequences of a batch must have the same length, so shorter ones are filled with `[PAD]` tokens, which the input's `attention_mask` marks with 0 (`mask` in the code is that tensor as booleans). No token should read a `[PAD]` token, so the cells to switch off are the `[PAD]` columns, in every row. Hence `[:, None, None, :]`: of the scores' axes `[batch, heads, query, key]`, the mask fills the first and the last, and its size-1 axes broadcast over heads and query rows. The official code spells it as an addition before the softmax, where the exponential of -10000 is zero in float32:

```python
# the additive spelling (official code), with mask [B, T] of 1 and 0:
adder = (1.0 - mask[:, None, None, :].float()) * -10000.0  # [B, 1, 1, T]
att = att + adder                    # [PAD] columns pushed to -10000
```

_Written for this post, following `modeling.py` lines 705-716 of google-research/bert; on the released weights both spellings give identical hidden states._

The `[PAD]` rows are not blocked: a `[PAD]` token still reads the real tokens and computes an output. That is harmless, because attention is the only place where positions exchange information and every layer blocks the `[PAD]` columns, so a `[PAD]` output never reaches a real token. On the released weights the real positions come out the same with or without padding, up to float rounding.

![A 12 x 12 attention table for a 9-token input padded with three [PAD] tokens: the three [PAD] columns read 0.00 in every row, the [PAD] rows at the bottom are still filled with weights over the real tokens, and a diagram shows a [PAD] row's output going up through the per-position MLP and being blocked in the next attention.](/assets/images/bert-how-does-a-model-read-in-both-directions/padding.png)

_The mask blocks the `[PAD]` columns in every row; the `[PAD]` rows are computed, but nothing ever reads them._

### Two sentences reading each other

On our pair the table has four quarters: each sentence reading itself, and each reading the other, the comparison the pair task needs. Averaged over all 144 heads (12 per layer), about a sixth of a word's attention crosses to the other sentence, in some heads more than half. GPT-2's causal mask would close the quarter where the premise reads the hypothesis.

![The 25 x 25 attention weights of layer 9, head 8 on the pair, split into quarters A reads A, A reads B, B reads A, B reads B; the words 'the', '##code' and 'reads' linked across the two sentences; the top-right quarter marked 'GPT-2's mask: A reads B: 0 of 156 cells open'.](/assets/images/bert-how-does-a-model-read-in-both-directions/cross-attention.png)

_One head on the pair: more than half of each sentence's weight lands on the other. A causal mask would close the top-right quarter._

## What the open mask costs

The open mask has a price in two places. The first is training: predicting the next token only works if the triangle hides the answer, so BERT needs a different training task.

The second shows when the model runs. Change one word in the middle of our premise, "sentence" to "paragraph", and BERT's final vector changes at every position, before and after the change: "reads" keeps its token and embedding row, but its final vector moves. These are **contextual embeddings**, one vector per occurrence of a word, computed from the whole input. Force a causal mask onto the same weights (an illustration only) and the positions before the change do not move at all, which is the property a decoder's KV cache relies on. An encoder has nothing to cache: every call recomputes every position.

![Left, two mask grids: encoder (BERT) open, 81 of 81 cells; decoder (GPT-2) causal, 45 of 81. Right, bars of how much each position's final vector changes when 'sentence' becomes 'paragraph': every position moves under BERT's mask; with a causal mask forced on the same weights, positions before the change stay at 0.00.](/assets/images/bert-how-does-a-model-read-in-both-directions/open-mask-cost.png)

_Change one word: under BERT's mask every position moves; under a forced causal mask, nothing before the change does._

## The block, and what comes out

The block has GPT-2's two parts, attention and an MLP, with identical parameter counts. The difference is where the layer norm sits:

$$
\text{pre-norm (GPT-2):}\quad x \leftarrow x + f(\mathrm{LN}(x)) \qquad\qquad \text{post-norm (BERT):}\quad x \leftarrow \mathrm{LN}(x + f(x))
$$

$$x$$ is the residual stream, $$f$$ is attention or the MLP, and LN a layer norm. GPT-2 normalizes a copy of the stream on its way into each part; BERT adds first and then normalizes the stream itself, the layout of the 2017 transformer:

```python
class AddNorm(nn.Module):  # attention.output and output in the checkpoint
    def __init__(self, d_in, C=768, eps=1e-12):
        super().__init__()
        self.dense = nn.Linear(d_in, C)  # attention: 768 -> 768;
                                         # MLP down-projection: 3072 -> 768
        self.LayerNorm = nn.LayerNorm(C, eps=eps)

    # h: the part's output; x: the stream, [B, T, 768]
    def forward(self, h, x):
        # add, THEN normalize (layer_norm as written out above)
        return self.LayerNorm(x + self.dense(h))

# Layer.forward, one block:
x = self.attention.output(self.attention.self(x, mask), x)  # LN(x+Attn(x))
x = self.output(self.intermediate(x), x)  # LN(x + MLP(x)); intermediate =
                                          # gelu(dense(x)): [B, T, 3072]
```

_`AddNorm` and the body of `Layer.forward`, PyTorch written for the video (dedented); equivalent to `transformer_model` in `modeling.py` of google-research/bert. Comments added for this post._

Because the stream leaving every block is already normalized, BERT has no final layer norm. The paper gives no reason for post-norm beyond following the original; a later study trained BERT both ways and found pre-norm easier to train, with no learning-rate warm-up needed.

![Left, the GPT-2 block with its norms before each part and the BERT block with its norms after each add, both with equal attention and MLP parameter bars. Right, the two formulas, BERT's two add-and-norm lines, and a card: post-norm BERT used 10k warm-up steps at peak 1e-4; pre-norm trained with no warm-up at 3e-4.](/assets/images/bert-how-does-a-model-read-in-both-directions/post-norm.png)

_Same parts, different norm placement: pre-norm in GPT-2, post-norm in BERT._

At the top, instead of next-token logits, comes one vector per token, `[B, T, 768]`. A per-token task reads all of them. A whole-input task reads the `[CLS]` vector through the **pooler**, one dense layer and a tanh:

```python
class Pooler(nn.Module):               # bert.pooler
    def __init__(self, C=768):
        super().__init__()
        self.dense = nn.Linear(C, C)   # 768 x 768 + 768

    # h: [B, T, 768] = [batch, tokens, width], the final vectors
    def forward(self, h):
        return torch.tanh(self.dense(h[:, 0]))  # h[:, 0]: the [CLS] token,
                                                # [B, 768] = [batch, width]
```

_The `Pooler`, PyTorch written for the video; equivalent to `modeling.py` lines 219-232 of google-research/bert. Comments added for this post._

## Pretraining: fill in the blanks

### Masked language modeling

How do you train a model that sees the whole sentence? Hide part of the input and ask it to put it back. About 15% of the tokens of each sequence are chosen at random, most of them replaced by a special `[MASK]` token, and the model must recover the original token at exactly those positions; the paper calls this a masked language model (MLM). In its example, "the man went to [MASK] store. he bought a gallon [MASK] milk.", the second blank has "a gallon" on its left and "milk" on its right, and the released model fills it with "of", at 0.998.

![The paper's two-blank example with arcs from 'a gallon' on the left and 'milk' on the right into the second blank; prediction bars: second blank 'of' 0.998, first blank 'the' 0.847; below, the same sentence read left to right with 'milk' not yet read.](/assets/images/bert-how-does-a-model-read-in-both-directions/both-sides.png)

_The second blank is answered from both sides at once; a left-to-right model would not have seen "milk" yet._

The loss is cross-entropy at the chosen positions only:

$$
L_{\text{MLM}} = -\frac{1}{|M|} \sum_{i \in M} \log p(x_i \mid \tilde{x})
$$

$$M$$ is the set of chosen positions, $$x_i$$ the original token at position $$i$$, $$\tilde{x}$$ the corrupted input and $$p$$ the softmax of the logits. The prediction goes through a small head (dense, GELU, layer norm) and then a multiplication by the token embedding table:

```python
class Predictions(nn.Module):          # cls.predictions, the MLM head
    def __init__(self, C=768, vocab_size=30522, eps=1e-12):
        super().__init__()
        self.transform = nn.ModuleDict(dict(
            dense=nn.Linear(C, C), LayerNorm=nn.LayerNorm(C, eps=eps)))
        self.bias = nn.Parameter(torch.zeros(vocab_size))   # [30522]

    # h: [B, T, 768]; wte: [30522, 768], the INPUT token table (tied)
    def forward(self, h, wte):
        t = self.transform["LayerNorm"](F.gelu(self.transform["dense"](h)))
        # [B, T, 768] @ [768, 30522] -> logits [B, T, 30522]
        #                             = [batch, tokens, vocabulary]
        return t @ wte.T + self.bias


# labels: [B, T]; the original id where chosen, -100 everywhere else
def mlm_loss(logits, labels):
    return F.cross_entropy(logits.view(-1, logits.size(-1)),  # [B*T, V]
                           labels.view(-1),                   # [B*T]
                           ignore_index=-100)
```

_The MLM head and loss, PyTorch written for the video (re-wrapped to fit); equivalent to `get_masked_lm_output` in `run_pretraining.py` of google-research/bert. Comments added for this post._

The `view` calls flatten batch and tokens into one axis because `cross_entropy` takes `[N, classes]` logits and `[N]` labels. `ignore_index=-100` drops every position labelled -100 from both the sum and the count, so the mean runs over the chosen positions only, the $$\frac{1}{|M|}\sum_{i \in M}$$ of the formula. The output matrix is the input token table used a second time, **weight tying** as in GPT-2.

### The 80/10/10 rule

Fine-tuning runs on real text, where `[MASK]` never appears. So of the chosen 15%, 80% become `[MASK]`, 10% become a random token and 10% stay unchanged, and the model predicts the original in all three cases. The paper's reason: the encoder "does not know which words it will be asked to predict or which have been replaced by random words, so it is forced to keep a distributional contextual representation of every input token". In PyTorch the rule is three coin flips per token:

```python
def mask_tokens(input_ids, special_mask, gen, mask_id=103,
                vocab_size=30522, p=0.15):
    """input_ids [B, T]; special_mask [B, T] True at [CLS]/[SEP]/[PAD].
    Returns inputs, labels (-100 = no loss)."""
    labels = input_ids.clone()
    inputs = input_ids.clone()
    # probability 0.15 per position, 0 at special tokens: [B, T]
    prob = torch.full(labels.shape, p).masked_fill(special_mask, 0.0)
    # coin 1: 1 with that probability -> the chosen 15%
    selected = torch.bernoulli(prob, generator=gen).bool()
    labels[~selected] = -100           # loss only where selected
    # coin 2, kept only where chosen: 80% of the chosen -> [MASK] (103)
    to_mask = torch.bernoulli(torch.full(labels.shape, 0.8),
                              generator=gen).bool() & selected
    inputs[to_mask] = mask_id
    # coin 3, kept only on chosen and not masked: half of the other 20%,
    # so 10% of the chosen -> a random id
    to_rand = torch.bernoulli(torch.full(labels.shape, 0.5),
                              generator=gen).bool() & selected & ~to_mask
    rand_ids = torch.randint(vocab_size, labels.shape, dtype=torch.long,
                             generator=gen)
    inputs[to_rand] = rand_ids[to_rand]
    return inputs, labels   # last 10%: input unchanged, label still set
```

_`mask_tokens`, PyTorch written for the video (re-wrapped to fit); it gives exactly the output of transformers' `DataCollatorForLanguageModeling` for the same seed. Comments added for this post._

Over 20,000 sequences it reproduces the 15% and the 80/10/10 split to within a tenth of a percentage point. The original code instead picks a fixed number of positions per sequence (15% of its length, rounded), once, when the training data is written.

### Next sentence prediction

The second pretraining task is there for the pair problems. Each input is a pair of text spans; half the time B really follows A, half the time it comes from another document. A second head reads the pooled `[CLS]` vector and makes the two-way choice. The two losses, each a mean, are added, and one backward pass updates the whole model:

```python
seq_relationship = nn.Linear(768, 2)   # 0 = IsNext, 1 = NotNext


# pooled: [B, 768] = [batch, width]; is_random_next: [B], 0 or 1
def nsp_loss(pooled, is_random_next):
    return F.cross_entropy(seq_relationship(pooled),  # logits [B, 2]
                           is_random_next)

# total_loss = mlm_loss(mlm_logits, labels)
#              + F.cross_entropy(nsp_logits, is_random_next)
```

_The NSP head and total loss, PyTorch written for the video (re-wrapped); equivalent to `get_next_sentence_output` and line 148 of `run_pretraining.py`. Comments added for this post._

The task turned out to be easy, and it can be solved by topic alone: two sentences we wrote separately, both about reading text, get a near-certain "next" from the released model. RoBERTa later dropped it, packed full-length text into each input instead, and matched or slightly beat BERT; later encoders leave it out.

### The recipe

| | BERT-Base, as the paper states it |
|---|---|
| data | BooksCorpus (800M words) and English Wikipedia (2,500M words) |
| steps | 1,000,000 |
| sequence length | 128 tokens for 90% of the steps, then 512 "to learn the positional embeddings" |
| batch | 256 sequences at length 512; at length 128 not stated |
| masking | static: 10 copies of each sequence, each with its own mask |
| optimizer | Adam, peak learning rate 1e-4, 10,000 warm-up steps, linear decay; weight decay 0.01, dropout 0.1 |

Because the batch size of the short phase is not stated, the total training text is uncertain by about a factor of three.

## Fine-tuning: one new layer per task

The pretraining heads are removed and one new layer goes on top; then all the weights, old and new, are trained on labeled examples for 2 to 4 passes with a small learning rate. For the pair task the new layer reads the pooled `[CLS]` vector:

$$
\text{logits} = W\,\text{pooled} + b, \qquad W \in \mathbb{R}^{K \times 768}
$$

$$K$$ is the number of answers: for MNLI, $$K = 3$$, or 3 x 768 + 3 = 2,307 new parameters next to 110 million pretrained ones.

```python
class Classifier(nn.Module):   # as BertForSequenceClassification
    def __init__(self, bert, num_labels, C=768):
        super().__init__()
        self.bert = bert                    # pretrained encoder (with pooler)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(C, num_labels)  # the only new weights:
                                                    # K x 768 + K

    def forward(self, input_ids, token_type_ids, attention_mask,
                labels=None):
        _, pooled, _ = self.bert(input_ids, token_type_ids,
                                 attention_mask)  # pooled: [B, 768]
        # logits: [B, K] = [batch, answers]; labels: [B], one class each
        logits = self.classifier(self.dropout(pooled))
        return logits if labels is None else F.cross_entropy(logits, labels)
```

_The classifier, PyTorch written for the video (re-wrapped to fit); equivalent to `create_model` in `run_classifier.py` of google-research/bert. Comments added for this post._

This is why `[CLS]` works: attention lets it collect from every position, and the loss on the new layer teaches the stack what to put there. With our premise, the MNLI checkpoint gets all three answers right on three hypotheses we wrote.

![The fine-tuned pair model: the BERT-Base encoder, the pooler on [CLS] and a new Linear(768, 3) giving 3 scores; on the right the premise as sentence A, the hypothesis 'The encoder was trained on Wikipedia.' as B with neutral 0.980, and the three results: reads one token at a time, contradiction; reads all of the sentence, entailment; was trained on Wikipedia, neutral.](/assets/images/bert-how-does-a-model-read-in-both-directions/fine-tuning.png)

_One new layer on the pooled `[CLS]` vector, and three answers from the fine-tuned checkpoint._

Every other task starts again from the same pretrained model with a different head. For **answer spans** the question is sentence A and the passage sentence B, and the new layer gives every token two scores, one for starting the answer and one for ending it. With $$T_i$$ the final vector of token $$i$$ and $$S$$, $$E$$ the two learned rows, $$P(\text{start} = i) = \mathrm{softmax}_i(S \cdot T_i)$$, the end likewise, and the prediction is the span $$i \le j$$ with the highest $$S \cdot T_i + E \cdot T_j$$:

```python
# qa_outputs = nn.Linear(768, 2): row 0 is S, row 1 is E
# sequence_output: [B, T, 768] -> [B, T, 2], split on the last axis into
# start_logits and end_logits, each [B, T, 1] = one score per token
start_logits, end_logits = self.qa_outputs(sequence_output).split(1, dim=-1)
```

_The span head, PyTorch written for the video, as in transformers' `BertForQuestionAnswering`. Comments added for this post._

That is 1,538 new parameters on BERT-Base. The checkpoint we ran for this layout is BERT-Large, fine-tuned on SQuAD 2.0; it points at "Paris" for the capital of France and, on the same passage, at "Lyon" for the third largest city. For **tags** the new layer gives every token one score per tag, 9 x 768 + 9 = 6,921 parameters for the 9 tags of CoNLL-2003.

## Where the 110 million parameters sit

Every count is a product of shapes, checked on the released file:

| part | formula | parameters | share of the encoder |
|---|---|---:|---:|
| token embedding | 30,522 x 768 | 23,440,896 | 21.4% |
| attention, 12 layers | 12 x 4 x (768 x 768 + 768) | 28,348,416 | 25.9% |
| MLP, 12 layers | 12 x (768 x 3,072 + 3,072 + 3,072 x 768 + 768) | 56,669,184 | 51.8% |
| positions, segments, norms, pooler | 393,216 + 1,536 + 38,400 + 590,592 | 1,023,744 | 0.9% |
| **encoder kept for fine-tuning** | | **109,482,240** | |
| pretraining heads (output layer tied) | | 624,188 | |
| **released file** | | **110,106,428** | |

Attention and the MLPs have exactly GPT-2 small's counts. For serving: every token uses all the weights; there is no KV cache, because nothing is generated or kept between calls; a full 512-token input costs about 189 million FLOPs per token; and the released weights are float32.

## Why generation went decoder-only

Today's chat models are decoders, like GPT-2. The sources give three reasons, none of them alone:

- **The task matches the training.** A decoder is trained on exactly what generation does; an encoder has no next-token step.
- **Every position gives a loss.** Next-token training learns from every token, BERT from about 15% of them.
- **How large models came to be used.** In a controlled study of models over 5 billion parameters, a decoder trained on next tokens did best when prompted right after pretraining, with no new head per task.

Encoders did not lose at the problems they were built for: paired models trained with one recipe (Ettin, 2025) still put encoders ahead at classification and retrieval. Search is where they run today, as rerankers that score a question and a passage together, the pair task, and as retrieval encoders whose passage vectors are computed once and compared by a dot product.

If I had to run BERT, I would watch three things:

- **The position table**: 512 rows, and no position past the last one.
- **The cost**: no cache, and attention grows with the square of the length.
- **The head**: the released model only fills in blanks; every task needs its own fine-tuned weights and labeled data.

## Sources

Papers:

- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805v2) (arXiv v2): sections 1, 3 (input, MLM, NSP, fine-tuning), 4.1-4.2, 5.1, 5.3, Tables 5-8, Appendices A.1-A.5, B.1, C.1-C.2
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762v7) (arXiv v7): sections 3.1, 3.3, 3.5
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2); [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165v4) (GPT-3, section 5)
- [Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144v2) (WordPiece, section 4.1); [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745v2)
- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683v4) (T5, sections 2, 3.2); [What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization?](https://arxiv.org/abs/2204.05832v1)
- [RoBERTa](https://arxiv.org/abs/1907.11692v1) (sections 4.1-4.2); [ELECTRA](https://arxiv.org/abs/2003.10555v1); [Seq vs Seq: An Open Suite of Paired Encoders and Decoders](https://arxiv.org/abs/2507.11412v2) (Ettin)
- [Sentence-BERT](https://arxiv.org/abs/1908.10084v1); [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085v5); [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906v3); [ColBERT](https://arxiv.org/abs/2004.12832v2); [M3-Embedding](https://arxiv.org/abs/2402.03216v5); [Qwen3 Embedding](https://arxiv.org/abs/2506.05176v3); [EmbeddingGemma](https://arxiv.org/abs/2509.20354v3)
- [ModernBERT](https://arxiv.org/abs/2412.13663v2) (Smarter, Better, Faster, Longer); [UltraBERT: Beyond the Limit of BERT Pre-Training](https://arxiv.org/abs/2610.15028v1)

Code and weights:

- google-research/bert at [eedf571](https://github.com/google-research/bert/tree/eedf5716ce1268e56f0a50264a88cafad334ac61): `modeling.py` ([embeddings](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py#L474-L520), [padding mask and attention](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py#L524-L723), [post-norm layer](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py#L826-L882), [pooler](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py#L219-L232), [GELU](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py#L264-L278)), `run_pretraining.py` ([losses](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_pretraining.py#L138-L148), [MLM head](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_pretraining.py#L240-L282), [NSP head](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_pretraining.py#L285-L305)), `create_pretraining_data.py` ([flags](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/create_pretraining_data.py#L40-L65), [NSP pairs](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/create_pretraining_data.py#L239-L298), [masking](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/create_pretraining_data.py#L342-L415)), [`optimization.py`](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/optimization.py#L25-L151), `tokenization.py` ([basic tokenizer](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/tokenization.py#L185-L249), [WordPiece](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/tokenization.py#L300-L361)), [`run_classifier.py`](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_classifier.py#L574-L620), [README](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/README.md)
- Hugging Face transformers [v5.3.0](https://github.com/huggingface/transformers/tree/v5.3.0): [`modeling_bert.py`](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/bert/modeling_bert.py), [`data_collator.py`](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/data/data_collator.py#L796-L857)
- Weights and configs: [google-bert/bert-base-uncased at 86b5e09](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) ([config.json](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/config.json), [vocab.txt](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt)); configs of [bert-large-uncased](https://huggingface.co/google-bert/bert-large-uncased/blob/6da4b6a26a1877e173fca3225479512db81a5e5b/config.json) and [bert-base-cased](https://huggingface.co/google-bert/bert-base-cased/blob/cd5ef92a9fb2f889e972770a36d4ed042daf221e/config.json)
- Fine-tuned checkpoints: [yoshitomo-matsubara/bert-base-uncased-mnli](https://huggingface.co/yoshitomo-matsubara/bert-base-uncased-mnli/tree/0b3878cddf63e50996099c1cd7a3c2bd0aa141dd), [yoshitomo-matsubara/bert-base-uncased-sst2](https://huggingface.co/yoshitomo-matsubara/bert-base-uncased-sst2/tree/ce4cfd087e0c988beae0699f77a610bf7916742c), [deepset/bert-large-uncased-whole-word-masking-squad2](https://huggingface.co/deepset/bert-large-uncased-whole-word-masking-squad2/tree/0a489d6caaf651c1983e8ecd8a418c7f65993d72), [dslim/bert-base-NER](https://huggingface.co/dslim/bert-base-NER/tree/d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc); GLUE label order from [nyu-mll/glue](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c)

All measured numbers come from our runs on CPU with PyTorch 2.10.0 and transformers 5.3.0. The pretrained results (attention tables, padding, the changed word, masked-token predictions, the next-sentence head, parameter counts) use the released bert-base-uncased weights (google-bert/bert-base-uncased at 86b5e09), through the PyTorch written for the video or transformers' `BertModel`; our PyTorch BERT reproduces transformers' `BertForPreTraining` on those weights up to float rounding. The four task results use the fine-tuned checkpoints yoshitomo-matsubara/bert-base-uncased-mnli at 0b3878c and yoshitomo-matsubara/bert-base-uncased-sst2 at ce4cfd0 (both BERT-Base uncased; their configs do not name the labels, so the order is taken from GLUE and checked on obvious examples), deepset/bert-large-uncased-whole-word-masking-squad2 at 0a489d6 (BERT-Large, SQuAD 2.0) and dslim/bert-base-NER at d1a3e8f (BERT-Base cased, CoNLL-2003). The masking split was measured over 20,000 sequences of 128 tokens with seed 0. FLOPs are computed from the published config. Readings of single heads and single examples are mine and hold for those inputs.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
