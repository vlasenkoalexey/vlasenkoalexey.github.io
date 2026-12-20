---
title: "Compiler Concepts for ML Engineers, Part 4: Who Decides What's Fast?"
list_title: "Compiler Concepts, Part 4: Who Decides What's Fast?"
date: 2026-12-20 12:04:00 -0800
description: "How a compiler decides which version of your program runs: math time and bytes time, why fusion saves bytes and when it costs more math, XLA's CPU fusion rule, XLA's GPU cost model, what the counts leave out, autotuning tile sizes, and a small search where every candidate is measured and checked."
categories: [Machine Learning, Compilers]
tags: [compiler-concepts, xla, fusion, autotuning, cost-models, triton, jax, performance]
math: true
image:
  path: /assets/images/compiler-concepts-4-who-decides-whats-fast/hero.png
  alt: "Who Decides What's Fast? Compiler Concepts for ML Engineers, Part 4: fusion, cost models, autotuning. Left: six step boxes fuse into one loop, 8 loops to 1, 2.5x faster (XLA, CPU). Right: two steps fuse into one loop, 2 loops to 1, 20x slower (our C)."
---

> **The series**
> 1. [LLVM: Who Chose Eight?](/2026/12/compiler-concepts-1-llvm-who-chose-eight/)
> 2. [How Lowering Works: From One Level to the Next](/2026/12/compiler-concepts-2-how-lowering-works/)
> 3. [Lowerings You Can Trust: Test, Check, Prove, with Lean](/2026/12/compiler-concepts-3-lowerings-you-can-trust/)
> 4. Who Decides What's Fast? Fusion, Cost Models and Autotuning (this post)
>
> Videos: [the Compiler Concepts playlist](https://www.youtube.com/playlist?list=PLFaQbwyMu8WM). All parts: [posts tagged compiler-concepts](/tags/compiler-concepts/).
{: .prompt-info }

{% include embed/youtube.html id='R2BmJuccc24' %}

Two programs compute the same thing, and one of them is several times slower than the other. If you train or serve models, you run into this all the time: the same model code gets faster or slower depending on how the compiler splits it into loops, what order it reads memory in, and which kernel configuration it picks. Usually you never see those decisions. This post is about who makes them and how they know the choice is fast.

I'll follow one optimization, **fusion**: running several operations as one pass over the data instead of one pass each. XLA's own documentation calls it "XLA's single most important optimization". In one of our examples, fusing six simple steps made a program about 2.5 times faster. In another, the same kind of change made a program more than 20 times slower. The rest of the post explains both, and then looks at the three ways a compiler can pick between versions of a program: by a rule, by a model, or by measuring.

Two questions come back at every step. What are the choices? And how do we pick one?

The accompanying video walks through every example with animations; this post keeps the spine, the code and the numbers, and leaves some side discussion (smaller array sizes in more detail, FlashAttention) to the video.

A note on the numbers. All timings here are ours, on one core of one shared machine (an AMD EPYC 9B14, jax and jaxlib 0.10.2 on CPU, clang 18.1.8). XLA's GPU fusion pass and Triton's autotuner are described from their source code at pinned versions (XLA commit `5a9e73cb`, the one inside jax 0.10.2, and Triton 3.6.0); I did not run them, since this machine has no GPU.

## Two costs: math and bytes

To reason about any of this we need a simple picture of the machine. A core does arithmetic very fast. The data lives in main memory, which is big and comparatively far away, and a smaller cache in between keeps recently used data close. So any piece of work has two costs: the time to do its math, and the time to move its bytes to and from memory.

Write $$T_{\text{math}}$$ for the math time and $$T_{\text{bytes}}$$ for the bytes time:

$$ T_{\text{math}} = \frac{\text{operations}}{\text{operations per second}}, \qquad T_{\text{bytes}} = \frac{\text{bytes moved}}{\text{bytes per second}} $$

The core can compute while data is moving, so the two overlap. The real time $$T$$ is at least the larger of the two and at most their sum:

$$ \max(T_{\text{math}},\, T_{\text{bytes}}) \;\le\; T \;\le\; T_{\text{math}} + T_{\text{bytes}} $$

This estimate is called a **roofline**. The scaling book puts it this way: "we can lower-bound training and inference time by using the maximum of computation and communication time. We can also upper-bound with their sum."

Throughout this post I'll think of these as two meters, math and bytes, plus a clock for what we actually measure. The meters are estimates computed from counts. The clock is what happened on this machine.

## Fusion saves bytes, not math

The first program takes three float32 arrays, `x`, `y` and `z`, and does six elementwise steps on every element. This is the JAX function, verbatim from `d07_paired.py`, lines 4-10:

```python
def step(x, y, z):
    a = x * 2.0
    b = a + y
    c = b * z
    d = c - x
    e = d * 0.5
    return e + y
```

Run step by step, each step is its own loop. It reads its inputs from memory, writes a whole new array back, and the next step reads that array again. Fused, it is one loop: each element of `x`, `y` and `z` is read once, all six steps happen while the element is in the core, and one result is written.

XLA fuses this chain on its own. To get the slow version, I compiled the same lowered program twice and switched XLA's fusion pass off for the second one with a debug option (`d07_paired.py`, line 14, split at the semicolon to fit):

```python
F = low.compile()
U = low.compile(compiler_options={"xla_disable_hlo_passes": "fusion"})
```

With fusion on, the optimized program has one loop. With it off, it has eight: the six steps plus two that write the constants 2 and 0.5 out as whole arrays.

Now the meters. XLA's **cost analysis**, its own count of operations and bytes for a compiled program, gives the same math for both: 6 operations per element. The bytes differ. Fused, the program reads three floats and writes one, at 4 bytes each:

$$ \text{bytes}_{\text{fused}} = (3 + 1) \times 4 = 16 \text{ per element} $$

Unfused, each of the six steps reads two floats and writes one, and writing the two constant arrays adds one float each:

$$ \text{bytes}_{\text{unfused}} = 6 \times (2 + 1) \times 4 + 2 \times 4 = 80 \text{ per element} $$

That breakdown is ours; the totals are XLA's. Here are the lines from `d01_chain.out` at 16,777,216 elements (cut after the byte count), fused first, then unfused:

```text
n= 16777216  flops=100663296  bytes accessed=268435456
n= 16777216  flops=100663296  bytes accessed=1342177280
```

268,435,456 bytes is 16 per element and 1,342,177,280 is 80 per element. Same math, five times the bytes.

Then the clock. `d07_paired.py` compiles both versions in one process and times them alternately, so noise from other jobs on the shared machine hits both. Median times from the first of four runs, and the ratio across all four:

| elements | fused, ms | unfused, ms | unfused / fused, run 1 | over 4 runs |
|---:|---:|---:|---:|---:|
| 4,096 | 0.024 | 0.029 | 1.2x | 1.2x |
| 65,536 | 0.042 | 0.107 | 2.6x | 2.6x |
| 1,048,576 | 0.266 | 1.290 | 4.8x | 4.8x to 6.5x |
| 16,777,216 | 14.900 | 36.655 | 2.5x | 2.5x to 2.6x |

The two versions agree to within 1.2e-07, which is float32 rounding.

![Two cost panels side by side for the six-step chain. Unfused, 8 loops: math 6 per element, bytes 80 per element, clock about 36 ms, about 2.5x slower. Fused, 1 loop: math 6, bytes 16, clock about 14 ms. Below: bytes meter 80 / 16 = 5x versus clock about 2.5x.](/assets/images/compiler-concepts-4-who-decides-whats-fast/chain-meters-vs-clock.png)
_The chain at 16,777,216 elements: the bytes meter says 5x, the clock says about 2.5x._

Two things stand out. First, the bytes meter says five times and the clock says two and a half. The meters point the right way, but they are counts, not measured memory traffic. Second, the payoff depends on size. At 4,096 elements there is little traffic to save, and part of every call is a fixed cost that has nothing to do with bytes. On this machine the gap peaks around a million elements. The same decision on the same program is worth a different amount at different sizes.

## When fusing makes things slower

So far every intermediate array was used once, by the next step, so fusing it removed a trip to memory and cost nothing. The second program breaks that. Take a vector `v` of 1,024 numbers and a matrix `m` with 1,024 rows, compute the exponential of `v`, and multiply it into every row of `m`:

$$ \text{out}[i][j] = e^{v[j]} \cdot m[i][j] $$

Each exponential is now used not once but by all 1,024 rows. Here are both versions in C, from `d06_wrong_fusion.c`, lines 8-13 (re-wrapped to fit and spaced out; the `noinline` attribute is dropped). `keep` computes the 1,024 exponentials into a small array first; `fused` has one loop over every element and takes the exponential where it needs it:

```c
enum { R = 1024, C = 1024 };
static void keep(const float *restrict v, const float *restrict m,
                 float *restrict o) {
  float e[C]; for (int j = 0; j < C; j++) e[j] = expf(v[j]);
  for (int i = 0; i < R; i++) for (int j = 0; j < C; j++)
    o[i*C+j] = e[j] * m[i*C+j];
}
static void fused(const float *restrict v, const float *restrict m,
                  float *restrict o) {
  for (int i = 0; i < R; i++) for (int j = 0; j < C; j++)
    o[i*C+j] = expf(v[j]) * m[i*C+j];
}
```

Before reading on, it's worth guessing which meter got worse. The bytes are almost the same; fusing saved one small array of 1,024 floats. The math is what changed: one exponential per element is $$1024 \times 1024 = 1{,}048{,}576$$ exponentials where 1,024 were enough. The first run of `d06_wrong_fusion.out`:

```text
exp kept outside: 1024 exps  median 0.132 ms
exp fused into the loop: 1048576 exps  median 3.250 ms  (24.7x slower)
largest difference between the two outputs: 0
```

Over three runs the fused version is 20 to 25 times slower, with identical outputs. Fusion saves bytes, but it can cost math, and here it cost about a thousand times more of the most expensive operation in the program. This version exists only because I wrote it by hand. The question is how a compiler avoids writing it.

## Picking by rule: XLA's CPU fusion pass

Given the same computation, XLA does not fuse it. Its CPU fusion pass keeps the exponential in its own loop over 1,024 elements and fuses only the broadcast and multiply after it. Swap the exponential for `v + 1`, a cheap operation, and XLA fuses everything into one loop. From `d02_blocks.out` (shortened: parameter lines and the `calls=` attribute cut, long lines wrapped):

```text
== expensive producer, reused: exp(v) used by every row
  %wrapped_exponential = f32[1024]{0} fusion(%v.1), kind=kLoop, ...
  ROOT %broadcast_multiply_fusion = f32[1024,1024]{1,0} fusion(%m.1,
      %wrapped_exponential), kind=kLoop, ...
== cheap producer, reused: (v+1) used by every row
  ROOT %broadcast_multiply_fusion = f32[1024,1024]{1,0} fusion(%m.1,
      %v.1), kind=kLoop, ...
```

It decides by a rule. Two terms first: the **producer** is the operation that makes a value, and the **consumer** is the operation that uses it. The rule says not to fuse an expensive producer into a consumer that reuses its elements. This is the code, from `xla/service/cpu/cpu_instruction_fusion.cc`, lines 384-389:

```cpp
  // Cost condition: not fuse (simple, expensive producers) and (consumers who
  // reuse operand elements).
  if (producer->opcode() != HloOpcode::kFusion && is_expensive(*producer) &&
      ReusesOperandElements(consumer, operand_index)) {
    return FusionDecision::Forbid("Fusion is not profitable.");
  }
```

What counts as expensive is a hand-written list, a switch statement in the same file (lines 112-300). Add and multiply return `false`; exponential, logarithm, tanh and dot return `true`. Shortened, with most cases cut; the line-number comments are mine:

```cpp
bool CpuInstructionFusion::IsExpensive(const HloInstruction& instruction) {
  switch (instruction.opcode()) {
    case HloOpcode::kAdd:         // line 116
    case HloOpcode::kMultiply:    // line 142
      return false;               // line 169
    case HloOpcode::kTanh:        // line 208
      return true;
    case HloOpcode::kExp:         // line 218
    case HloOpcode::kLog:         // line 220
      return true;
    case HloOpcode::kDot:         // line 252
      return true;
```

![XLA's rule in words for the CPU fusion pass: do not fuse an expensive producer into a consumer that reuses its elements, with the source line return FusionDecision::Forbid("Fusion is not profitable.") and a KEEP APART verdict. Below, two columns from the switch statement: cheap (kAdd, kMultiply) and expensive (kExp, kLog, kTanh, kDot).](/assets/images/compiler-concepts-4-who-decides-whats-fast/xla-cpu-expensive-reuse-rule.png)
_Picking by rule: expensive and reused means keep apart._

This also answers the opening example. The six-step chain is all cheap steps, each result used once, so the rule says fuse. XLA never timed the alternative; on our machine the rule happened to be worth about 2.5 times. A rule is cheap to run, but it is a judgment written down once, for every program.

## Picking by model: XLA's GPU priority fusion

XLA's GPU backend has a different fusion pass, called **priority fusion**, and it decides with a **cost model**: a formula that predicts how long code will take, without running it. These are two passes, not two kinds of backend, and both also have hard rules about what may be fused at all.

For each operation that could be fused into its users, the pass predicts two times, with the fusion and without it. The benefit, which the code calls the priority, is the difference:

$$ \text{benefit} = T_{\text{unfused}} - T_{\text{fused}} $$

Here $$T_{\text{unfused}}$$ is the predicted time with the producer kept separate (`run_times.time_unfused`) and $$T_{\text{fused}}$$ the predicted time with it fused into its users (`run_times.time_fused`). From `xla/backends/gpu/transforms/priority_fusion.cc`, line 660:

```cpp
    return current_priority + run_times.time_unfused - run_times.time_fused;
```

The pass takes the producer with the largest benefit, fuses it, updates the predictions around it, and repeats. The class comment (lines 150-155) says: "We greedily pick the max-benefit producer to fuse, and update the estimated benefits of the fused nodes and their operands." A negative benefit means do not fuse (lines 249-251, indentation reduced):

```cpp
// If the priority is negative, it's not helpful to perform fusion on this
// instruction.
if (priority < absl::ZeroDuration()) {
```

And the prediction itself? With $$T_c$$ the compute time (flops divided by the device's flop rate) and $$T_m$$ the memory time (bytes divided by memory bandwidth), the model adds the two and takes back 95 percent of the smaller one, because they mostly overlap:

$$ T = T_c + T_m - 0.95 \cdot \min(T_c, T_m) $$

From `xla/service/gpu/model/gpu_performance_model_base.cc`, lines 392-405 (the 0.95 is `kMemoryComputeParallelism`, in the header at line 167; the last line is re-wrapped to fit):

```cpp
/*static*/
absl::Duration GpuPerformanceModelBase::ComputeTime(
    const se::DeviceDescription& gpu_device_info, int64_t flops,
    int64_t num_blocks, int64_t num_threads_per_block) {
  int64_t flop_per_ns_effective = CalculateEffectiveFlopsPerNs(
      gpu_device_info, num_blocks, num_threads_per_block);
  return absl::Nanoseconds(1.0f * flops / flop_per_ns_effective);
}

/*static*/
absl::Duration GpuPerformanceModelBase::CombineComputeAndMemoryAccessTime(
    absl::Duration compute_time, absl::Duration memory_access_time) {
  return compute_time + memory_access_time -
         std::min(compute_time, memory_access_time) *
             kMemoryComputeParallelism;
}
```

![The prediction in XLA's GPU performance model: math time = flops / flop rate, memory time = bytes / bandwidth, time = math + memory - 0.95 * min(math, memory), drawn as two overlapping bars where the predicted time is the larger one plus 5% of the smaller; below, the source lines from gpu_performance_model_base.cc 403-404.](/assets/images/compiler-concepts-4-who-decides-whats-fast/xla-gpu-cost-model.png)
_The two meters, written as arithmetic (bar lengths illustrative)._

That is our two meters, written as arithmetic, inside a real compiler. The model is only as good as what it counts, which is the next problem.

## What the counts leave out

Here is a case where the meters are not enough. Two programs on 4,096 by 4,096 float32 arrays, `x + y` and `x + y.T` (`d03_model_miss.py`, lines 4-5):

```python
A = lambda x, y: x + y
B = lambda x, y: x + y.T
```

They compute different things, but the work looks the same: one add per element, two arrays read, one written. XLA's cost analysis agrees, and the clock does not. From `d03_model_miss.out` at n = 4096 (the median column cut):

```text
n= 4096  x + y    flops=16777216 bytes accessed=201326592  min=   9.0238 ms
n= 4096  x + y.T  flops=16777216 bytes accessed=201326592  min=  25.3477 ms
          ratio 2.8x
```

Same flops, same bytes, and `x + y.T` is 2.8 times slower at this size (2.4 to 2.8 times at every size from 1,024 up, taking the minimum over many repeats).

What the counts leave out is the order of access. Memory arrives in small blocks of neighbouring values. `x + y` walks both arrays along their rows, so it uses every value in each block it fetches. To read `y` transposed, the loop walks `y` down its columns: each read is a whole row away from the last and uses one value per block. That is our explanation; the timing alone does not prove it.

![Access order: on the left, x + y reads y along its rows and uses 8 of 8 values per block fetched; on the right, x + y.T reads y down its columns, uses 1 of 8 values and fetches a new block every read, the next read a whole row away. Block size illustrative; our explanation, not isolated by the timing.](/assets/images/compiler-concepts-4-who-decides-whats-fast/access-order.png)
_Same counts, different clock: reading along rows versus down columns (block size illustrative)._

This was XLA's simple cost analysis. XLA's GPU model does account for access order a little: reads that are not coalesced (neighbouring threads not reading neighbouring addresses) get a reduced bandwidth (`gpu_performance_model_base.cc`, lines 304-340). But a model only knows what someone wrote into it.

## Picking by measuring: autotuning

When the model cannot tell, measure. Take `x + y.T` again, as a C loop, and split the work into square tiles: finish one small block of the output, then move to the next, so the rows and columns it touches stay in the cache while they are used. Every tile size does the same additions and gives exactly the same answer; only the order changes. From `d04_tile.c`, lines 9-13 (re-wrapped and spaced out; `noinline` dropped):

```c
static void tiled(int n, int B, const float *restrict x,
                  const float *restrict y, float *restrict o) {
  for (int ii = 0; ii < n; ii += B) for (int jj = 0; jj < n; jj += B)
    for (int i = ii; i < (ii+B < n ? ii+B : n); i++)
      for (int j = jj; j < (jj+B < n ? jj+B : n); j++)
        o[(long)i*n+j] = x[(long)i*n+j] + y[(long)j*n+i];
}
```

The program tries eight choices, tiles from 4 up to 256 and no tiles at all, times each one, and keeps the fastest. That is **autotuning**: picking by measuring. The first run at n = 8192, from `d04_tile.out`:

```text
n=8192
  tile     4            min   206.527  median   232.024  p90   324.684 ms
  tile     8            min   130.254  median   134.818  p90   136.316 ms
  tile    16            min   287.521  median   291.628  p90   376.555 ms
  tile    32            min   477.397  median   480.750  p90   483.243 ms
  tile    64            min  1068.126  median  1069.545  p90  1075.387 ms
  tile   128            min   771.427  median   773.164  p90   785.382 ms
  tile   256            min   748.842  median   757.066  p90   787.221 ms
  tile  8192 (no tiles)  min   748.581  median   782.156  p90   872.261 ms
  winner by median: tile 8; all outputs identical: yes
```

With speedup defined as the time without tiles divided by the time with the tile, the best tile, 8, gives $$782 / 135 \approx 5.8$$ in this run, and 4.5 to 5.8 over three runs. A bad tile size, 64, is slower than no tiles at all. The winner also moves with the problem: 16 at n = 512, 8 at n = 2048 and n = 8192, the same in all three runs. No simple count predicts that; the clock does.

![Bar chart of median time per tile size at n = 8,192, run 1: tile 4 232 ms, tile 8 135 ms (winner), 16 292 ms, 32 481 ms, 64 1,070 ms, 128 773 ms, 256 757 ms, no tiles 782 ms; speedup = time without tiles / time with the tile, 782 / 135 ~ 5.8x in run 1, 4.5x to 5.8x over three runs.](/assets/images/compiler-concepts-4-who-decides-whats-fast/tile-autotuning-n8192.png)
_Autotuning: try every tile size, time it, keep the fastest._

Real compilers do this. Triton, a compiler for GPU kernels written in Python, has an `autotune` decorator that times every configuration you list and keeps the fastest. From Triton 3.6.0, `triton/runtime/autotuner.py`, lines 229 and 232 (line 229 re-wrapped):

```python
timings = {config: self._bench(*args, config=config, **kwargs)
           for config in pruned_configs}
...
self.cache[key] = builtins.min(timings, key=timings.get)
```

Measuring is slow, so the answer is cached, keyed on the arguments. XLA's GPU documentation says the same about its own tuning: "This can take a long time if there are many fusions, so we provide a way to load those autotuning results".

## Search widens the choices, a check limits them

So far the choices came from a fixed list: fuse or not, eight tile sizes. Sometimes the win is a version nobody had listed (FlashAttention, which computes exact attention in tiles that stay in on-chip memory, is the well-known example; the video covers it). Today people and agents both propose versions like that. A search widens the choices and still needs a way to pick, usually a measurement. It also needs something the earlier sections did not: a check that the new version still computes the right answer.

Here is a small search of ours. The task is a softmax cross-entropy loss: turn each row of scores into probabilities and take minus the log of the correct class's probability. For one row of scores $$x$$ with correct class $$c$$ and row maximum $$m = \max_j x_j$$:

$$ \text{loss} = m + \log \sum_j e^{x_j - m} - x_c $$

Subtracting $$m$$ does not change the result; it keeps each $$e^{x_j - m}$$ at most 1, so the exponential cannot overflow. The input is 2,048 rows by 8,192 classes. Four candidates, from `d05_search.py`, lines 13-22 (re-wrapped; the comments are the file's own). `B` is the number of rows and `lab` holds the correct class of each row:

```python
def baseline(x):        # the whole log-softmax matrix, then pick one column
    m = jnp.max(x, 1, keepdims=True)
    p = x - m - jnp.log(jnp.sum(jnp.exp(x - m), 1, keepdims=True))
    # the caller wanted the matrix: it is materialized
    p = jax.lax.optimization_barrier(p)
    return -p[jnp.arange(B), lab]
def no_matrix(x):       # never build the normalized matrix
    m = jnp.max(x, 1)
    return (jnp.log(jnp.sum(jnp.exp(x - m[:, None]), 1)) + m
            - x[jnp.arange(B), lab])
def drop_max(x):        # one pass fewer: skip the max subtraction
    return jnp.log(jnp.sum(jnp.exp(x), 1)) - x[jnp.arange(B), lab]
def max_only(x):        # "log-sum-exp is about the max"
    return jnp.max(x, 1) - x[jnp.arange(B), lab]
```

The baseline writes out the whole matrix of log probabilities; I forced that on purpose with the barrier. The check is the same for every candidate: the result must be finite and within one ten-thousandth of a float64 reference, on both ordinary inputs and inputs 60 times larger (lines 28 and 34, the comment re-wrapped):

```python
# absolute error allowed: one number, the same for every candidate
BUDGET = 1e-4
...
    ok = all(np.isfinite(e[k]) and e[k] <= BUDGET for k in e)
```

The first of three runs, from `d05_search.out`:

```text
candidate     time ms  speedup  err ordinary    err large  verdict
baseline        14.03    1.00x      9.23e-07     3.04e-05  ok
no_matrix       11.49    1.22x      1.19e-06     2.26e-05  ok
drop_max         6.42    2.18x      9.64e-07          inf  REJECTED
max_only         2.30    6.09x      6.38e+00     9.58e-01  REJECTED
```

`no_matrix` never builds the matrix; it is 1.2 to 1.3 times faster over three runs and passes. `drop_max` skips subtracting the row maximum. It is 2.2 to 2.4 times faster and matches the reference on ordinary inputs, but on the large inputs the exponential overflows and it returns infinity. `max_only` is the fastest of all, 4.9 to 10 times, and wrong by more than six.

![The search loop: PROPOSE a new version, MEASURE it, CHECK it (finite, and absolute error <= 1e-4 vs a float64 reference, on ordinary and large inputs), KEEP it if faster and it passes. Four candidate cards: baseline 1.00x passes; no_matrix 1.2x to 1.3x passes; drop_max 2.2x to 2.4x, inputs * 60 give inf, REJECTED; max_only 4.9x to 10x, error 6.38, REJECTED.](/assets/images/compiler-concepts-4-who-decides-whats-fast/search-check-loop.png)
_Propose, measure, check, keep: the check caught both fast, wrong candidates._

So a search is a loop: propose a version, measure it, check it, and keep it only if it is faster and passes the check. The check caught both fast, wrong candidates, and without the large inputs the one that returns infinity would have passed. Passing two sets of inputs only means no problem was found; it does not prove a version correct.

The check also must not belong to whoever proposed the candidate. In the agent loops I have written about, [teaching an autoresearch loop to write kernels](/2026/07/teaching-the-autoresearch-loop-to-write-pallas-kernels/), the author of a candidate never produces the evidence for its verdict, and a fresh process measures both versions again. As that post puts it: "an evaluator that is never attacked should be assumed exploited."

## Who decided

Back to the two programs from the start. The six-step chain was fused by a rule in XLA: cheap steps, each result used once. XLA never timed it; on our machine the rule was worth about 2.5 times. The exponential was kept apart by the same rule, because it is expensive and reused; the version that runs 20 times slower exists only because I wrote it by hand.

Every decision in this post had the same two parts. The choices were fuse or not, a tile size, or a new version someone proposed. The pick was made by a rule (XLA's CPU pass), a model (XLA's GPU priority fusion), or a measurement (autotuning, and our search). A search widens the choices, a check limits them, and the two meters tell you where to look until the clock disagrees.

## Sources

- XLA at [`5a9e73cb`](https://github.com/openxla/xla/tree/5a9e73cbd92530cac2ac36f4736a774b2412afe2) (the XLA inside jax 0.10.2): [`cpu_instruction_fusion.cc`](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/xla/service/cpu/cpu_instruction_fusion.cc#L384-L389) (lines 112-300, 384-389); [`priority_fusion.cc`](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/xla/backends/gpu/transforms/priority_fusion.cc#L150-L155) (lines 150-155, 249-251, 660); [`gpu_performance_model_base.cc`](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/xla/service/gpu/model/gpu_performance_model_base.cc#L401-L405) (lines 304-340, 343-347, 392-405); [`docs/gpu_architecture.md`](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/docs/gpu_architecture.md) (lines 157-162); [`docs/persisted_autotuning.md`](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/docs/persisted_autotuning.md)
- Triton 3.6.0, `triton/runtime/autotuner.py` (the installed package), lines 229-232
- The scaling book, [roofline chapter](https://jax-ml.github.io/scaling-book/roofline/) (read 2026-12-16)
- FlashAttention: [arXiv 2205.14135](https://arxiv.org/abs/2205.14135), abstract
- My earlier post: [teaching the autoresearch loop to write Pallas kernels](/2026/07/teaching-the-autoresearch-loop-to-write-pallas-kernels/)

The demos (`d01` to `d07`) are ours. Their outputs above come from running them with jax and jaxlib 0.10.2 on CPU and clang 18.1.8, on one core of a shared AMD EPYC 9B14 machine; timings on a shared machine move between runs, which is why ranges are given where we captured several runs. XLA's GPU pass and Triton's autotuner were read from source, not run.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  .content mjx-container[display="true"] { display: block; max-width: 100%; min-width: 0 !important; overflow-x: auto; overflow-y: hidden; }
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
