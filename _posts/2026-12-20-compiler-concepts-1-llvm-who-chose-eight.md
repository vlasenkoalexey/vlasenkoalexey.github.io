---
title: "Compiler Concepts for ML Engineers, Part 1: LLVM: Who Chose Eight?"
list_title: "Compiler Concepts, Part 1: LLVM: Who Chose Eight?"
date: 2026-12-20 12:01:00 -0800
description: "What LLVM decides when your code becomes machine code, followed through one question: one AVX2 instruction updates eight floats, so who chose eight? Answered with real compiler output three times: for C (LLVM's loop vectorizer), for XLA on CPU (a framework flag) and for Triton (the layout, above LLVM)."
categories: [Machine Learning, Compilers]
tags: [compiler-concepts, llvm, compilers, vectorization, xla, triton, jax]
image:
  path: /assets/images/compiler-concepts-1-llvm-who-chose-eight/hero.png
  alt: "Compiler Concepts for ML Engineers, Part 1: LLVM: Who Chose 8? A row of ten cells holding 12, 14, 16 up to 30, with an amber bracket marked 8 over the first eight cells, and three tags under it: the vectorizer?, the framework?, the layout?"
---

> **The series**
> 1. LLVM: Who Chose Eight? (this post)
> 2. [How Lowering Works: From One Level to the Next](/2026/12/compiler-concepts-2-how-lowering-works/)
> 3. [Lowerings You Can Trust: Test, Check, Prove, with Lean](/2026/12/compiler-concepts-3-lowerings-you-can-trust/)
> 4. [Who Decides What's Fast? Fusion, Cost Models and Autotuning](/2026/12/compiler-concepts-4-who-decides-whats-fast/)
>
> Videos: [the Compiler Concepts playlist](https://www.youtube.com/playlist?list=PLFaQbwyMu8WM). All parts: [posts tagged compiler-concepts](/tags/compiler-concepts/).
{: .prompt-info }

{% include embed/youtube.html id='38Ss-l0OXSo' %}

A JAX function compiled for a CPU, a Triton kernel and a C loop all pass through several compilers before the hardware runs them, and all three share one stage near the bottom: **LLVM**, a compiler toolkit that optimizes low-level code and writes the machine instructions for a specific processor. Most ML engineers never look at that stage, and most of the time that is fine. It starts to matter when two builds of the same reduction disagree in the last digits, when a kernel uses only part of the vector hardware it could, or when a flag such as `--xla_cpu_prefer_vector_width` appears in a config and nobody remembers why.

This post follows one question through all three paths. Take `y = a * x + y` over ten floats. On an x86 CPU with **AVX2**, an x86 vector instruction set whose registers are 256 bits wide, the compiled loop does eight of those multiply-adds with one instruction. Who chose eight: the CPU, the compiler, or you? The answer is different for C, for XLA and for Triton, and where each answer sits shows what LLVM actually decides in an ML stack and what it is handed from above.

The video also reads LLVM's intermediate code line by line, shows how the optimizer cleans up a naive translation, retargets one function to a GPU and explains why ML compilers build their own levels in MLIR; this post keeps to the main question. Every listing and number below is captured output from real runs (tools, versions and machine are listed at the end), and where a result depends on the machine, I say so.

## What LLVM is

A classic compiler has three phases: a front end that reads the source language, an optimizer, and a back end that writes machine code. LLVM's contribution is to share the middle. Between the phases sits one language, **LLVM IR** (intermediate representation): the program as text, below C and above machine code. Many front ends write it, including clang for C and C++, rustc, Julia, Swift, XLA's CPU and GPU backends, and Triton. On the other side are back ends for many processors, which LLVM calls targets; the `llc` on my machine lists 44 of them.

![Six front ends on the left (clang, rustc, Julia, Swift, XLA CPU/GPU, Triton) feed into one box, LLVM IR, with an optimizer that reads and writes IR inside it; on the right five back ends (x86-64, aarch64, riscv64, nvptx64, wasm32) and a note that this llc has 44 targets.](/assets/images/compiler-concepts-1-llvm-who-chose-eight/llvm-front-and-back-ends.png)

_One IR between many front ends and many back ends (schematic, ours; the target count is from our llc)._

Three command-line tools expose the three phases, and the rest of this post uses them. `clang` turns C into LLVM IR, `opt` runs optimizer passes on IR, and `llc` is the back end: IR in, assembly for one target out. Moving a program one level closer to the machine like this is called **lowering**.

## The running example: saxpy over ten numbers

To see what each level decides, we need a loop small enough to read at every level. **saxpy** is the reference BLAS routine documented as "constant times a vector plus a vector"; the S stands for single precision. It is also the shape of the simplest optimizer step, `w = -lr * grad + w`. In C it is four lines:

```c
void saxpy(int n, float a, const float *x, float *y) {
  for (int i = 0; i < n; i++)
    y[i] = a * x[i] + y[i];
}
```

`float *x` is a pointer, the address of the first float, and `x[i]` is the float `i` places after it. A small driver calls it with ten cells, `x` = 1 to 10, every `y` = 10 and `a` = 2:

```plaintext
n = 10, a = 2
x        : 1 2 3 4 5 6 7 8 9 10
y before : 10 10 10 10 10 10 10 10 10 10
y after  : 12 14 16 18 20 22 24 26 28 30
```

A compiler always compiles for a **target**: a processor family plus the features it may use. Here that is x86-64 with AVX2 and **FMA** (fused multiply-add instructions, which compute `a * b + c` in one step), built with `clang -O3 -mavx2 -mfma -fno-unroll-loops`. Unrolling is off so that one line of output is one vector operation; I come back to it below.

The first clue comes before any machine code exists. LLVM's **loop vectorizer**, the optimizer pass that rewrites a loop to process several elements per instruction, can report what it did:

```bash
clang -O3 -mavx2 -mfma -fno-unroll-loops -Rpass=loop-vectorize \
  -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize \
  -c saxpy.c -o /dev/null
```

```plaintext
saxpy.c:2:3: remark: vectorized loop (vectorization width: 8,
  interleaved count: 1) [-Rpass=loop-vectorize]
```

_The vectorizer's remark (re-wrapped to fit; one analysis remark before it cut)._

The vectorizer chose width 8 in the optimizer, the middle end of the pipeline, before the back end wrote a single instruction. The rest of the post is about how, and about who gets to set it.

## Reading the vector loop

To see what "width 8" means, we read the optimized IR. LLVM IR cuts a function into **basic blocks**: labelled pieces of straight-line code, each ending in a branch (`br`) that says where to go next. Here is the block the vectorizer created, `vector.body`:

```llvm
vector.body:
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %1 = getelementptr inbounds float, ptr %x, i64 %index
  %wide.load = load <8 x float>, ptr %1, ...
  %2 = getelementptr inbounds float, ptr %y, i64 %index
  %wide.load14 = load <8 x float>, ptr %2, ...
  %3 = tail call <8 x float> @llvm.fmuladd.v8f32(
           <8 x float> %broadcast.splat,
           <8 x float> %wide.load, <8 x float> %wide.load14)
  store <8 x float> %3, ptr %2, ...
  %index.next = add nuw i64 %index, 8
  %4 = icmp eq i64 %index.next, %n.vec
  br i1 %4, label %middle.block, label %vector.body, ...
```

_From `saxpy.O3.avx2fma.nounroll.ll`, lines 32-42; alignment and metadata cut with `...`, the call re-wrapped._

A name that starts with `%` is a value, and the word before a value is its type. The type that matters is `<8 x float>`: one value holding eight floats, one per **lane**. Read top to bottom:

- `phi` picks a value by the block control came from: `0` on entry from `vector.ph`, `%index.next` when the loop branches back to itself. LLVM IR is in SSA form (static single assignment: every value is assigned in exactly one place), and a phi is how it writes a counter that changes on every trip.
- `getelementptr` computes an address without touching memory; each `load` reads eight neighbouring floats, of `x` and then of `y`.
- `@llvm.fmuladd.v8f32` is an **intrinsic**, a function with a reserved `llvm.` name and a documented meaning, which is how LLVM IR grows without new instructions. It computes `a * x + y` in all eight lanes; `%broadcast.splat` is `a` copied into eight lanes before the loop.
- `store` writes the eight results back, and the index steps by 8.

![The vector loop's IR on the left with the fmuladd line lit; on the right the ten cells of x and y, a bracket marked 8 over the first eight, and four 8-lane registers: the x values 1 to 8, eight 10s from y, eight 2s (a, copied into every lane), and the result 12, 14, up to 26. Under it: lane 0, a * x + y = 2 * 1 + 10 = 12.](/assets/images/compiler-concepts-1-llvm-who-chose-eight/vector-body-eight-lanes.png)

_One trip of the vector loop: eight lanes, one multiply-add each (the bracket's timing is illustrative)._

## Ten is not a multiple of eight

Eight does not divide ten. Before the loop, `n` is rounded down to a multiple of eight (`%n.vec = and i64 %wide.trip.count, 2147483640`, which clears the low three bits), so the vector loop runs once, over cells 0 to 7. Then `middle.block` sees that eight is not ten, and the original scalar loop finishes cells 8 and 9. For `n` below eight, a check skips the vector loop entirely.

These trip counts are measured, not inferred: instrumenting the optimized IR with LLVM's profiling passes and running the driver gives per-block counts for `n = 10`:

```plaintext
 - vector.ph: count = 1
 - vector.body: count = 1
 - middle.block: count = 1
 - for.body: count = 2
```

_Block counts from `opt -passes=pgo-instr-use,print<block-freq>`, shortened to the blocks discussed here._

This is also why unrolling is off. The default build reports `interleaved count: 4`: each vector trip handles four vectors of eight, so the vector loop needs at least 32 elements and our ten run entirely in the scalar loop (measured: `vector.body: count = 0`). The width is eight either way.

**The overlap check.** One more block runs before the vector loop, `vector.memcheck`. It is there because the C signature does not say whether `x` and `y` overlap. If `y` started one cell after `x`, the scalar loop would read a value it had just written, while the vector loop, which loads eight `x` values first, would read the old one. So LLVM compares the two address ranges at run time and falls back to the scalar loop if they overlap. Mark the pointers `restrict` and clang passes the promise on as `noalias` (LLVM's reference calls it "intentionally similar to the definition of restrict in C99"), and the check disappears. ML compilers get this for free because the framework allocated the buffers: in every XLA kernel I dumped, the buffers are marked `noalias` and the vector loops have no overlap check.

## When the vectorizer refuses: the dot product

Vectorizing is a rewrite, and a rewrite must keep the program's allowed behaviour. A dot product is a loop of the same shape, with the same flags and the same CPU:

```c
float dot(int n, const float *x, const float *y) {
  float s = 0.0f;
  for (int i = 0; i < n; i++)
    s += x[i] * y[i];
  return s;
}
```

LLVM declines:

```plaintext
dot.c:4:7: remark: loop not vectorized: cannot prove it is safe to
  reorder floating-point operations; allow reordering by specifying
  '#pragma clang loop vectorize(enable)' before the loop or by
  providing the compiler option '-ffast-math'.
```

_Re-wrapped to fit; the trailing `[-Rpass-analysis=loop-vectorize]` and a second, shorter remark cut._

![Top: the loop you wrote, s = ((x0 + x1) + x2) + x3 + ..., one running sum in order, against eight lanes, lane l = x[l] + x[l+8] + ...; s = lane0 + ... + lane7, marked different order of additions. Below, 24 terms x0 to x23 feeding eight lanes, x0+x8+x16 in lane 0 up to x7+x15+x23 in lane 7, and a final box s = lane0+...+lane7.](/assets/images/compiler-concepts-1-llvm-who-chose-eight/eight-partial-sums.png)

_What an eight-wide sum would compute: eight partial sums, combined at the end (schematic, ours)._

Eight lanes would mean eight partial sums (lane 0 adds elements 0, 8, 16 and so on) combined at the end, which is a different order of additions from the loop as written. For floats the order matters, because every addition rounds. A small C program of ours shows it on two tiny sums and on a thousand terms `x[i] = 1/(i+1)`, added left to right and with eight partial sums:

```plaintext
(1e8 + 1) - 1e8 = 0
(1e8 - 1e8) + 1 = 1
x[i] = 1/(i+1), y[i] = 1, n = 1000
sum, left to right        : 7.4854784
sum, 8 partial sums       : 7.48547077
dot(), -O3                : 7.4854784
dot(), -O3 -ffast-math    : 7.48547173
```

In the first line the 1 is lost to rounding. The last two lines are `dot` built twice. `-ffast-math` lets the compiler apply real-number rules to floats (clang's manual: "+ and * are associative"), so the loop is vectorized eight wide, with eight running sums kept in a vector `phi` and added together once after the loop:

```llvm
  %vec.phi = phi <8 x float> [ zeroinitializer, %vector.ph ],
                             [ %3, %vector.body ]
  ...
  %3 = fadd fast <8 x float> %2, %vec.phi
  ...
  %5 = tail call fast float @llvm.vector.reduce.fadd.v8f32(
           float -0.000000e+00, <8 x float> %3)
```

_From `dot.O3.fastmath.ll`, lines 23, 29 and 35, re-wrapped._

The fast-math result matches neither earlier answer; most likely the final reduction combines the lanes in yet another order. Sums, means and softmax denominators are all reductions, so when two builds of one reduction differ in the last digits, suspect the order of additions first.

## Answer one: for C, the middle end chose eight

Could the back end have widened the loop instead? Take IR that the vectorizer made four wide for a baseline x86 CPU (`<4 x float>`) and give it to `llc` with AVX2 and FMA turned on:

```bash
llc -O2 -mattr=+avx2,+fma saxpy.O3.nounroll.ll -o saxpy.O3sse-ir.llc-avx2.s
```

The loop body it writes:

```asm
    vmovups     (%rsi,%r8), %xmm2
    vfmadd213ps (%rdx,%r8), %xmm1, %xmm2 # xmm2 = (xmm1 * xmm2) + mem
    vmovups     %xmm2, (%rdx,%r8)
    addq        $16, %r8
```

_The vector loop body (labels, compare and branch cut; whitespace aligned)._

`llc` picked a better instruction, one fused multiply-add where the baseline build used `mulps` and `addps`, but on 128-bit `xmm` registers: four floats, 16 bytes per trip. Only when the middle end itself knows about AVX2 does the IR say `<8 x float>` and the back end use 256-bit `ymm` registers with `addq $32`. Choosing machine instructions for IR operations is called **instruction selection**; it improves the instructions and keeps the width it was given.

![Three assembly panes side by side: 4-wide IR plus AVX2 (vfmadd213ps on xmm, addq $16, 4 floats, 128 bits), 4-wide IR for the base target (movups, mulps, addps on xmm), and 8-wide IR plus AVX2 (vfmadd213ps on ymm, addq $32, 8 floats, 256 bits). Bottom left, the ladder C, LLVM IR, optimized IR, asm, with optimized IR marked chose 8: loop vectorizer (middle end), and asm marked better instructions, same 4 lanes.](/assets/images/compiler-concepts-1-llvm-who-chose-eight/answer-one-middle-end.png)

_Three runs: the back end improves instructions but keeps the width the middle end chose._

How does the vectorizer choose? It asks the target how wide its vector registers are and divides by the element size (256 bits over 32-bit floats is eight), then compares the cost of a few candidate widths and keeps the cheapest. On x86 the reported register width already respects a per-function preference, `prefer-vector-width`. The remarks, all at `-O3 -fno-unroll-loops`:

| clang target flags | vectorization width |
|---|---|
| (none: baseline x86-64) | 4 |
| `-mavx2 -mfma` | 8 |
| `-mavx2 -mfma -mprefer-vector-width=128` | 4 |
| `-march=skylake-avx512` | 8 |
| `-march=skylake-avx512 -mprefer-vector-width=512` | 16 |
| `-march=znver4` (this machine's CPU) | 16 |

Skylake server (`skylake-avx512`) has 512-bit registers and still gets eight, because LLVM's tuning for it includes "Prefer 256-bit AVX instructions". The tuning for this machine's CPU, an AMD Zen 4 with AVX-512, does not, so plain clang here chooses sixteen. Answer one: for C, LLVM's loop vectorizer chose eight, in the middle end, from what it knew about the target.

## Answer two: in XLA, the framework tells LLVM

Now the same question from an ML framework. Here is a GELU in JAX (the tanh approximation, purely elementwise), applied to 1,024 floats and compiled by XLA for the CPU:

```python
def gelu(x):  # tanh approximation, purely elementwise -> one loop fusion
    return 0.5 * x * (1.0 + jnp.tanh(0.7978845608 * (x + 0.044715 * x**3)))
```

XLA fuses the whole GELU into one **loop fusion**, a single kernel for all the elementwise operations. An **emitter**, the part of XLA that turns a fusion into code, writes it as a loop in **MLIR** (a framework within the LLVM project for building higher-level IRs), and a series of passes lowers that to LLVM IR: a scalar loop with loads, multiplies, adds and a store, much like saxpy. Before LLVM optimizes it, XLA puts one attribute on the kernel:

```llvm
attributes #0 = { uwtable "frame-pointer"="all" "prefer-vector-width"="256" }
```

_From XLA's dump of the GELU kernel (`ir-no-opt.ll`, line 62)._

That is the preference `-mprefer-vector-width` sets in clang. Plain clang chose sixteen on this machine, so which wins? LLVM's remark (printed with `--xla_backend_extra_options=-pass-remarks=loop-vectorize`) says `vectorization width: 8`, and the optimized IR loads `<8 x float>`. The preference wins.

The 256 is the default of the XLA flag `xla_cpu_prefer_vector_width` (`opts.set_xla_cpu_prefer_vector_width(256);`). XLA's source comment says "by default LLVM uses at most 256-bit registers", which, as the table above showed, holds for Intel server tuning but not for this AMD CPU. A second flag, `xla_cpu_max_isa`, caps the instruction set, which lets us imitate an older CPU on the same machine:

| `XLA_FLAGS` | width | registers |
|---|---|---|
| (default: prefer 256) | 8 | `ymm`, 256-bit |
| `--xla_cpu_prefer_vector_width=128` | 4 | `xmm`, 128-bit |
| `--xla_cpu_prefer_vector_width=512` | 16 | `zmm`, 512-bit |
| prefer 512 and `--xla_cpu_max_isa=AVX2` | 8 | `ymm`, 256-bit |
| prefer 512 and `--xla_cpu_max_isa=SSE4_2` | 4 | `xmm`, 128-bit |

The preference is a ceiling, not a demand: in these runs the width is the smaller of the preference and what the instruction set supports. Capped at SSE4.2 the kernel also has no FMA instructions, and the first outputs change from the fifth significant digit, most likely because each multiply and each add now rounds separately:

```plaintext
prefer 512, max_isa AVX2:   y[:4] = [-0.00363734 -0.00370563 ...]
prefer 512, max_isa SSE4_2: y[:4] = [-0.00363752 -0.00370581 ...]
```

_The GELU's first outputs from two runs (labels ours, values verbatim, cut after two)._

![A table of XLA flags against LLVM's remark and the register used: prefer 512 alone gives width 16 on zmm; then, all with prefer 512, max_isa AVX512 gives 16 on zmm, AVX2 gives 8 on ymm and SSE4_2 gives 4 on xmm. At the left, the ladder JAX/XLA, HLO, MLIR, LLVM IR, asm.](/assets/images/compiler-concepts-1-llvm-who-chose-eight/xla-isa-cap.png)

_The same GELU with a 512-bit preference under three instruction-set caps: the width follows the smaller of the two._

Answer two: in XLA, eight was the framework's choice, handed to LLVM as a preference. LLVM's vectorizer still does the work, but the number comes from a flag one level above it.

## Answer three: in Triton, the layout decides above LLVM

So far, eight meant how many floats one vector instruction computes. On a GPU the question gets broader: who decides how much work one instruction does? Here is saxpy as a Triton kernel, compiled for an NVIDIA GPU (target `sm_80`):

```python
@triton.jit
def saxpy(x_ptr, y_ptr, out_ptr, a, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a * x + y, mask=mask)
```

Triton lowers this through its own levels: Triton IR (built in MLIR), then a GPU version that adds a **layout** saying which thread owns which elements, then LLVM IR, then **PTX**, NVIDIA's virtual GPU assembly. A block of 1,024 elements runs on 128 threads (4 groups of 32), eight elements per thread. I compiled the kernel twice: with no hints, and with the hint Triton's JIT attaches when the pointers are 16-byte aligned (`tt.divisibility = 16`):

```plaintext
no hint:  #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32],
                        warpsPerCTA = [4], order = [0]}>
          PTX: 16 ld.global.b32, 8 st.global.b32, 8 fma.rn.f32

aligned:  #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32],
                        warpsPerCTA = [4], order = [0]}>
          PTX: 4 ld.global.v4.b32, 2 st.global.v4.b32, 8 fma.rn.f32
```

_Layouts from the Triton GPU IR and instruction counts from the PTX, per thread (re-wrapped and combined from two compiles)._

Without the hint each thread loads one element at a time: sixteen 32-bit loads, eight for `x` and eight for `y`. With it, each thread takes four neighbours at a time and needs four loads of 128 bits. Four floats is the most Triton puts in one access, because its coalescing pass caps an access at 128 bits. The arithmetic did not get wider: eight fused multiply-adds per thread in both builds. What changed is how much one load moves.

Where is LLVM in this? By the time the kernel reaches LLVM IR, Triton has already written those loads as inline assembly, PTX text inside the IR that LLVM passes through without looking in:

```llvm
%21 = tail call { i32, i32, i32, i32 } asm sideeffect "...
  @$5 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $4 + 0 ];", ...
```

_The first global load in Triton's LLVM IR, cut and re-wrapped._

So LLVM has no width left to choose. It writes the rest of the kernel as PTX, and NVIDIA's `ptxas` turns that into the binary the GPU runs. Answer three: the layout chose four floats per load, above LLVM. That is a different number from the CPU's eight lanes, but the same question of how much work one instruction does, and who decided.

![The 1024-element block drawn as a grid over four warps, thread 0's two groups of four cells lit; above it: Triton's cap here, 128 bits per load / 32-bit float = 4, and 1024 / 128 = 8 per thread. Below, a table: no hint, 1 element at a time, 16 ld.global.b32, 8 fma.rn.f32; 16-byte aligned pointers, 4 at a time, 4 ld.global.v4.b32, 8 fma.rn.f32.](/assets/images/compiler-concepts-1-llvm-who-chose-eight/triton-layout-loads.png)

_One Triton kernel, two layouts: wider loads, the same arithmetic (grid ours, drawn from the layout; counts from the compiled PTX)._

## What LLVM decides, and what it is handed

Three paths, three answers. For C, LLVM's loop vectorizer chose eight in the middle end, from the target. For XLA, the framework chose it through a preference, capped by what the instruction set supports. For Triton, the number was four floats per load, fixed by the layout before LLVM saw the code.

The MLIR paper describes LLVM IR as "roughly 'C with vectors'": scalars, vectors, pointers and branches, but no tensors, fusions or layouts. That is why ML compilers make their big decisions above LLVM, at levels they build themselves, and hand LLVM the result. LLVM is the last mile: it makes the hidden work explicit, cleans it up, vectorizes when it can prove that is safe, and writes good instructions for many targets.

Two habits follow from this. To see what the vectorizer did, ask it: `-Rpass=loop-vectorize` in clang, `--xla_backend_extra_options=-pass-remarks=loop-vectorize` in XLA's CPU flags; a refusal comes with a reason. And before turning a knob, check whether it lives in LLVM or above it: vector width on XLA's CPU path is an XLA flag, and the size of a Triton load is a layout decision driven by alignment.

## Where to go deeper

This post and the video aim at intuition, not at writing LLVM IR by hand. If you want the IR itself in depth (phis, GEPs, undefined behaviour), the tutorial I would start with is the 2019 EuroLLVM talk ["LLVM IR Tutorial - Phis, GEPs and other things, oh my!"](https://www.youtube.com/watch?v=m8G_S5LwlTo), given by LLVM developers.

## Sources

- LLVM's design (three phases, IR as the only interface to the optimizer): [The Architecture of Open Source Applications, "LLVM"](https://aosabook.org/en/v1/llvm.html)
- LLVM 18.1.8 language reference: [intrinsics](https://releases.llvm.org/18.1.8/docs/LangRef.html#intrinsic-functions), [phi](https://releases.llvm.org/18.1.8/docs/LangRef.html#phi-instruction), [noalias](https://releases.llvm.org/18.1.8/docs/LangRef.html#paramattrs), [fast-math flags](https://releases.llvm.org/18.1.8/docs/LangRef.html#fast-math-flags)
- [LLVM vectorizers](https://releases.llvm.org/18.1.8/docs/Vectorizers.html#command-line-flags); the loop vectorizer's [width](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Transforms/Vectorize/LoopVectorize.cpp#L4777-L4800) and [cost comparison](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Transforms/Vectorize/LoopVectorize.cpp#L5024-L5099); its [refusal remark](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Transforms/Vectorize/LoopVectorize.cpp#L9974-L9981)
- x86 register width and `prefer-vector-width`: [X86TargetTransformInfo.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Target/X86/X86TargetTransformInfo.cpp#L177-L189), [X86Subtarget.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Target/X86/X86Subtarget.cpp#L307-L313), CPU tunings in [X86.td](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Target/X86/X86.td#L975-L985)
- [clang's `-ffast-math`](https://releases.llvm.org/18.1.8/tools/clang/docs/UsersManual.html#cmdoption-ffast-math); [LLVM's NVPTX back end and ptxas](https://releases.llvm.org/18.1.8/docs/NVPTXUsage.html)
- saxpy: [reference BLAS `saxpy.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/BLAS/SRC/saxpy.f#L27)
- XLA at the commit bundled with jax 0.10.2: [architecture (CPU and GPU use LLVM)](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/docs/architecture.md#L60-L62), [emitters](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/docs/emitters.md#L3-L9), [`xla_cpu_prefer_vector_width` default](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/xla/debug_options_flags.cc#L229), [`xla_cpu_max_isa`](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/xla/debug_options_flags.cc#L1438-L1445), [the 256-bit comment](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/xla/backends/cpu/codegen/kernel_api_ir_builder.cc#L562-L565)
- Triton 3.6.0: [divisibility hint](https://github.com/triton-lang/triton/blob/7c56a5e40f7fd928dfd5c72902d5def0097db73a/python/triton/backends/compiler.py#L78-L90), [128-bit cap per access](https://github.com/triton-lang/triton/blob/7c56a5e40f7fd928dfd5c72902d5def0097db73a/lib/Dialect/TritonGPU/Transforms/Utility.cpp#L123-L142), [PTX and cubin stages](https://github.com/triton-lang/triton/blob/7c56a5e40f7fd928dfd5c72902d5def0097db73a/third_party/nvidia/backend/compiler.py#L540-L546)
- [MLIR: A Compiler Infrastructure for the End of Moore's Law](https://arxiv.org/abs/2002.11054v2) ("C with vectors")

All program text and numbers in this post come from running the demos for the video: LLVM 18.1.8 (Ubuntu build), jax and jaxlib 0.10.2 on CPU, and Triton 3.6.0 compiled for `sm_80` without a GPU, on one x86-64 machine with an AMD Zen 4 CPU. The block counts come from an instrumented build with `n = 10`. The overlapping-arrays scenario is hypothetical, and the "most likely" readings of the fast-math and SSE4.2 results are mine.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<!-- The theme sets white-space: nowrap on table cells, so a wide table gets a horizontal scrollbar. Let cells wrap in this post. -->
<style>
  article header .preview-img, article header .preview-img + figcaption { display: none; }
  .content .table-wrapper > table thead th,
  .content .table-wrapper > table tbody tr td { white-space: normal; vertical-align: top; }
</style>
