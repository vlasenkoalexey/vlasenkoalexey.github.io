---
title: "Compiler Concepts for ML Engineers, Part 2: How Lowering Works"
list_title: "Compiler Concepts, Part 2: How Lowering Works"
date: 2026-12-20 12:02:00 -0800
description: "How a compiler turns a program at one level into the next level down: one StableHLO tensor add followed to four bytes of x86 machine code with real upstream MLIR and LLVM passes. The iteration space and the scalar body, rewrite rules (match, replace, legal), partial conversion, and three kinds of rewrite: canonical, required and performance."
categories: [Machine Learning, Compilers]
tags: [compiler-concepts, lowering, mlir, llvm, stablehlo, linalg, xla, jax]
image:
  path: /assets/images/compiler-concepts-2-how-lowering-works/hero.png
  alt: "Compiler Concepts for ML Engineers, Part 2: How Lowering Works. One tensor add, down to bytes: two rows of four floats added into 11 22 33 44, then the same four positions sharing one scalar add, then the four bytes c5 fa 58 06."
---

> **The series**
> 1. [LLVM: Who Chose Eight?](/2026/12/compiler-concepts-1-llvm-who-chose-eight/)
> 2. How Lowering Works: From One Level to the Next (this post)
> 3. [Lowerings You Can Trust: Test, Check, Prove, with Lean](/2026/12/compiler-concepts-3-lowerings-you-can-trust/)
> 4. [Who Decides What's Fast? Fusion, Cost Models and Autotuning](/2026/12/compiler-concepts-4-who-decides-whats-fast/)
>
> Videos: [the Compiler Concepts playlist](https://www.youtube.com/playlist?list=PLFaQbwyMu8WM). All parts: [posts tagged compiler-concepts](/tags/compiler-concepts/).
{: .prompt-info }

{% include embed/youtube.html id='5izk6yq1-ro' %}

When JAX compiles an elementwise add of two float arrays, the program it hands to its compiler is a single op on whole tensors. No processor runs that. An x86 CPU adds one float, or a short vector of floats, per instruction, and to run the add it needs three things the tensor op does not say: a loop over the elements, a place in memory for every value, and an add instruction for each element, encoded as bytes. **Lowering** is how a compiler gets from the first program to the second. It rewrites a program at one level into a program at the next level down, many times, until only bytes a processor can run are left.

If you read XLA or MLIR dumps, write an operator lowering for a new op, or try to work out why a fused kernel came out the way it did, you are reading the output of these steps. Knowing what each step does tells you where to look when the result is slow or wrong. In this post I follow one tensor add from StableHLO down to four bytes of x86 machine code, and at every step I ask which rule fired and why that one. The main ideas fit in four steps:

1. One op on tensors becomes an **iteration space** and a **scalar body**.
2. A **rewrite rule** does that step, in three parts: match, replace, and a list of what is legal.
3. Rewrites come in **three kinds**: some pick a standard form, some are required by the target, and only some compare costs.
4. The rest of the way down makes **one decision explicit per step**: memory, order, control, addresses, instructions, bytes.

The video goes further into XLA's emitters, MLIR's dialect conversion and LLVM's machine-code layer; here I keep those short and stay on the spine.

All program text and outputs below come from running our demos on CPU, with pinned versions: LLVM 18.1.8, jax 0.10.2, and a StableHLO build (commit `cd46a3f`) that bundles MLIR at llvm-project `746f15b`.

## One tensor add, and what a machine needs to run it

Here is the add, as StableHLO. StableHLO is the tensor-level form that JAX hands to its compiler, and `tensor<4xf32>` means four 32-bit floats:

```mlir
func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = stablehlo.add %a, %b : tensor<4xf32>
  return %0 : tensor<4xf32>
}
```

We run it with `a = [1, 2, 3, 4]` and `b = [10, 20, 30, 40]`, so the answer we expect at the bottom is `[11, 22, 33, 44]`. Everything in between is one program, rewritten level by level.

## The central step: an iteration space and a scalar body

The first problem is that the op talks about whole tensors, while every level below it talks about one element at a time. Most lowering of tensor ops is built on one idea that bridges the two. You split the op into two parts. The first is an iteration space: the set of positions, here 0 to 3, each independent of the others. The second is a scalar body: what happens at one position, here a single float add. Position 0 reads 1 from the first input and 10 from the second, the body adds them, and 11 is written to position 0 of the result. Every other position does the same, in any order.

That is exactly what one upstream pass, StableHLO's conversion to Linalg (`stablehlo-legalize-to-linalg`), writes. **MLIR** is the compiler framework StableHLO is built on. MLIR programs are made of **dialects**: a dialect is a family of ops, types and attributes with a shared prefix (`linalg.`, `arith.`, `stablehlo.`), and anyone can add one without changing MLIR itself. LLVM IR, by contrast, has one fixed set of instructions. **Linalg** is the dialect for loop-shaped ops on tensors and buffers, and **arith** is the dialect of scalar arithmetic. Here is the add after that one pass (re-wrapped to fit, no other change):

```mlir
#map = affine_map<(d0) -> (d0)>
%0 = tensor.empty() : tensor<4xf32>
%1 = linalg.generic {indexing_maps = [#map, #map, #map],
                     iterator_types = ["parallel"]}
       ins(%arg0, %arg1 : tensor<4xf32>, tensor<4xf32>)
       outs(%0 : tensor<4xf32>) {
^bb0(%in: f32, %in_0: f32, %out: f32):
  %2 = arith.addf %in, %in_0 : f32
  linalg.yield %2 : f32
} -> tensor<4xf32>
```

The `linalg.generic` op is a loop written as one op, and it holds both parts. The iteration space is in the attributes: `#map` is the identity map, so position `d0` of the loop reads position `d0` of each input and writes position `d0` of the output, and `iterator_types = ["parallel"]` says the one loop dimension has no order. The scalar body is the block after it: `%in` and `%in_0` are this element of each input, `arith.addf` adds them, and `linalg.yield` hands back this element's result. `tensor.empty()` only gives the result a shape to fill.

![The linalg.generic from the pass output above the central picture: input rows a = 1 2 3 4 and b = 10 20 30 40, result row 11 22 33 44, four position boxes 0 to 3 labelled every position: parallel, and one body box with a plus sign tied to the arith.addf line.](/assets/images/compiler-concepts-2-how-lowering-works/iteration-space-scalar-body.png)

## How a rewrite rule does it: match, replace, legal

So which rule wrote that op? A **rewrite rule** (MLIR calls it a pattern) has three parts. It matches an op, it builds a replacement and removes the original, and the pass that runs it carries a list of what counts as finished.

**Match.** The rule here is `PointwiseToLinalgPattern` in StableHLO's Linalg conversion. It matches an elementwise op on tensors, an op that does the same thing at every position, and the same rule is registered for about fifty of them. The registration list in [StablehloToLinalgPointwise.cpp](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/StablehloToLinalgPointwise.cpp#L224-L254) starts with `AbsOp, AddOp, AndOp, Atan2Op, ...` (line 288).

**Replace.** The rule builds a `linalg.generic` over the same positions, puts the matching scalar op in the body, and replaces the original op with the new one's result. Which scalar op goes in the body comes from a table, one entry per StableHLO op. This is the entry for add, verbatim from [MapStablehloToScalarOp.h](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/MapStablehloToScalarOp.h#L50-L56), lines 51-56 (the closing brace is past the excerpt):

```cpp
template <>
struct StablehloToScalarOp<stablehlo::AddOp> {
  using FOp = ::mlir::arith::AddFOp;
  using IOp = ::mlir::arith::AddIOp;
  using UOp = ::mlir::arith::AddIOp;
  using COp = ::mlir::complex::AddOp;
```

A float add becomes `arith.addf`, a signed or unsigned integer add becomes `arith.addi`, and a complex add becomes `complex.add`. The last step of the rule is one line, `rewriter.replaceOp(op, linalgOp->getResults());` (line 254): remove the original and point its users at the new result.

**Legal.** The pass lists the dialects it converts into. This is from [StablehloLegalizeToLinalg.cpp](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/StablehloLegalizeToLinalg.cpp#L2707-L2729), shortened to the two parts that matter (lines 2709-2713 and 2726, dedented):

```cpp
target->addLegalDialect<
    bufferization::BufferizationDialect, arith::ArithDialect,
    complex::ComplexDialect, linalg::LinalgDialect, math::MathDialect,
    tensor::TensorDialect, sparse_tensor::SparseTensorDialect,
    scf::SCFDialect, shape::ShapeDialect>();
// ...
if (failed(applyPartialConversion(getOperation(), *target, patterns))) {
```

StableHLO is not on that list. The pass rewrites every StableHLO op it has a rule for and stops when no rule is left to apply. After the rewrite, our add is made only of listed ops (`linalg`, `arith`, `tensor`), so for the add this step is finished.

![The rule card: MATCH an elementwise op on tensors, REPLACE with a generic op plus a scalar op in the body, LEGAL done when no rule is left to apply. Beside it the legal dialect chips arith, linalg, tensor, math, scf, a dashed stablehlo.* chip marked not on the list, and our add now written as linalg.generic and arith.addf.](/assets/images/compiler-concepts-2-how-lowering-works/rewrite-rule-match-replace-legal.png)

### What happens to an op with no rule

That last line says `applyPartialConversion`, and the word partial matters in practice. MLIR's dialect conversion framework, which this pass uses, sorts ops into three groups: legal ops may stay, illegal ops must be converted, and ops nobody marked are unknown. A **partial conversion** converts every op it has a pattern for and lets unknown ops with no pattern stay. A **full conversion** fails unless every op ends up legal. Since StableHLO is not marked illegal here, a StableHLO op with no pattern simply passes through.

To see it, I gave the pass a module with an add followed by a custom call to a kernel of my own. The input:

```mlir
%0 = stablehlo.add %a, %a : tensor<4xf32>
%1 = stablehlo.custom_call @my_kernel(%0) : (tensor<4xf32>) -> tensor<4xf32>
```

And after the pass (shortened: the `linalg.generic` attributes are cut, and the indentation removed):

```mlir
%1 = linalg.generic {...} ins(%arg0, %arg0 : ...) outs(%0 : ...) {
^bb0(%in: f32, %in_0: f32, %out: f32):
  %3 = arith.addf %in, %in_0 : f32
  linalg.yield %3 : f32
} -> tensor<4xf32>
%2 = stablehlo.custom_call @my_kernel(%1) : (tensor<4xf32>) -> tensor<4xf32>
```

The add has a pattern, so it was converted. The custom call has none, so it is left in place, with no error. That is the behavior you want when a later stage, not this pass, knows what `my_kernel` is.

![The partial conversion board: the input with stablehlo.add and stablehlo.custom_call @my_kernel, the output with linalg.generic and the custom call unchanged, and three columns LEGAL (arith, linalg, tensor and six more dialects, the converted add), MUST CONVERT, and UNKNOWN holding stablehlo.custom_call with no pattern: left in place, no error.](/assets/images/compiler-concepts-2-how-lowering-works/partial-conversion-board.png)

## Why stop at a loop-shaped op

Why not write plain loops straight away? Because a structured op still says what the loop means: which positions exist, and that they are independent. Take two elementwise ops in a row. Over the same positions, a compiler can see that they share one iteration space and run both in one loop, reading each element once.

XLA, the compiler JAX uses, does this, and it decides on its own tensor-level ops (called HLO) before any loop exists. A GELU from JAX, several multiplies and adds and a hyperbolic tangent, became one **fusion** (a group of ops run as one kernel) and only then one loop over 1024 elements. This is what XLA's CPU backend wrote for it, after optimization (lines 10-23 of the dump, re-wrapped and dedented):

```mlir
%0 = scf.for %arg2 = %c0 to %c1024 step %c1
    iter_args(%arg3 = %arg1) -> (tensor<1024xf32>) {
  %extracted = tensor.extract %arg0[%arg2] : tensor<1024xf32>
  %1 = arith.mulf %extracted, %extracted : f32
  %2 = arith.mulf %1, %extracted : f32
  %3 = arith.mulf %2, %cst : f32
  %4 = arith.addf %extracted, %3 : f32
  %5 = arith.mulf %4, %cst_0 : f32
  %6 = math.tanh %5 : f32
  %7 = arith.mulf %extracted, %cst_1 : f32
  %8 = arith.addf %6, %cst_2 : f32
  %9 = arith.mulf %7, %8 : f32
  %inserted = tensor.insert %9 into %arg3[%arg2] : tensor<1024xf32>
  scf.yield %inserted : tensor<1024xf32>
}
```

One loop, one element extracted per iteration, all the GELU math in the body, one element inserted. Once a loop is written out with loads and stores, the fact that every position is independent has to be rediscovered by analysis. In my reading, that is why fusing, tiling and splitting work across cores are easier at the structured level.

This loop was not produced by a rewrite rule. XLA built it with an **emitter**: C++ code that takes a whole fusion and writes the MLIR for it. XLA's [emitters doc](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/docs/emitters.md) lists seven kinds for its GPU backend, chosen by the fusion's most important op, with the loop emitter as the default; the CPU backend uses the same [loop emitter](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/xla/codegen/emitters/loop_kernel_emitter.cc#L171-L238). Rules and emitters build IR the same way, with builder objects that track where to insert and create ops on request. The difference, in my words, is scope: a rule matches one op and replaces it, and an emitter generates a whole fused group. The two complement each other.

## Three kinds of rewrite

Not every rewrite is about loops, and not every rewrite is a choice. I find it useful to sort them into three kinds, because they are justified differently: a canonical rewrite only puts code into a standard form, a required rewrite exists because the target lacks something, and only a performance rewrite compares costs. What makes any of them correct is not that it is cheaper but that it preserves the program's allowed behavior.

### Canonical: one standard form

LLVM, the compiler framework XLA's emitters lower to, has a **peephole pass**, `instcombine`, that looks at a few instructions at a time and rewrites them into one canonical form. Given a multiply by two, it writes a shift left by one. This is LLVM 18.1.8's `opt -passes=instcombine`, before and after:

```llvm
define i32 @times2(i32 %x) {
  %r = mul i32 %x, 2
  ret i32 %r
}
```

```llvm
define i32 @times2(i32 %x) {
  %r = shl i32 %x, 1
  ret i32 %r
}
```

The rule sits in [InstCombineMulDivRem.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Transforms/InstCombine/InstCombineMulDivRem.cpp#L240-L254) under the comment "Replace X*(2^C) with X << C, where C is either a scalar or a vector." The rule is not there because a shift is faster on a particular chip. LLVM's [InstCombine contributor guide](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.0/llvm/docs/InstCombineContributorGuide.md#canonicalization-and-target-independence) says "the chosen canonical form needs to be the same for all targets, and not depend on target-specific cost modelling"; target costs are handled later, in the back end. Each level picks its own standard form: MLIR's [canonicalization guide](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/mlir/docs/Canonicalization.md) gives turning `x + x` into `x * 2` as a good canonicalization, because `x` is then used once.

### Required: the target lacks a type

The second kind is forced. Here is a 128-bit integer add in LLVM IR:

```llvm
define i128 @add128(i128 %a, i128 %b) {
  %s = add i128 %a, %b
  ret i128 %s
}
```

A 64-bit x86 CPU computes on 64-bit registers, so the back end cannot keep this add as it is. Its **legalizer**, the phase that rewrites types and operations the target does not support, splits each 128-bit value into a low and a high 64-bit half, then adds half by half. Written out as C on unsigned 64-bit halves, with `a_lo` and `a_hi` for the halves of `a`:

```c
lo    = a_lo + b_lo;              /* wraps modulo 2^64                 */
carry = lo < a_lo;                /* 1 if the low add overflowed       */
hi    = a_hi + b_hi + carry;      /* the carry moves up                */
```

That sketch is ours; x86 does the same thing with two instructions. This is `llc -O2` for x86-64:

```asm
add128:
    movq    %rdi, %rax
    addq    %rdx, %rax
    adcq    %rcx, %rsi
    movq    %rsi, %rdx
    retq
```

`addq` adds the low halves and records the carry in the CPU's flags register; `adcq`, add with carry, adds the high halves plus that flag. The `movq` lines only move values into the registers the calling convention expects. Running the compiled function with a low half of all ones plus one shows the carry crossing over:

```text
a  = hi 0x0000000000000000 lo 0xffffffffffffffff
b  = hi 0x0000000000000000 lo 0x0000000000000001
a+b= hi 0x0000000000000001 lo 0x0000000000000000
```

![Legalization of add i128: a and b split into high 64 and low 64 halves, the low halves 0xffffffffffffffff plus 1 wrapping to 0 with a carry of 1 into the high half, the formulas lo, carry and hi with their values, and the x86-64 assembly with addq and adcq lit.](/assets/images/compiler-concepts-2-how-lowering-works/legalize-i128-carry.png)

### Performance: when cost decides

Only the third kind compares costs. Two examples show what that means.

The first is a choice between patterns. When several patterns match one op, MLIR tries them in order of a **benefit** number, highest first. StableHLO's Linalg conversion gives its specialized matmul patterns benefit 2 and the generic one benefit 1, under the comment "Ensure specialized patterns are higher priority than their generic versions." I ran the pass on three `stablehlo.dot_general` ops, and this is the op each became:

```text
matmul: linalg.matmul
batch_matmul: linalg.batch_matmul
two_contracting: linalg.generic
```

A plain matmul stays a named matmul op, so later steps still know what it is. The third case has two contracting dimensions, which no specialized pattern matches, so the generic one fires.

The second example shows that cost can surprise. On x86, a multiply followed by an add can become one **fused multiply-add** (FMA) instruction, but only if the program permits it, because one rounding instead of two can change the result. Our demo in C makes the difference visible: with `a = b = 1 + 2^-12` and `c = -(1 + 2^-11)`, multiply-then-add gives `0` and `fmaf` gives `5.96046448e-08`. Suppose fusing is permitted. Is it faster? I asked `llvm-mca`, LLVM's static simulator, which takes machine code and estimates how a given CPU runs it. The input is a loop on a Skylake core where each result feeds the next iteration:

```asm
# a*b+c as two instructions, result fed back as the next c
vmulss %xmm1, %xmm0, %xmm3
vaddss %xmm2, %xmm3, %xmm2
```

```asm
# a*b+c as one fused instruction, result fed back as the next c
vfmadd231ss %xmm1, %xmm0, %xmm2
```

Over 100 iterations, the separate pair issues 200 micro-operations in 407 cycles, and the fused instruction issues 100 micro-operations in 403 cycles. Half the work, yet about four cycles per iteration either way, because every iteration waits for the previous result. Fewer instructions is not the same as faster.

![Two instructions versus one fused instruction under llvm-mca on Skylake, 100 iterations: total uOps 200 versus 100, total cycles 407 versus 403; under them each iteration waits on the previous one, about 4 cycles per iteration either way; caption fewer instructions is not the same as faster.](/assets/images/compiler-concepts-2-how-lowering-works/fma-half-the-work-same-speed.png)

## The rest of the way down, one decision per step

After the central step, the add is a `linalg.generic` on tensors. To get to bytes it goes through six more levels, and each one makes one more thing explicit. I ran it with real upstream passes from Python, through the MLIR bindings in the StableHLO build. The pass order is mine, assembled from upstream passes; it is not one upstream pipeline. The driver, shortened (pass options and helper passes cut):

```python
STAGES = [  # shortened: options and helper passes cut
    ("1 stablehlo -> linalg on tensors", "stablehlo-legalize-to-linalg"),
    ("2 tensors -> buffers (memref)", "one-shot-bufferize{...},..."),
    ("3 linalg -> loops (scf.for)", "func.func(convert-linalg-to-loops)"),
    ("4 structured loops -> branches (cf)", "convert-scf-to-cf"),
    ("5 arith/memref/func/cf -> llvm dialect", "convert-arith-to-llvm,..."),
]
m = ir.Module.parse(src)
for i, (title, pipe) in enumerate(STAGES, start=1):
    run(m, pipe)
```

| Level | What becomes explicit | How |
|---|---|---|
| Linalg on tensors | positions and one body | `stablehlo-legalize-to-linalg` |
| Linalg on buffers | memory: tensors become `memref` buffers, the result an output buffer the caller passes in | bufferization passes |
| `scf.for` loop | order: positions 0, 1, 2, 3 | `convert-linalg-to-loops` |
| `cf` branches | control: a header block, a body block, an exit | `convert-scf-to-cf` |
| LLVM dialect | addresses: buffers become plain pointers | `convert-*-to-llvm` |
| LLVM IR | the same program in LLVM's own IR | translation |
| x86-64 machine code | instructions | LLVM at `-O2` |
| bytes | the encoding of each instruction | LLVM's machine-code layer |

Three of those levels are worth seeing. After lowering to loops, the parallel positions are a counted loop from 0 up to, not including, 4, with two loads, one add and one store inside:

```mlir
scf.for %arg3 = %c0 to %c4 step %c1 {
  %0 = memref.load %arg0[%arg3] : memref<4xf32>
  %1 = memref.load %arg1[%arg3] : memref<4xf32>
  %2 = arith.addf %0, %1 : f32
  memref.store %2, %arg2[%arg3] : memref<4xf32>
}
```

In LLVM IR, the loop counter that each branch hands to the loop header becomes a **phi**: a value picked by which block control came from, here `0` from the entry block and the next count from the body (line 8 of the IR):

```llvm
%5 = phi i64 [ %14, %7 ], [ 0, %3 ]
```

Then x86 machine code, where instruction selection makes its own choice. At `-O2` LLVM unrolled all four iterations, and since x86 has an add that reads one input straight from memory, the second load and the add became one instruction. The first of the four copies, from the disassembly of the JIT-compiled object:

```asm
vmovss  (%rdi), %xmm0
vaddss  (%rsi), %xmm0, %xmm0
vmovss  %xmm0, (%rdx)
```

Finally, bytes, because a processor does not read assembly text. LLVM's assembler, `llvm-mc`, shows the encoding of that add (whitespace adjusted):

```asm
vaddss  (%rsi), %xmm0, %xmm0    # encoding: [0xc5,0xfa,0x58,0x06]
```

The same four bytes, `c5 fa 58 06`, sit at offset 4 of the object file that the MLIR JIT produced for our tensor add. And it runs (the output line wrapped after `b`):

```text
a = [1.0, 2.0, 3.0, 4.0]  b = [10.0, 20.0, 30.0, 40.0]
add(a, b) = [11.0, 22.0, 33.0, 44.0]
```

![The rewrite ladder from StableHLO down to bytes, with the add drawn at each rung: the tensor add, the positions with one body, three buffers, the ordered loop, header, body and exit blocks, a pointer to element i, the vaddss instruction and the bytes c5 fa 58 06; on the right what each step made explicit: positions and one body, memory, order, control, addresses, instructions, encoding.](/assets/images/compiler-concepts-2-how-lowering-works/one-op-level-by-level.png)

## What to take away

An op on whole tensors becomes an iteration space and a scalar body, then buffers, loops, branches, instructions and bytes, each step making one more decision explicit. Most of the steps are rewrite rules: match an op, replace it, and stop when no rule is left to apply, leaving ops with no rule in place in a partial conversion. Emitters write whole fused groups instead. Some rewrites only pick a standard form, some are required because the target lacks something, and only some compare costs, which can surprise you. And every one of them must keep the program's allowed behavior.

## Sources

- MLIR paper: [arXiv 2002.11054](https://arxiv.org/abs/2002.11054v2) (v2)
- MLIR docs at llvm-project `746f15b`: [DialectConversion.md](https://github.com/llvm/llvm-project/blob/746f15b85750a8d75912dfd4c88d481cc9d5c6ad/mlir/docs/DialectConversion.md) (conversion target, partial and full conversion), [PatternRewriter.md](https://github.com/llvm/llvm-project/blob/746f15b85750a8d75912dfd4c88d481cc9d5c6ad/mlir/docs/PatternRewriter.md#benefit) (benefit)
- MLIR docs at LLVM 18.1.8: [LangRef.md](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/mlir/docs/LangRef.md#dialects) (dialects), [Canonicalization.md](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/mlir/docs/Canonicalization.md), [Dialects/LLVM.md](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/mlir/docs/Dialects/LLVM.md), [TargetLLVMIR.md](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/mlir/docs/TargetLLVMIR.md)
- StableHLO at `cd46a3f`: [StablehloToLinalgPointwise.cpp](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/StablehloToLinalgPointwise.cpp#L224-L254), [MapStablehloToScalarOp.h](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/MapStablehloToScalarOp.h#L50-L56), [StablehloLegalizeToLinalg.cpp](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/StablehloLegalizeToLinalg.cpp#L2707-L2729), [StablehloToLinalgDotProduct.cpp](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/StablehloToLinalgDotProduct.cpp#L320-L333)
- XLA at `5a9e73c`: [docs/emitters.md](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/docs/emitters.md), [loop_kernel_emitter.cc](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/xla/codegen/emitters/loop_kernel_emitter.cc#L171-L238)
- LLVM 18.1.8: [InstCombineMulDivRem.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/Transforms/InstCombine/InstCombineMulDivRem.cpp#L240-L254), [LegalizeIntegerTypes.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/CodeGen/SelectionDAG/LegalizeIntegerTypes.cpp#L3194-L3225), [Code generator: legalizing types](https://releases.llvm.org/18.1.8/docs/CodeGenerator.html#selectiondag-legalizetypes-phase), [the MC layer](https://releases.llvm.org/18.1.8/docs/CodeGenerator.html#the-mc-layer), [LangRef: fast-math flags](https://releases.llvm.org/18.1.8/docs/LangRef.html#fast-math-flags) (the contract flag), [DAGCombiner.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/lib/CodeGen/SelectionDAG/DAGCombiner.cpp#L15547-L15590) (when an FMA may be formed), [DAGISelEmitter.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/llvm/utils/TableGen/DAGISelEmitter.cpp#L77-L116) (larger patterns first), [llvm-mca](https://releases.llvm.org/18.1.8/docs/CommandGuide/llvm-mca.html), [Kaleidoscope tutorial, chapter 3](https://releases.llvm.org/18.1.8/docs/tutorial/MyFirstLanguageFrontend/LangImpl03.html) (the IR builder)
- LLVM 19.1.0: [InstCombine contributor guide](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.0/llvm/docs/InstCombineContributorGuide.md#canonicalization-and-target-independence)

All program text and outputs in this post come from running our demos on one x86-64 CPU machine with LLVM 18.1.8, jax 0.10.2 and the StableHLO build at `cd46a3f`: the seven-level lowering and its run, the partial conversion, the pattern choice for the three dot ops, `instcombine`, the 128-bit add and its run, the FMA rounding program, and the `llvm-mca` numbers. The GELU loop is XLA:CPU's own dump from jax 0.10.2. The 128-bit add formula in C and the pass order are ours.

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
