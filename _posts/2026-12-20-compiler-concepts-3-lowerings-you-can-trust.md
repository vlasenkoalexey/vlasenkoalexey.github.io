---
title: "Compiler Concepts for ML Engineers, Part 3: Lowerings You Can Trust"
list_title: "Compiler Concepts, Part 3: Lowerings You Can Trust"
date: 2026-12-20 12:03:00 -0800
description: "How do we know a compiler step kept a program's meaning? One integer divide from JAX, the guard StableHLO's Linalg pass wraps around it, why that guard must exist, what correct means for a rewrite (more defined, never less), three strengths of evidence (test, check each run, prove), and Lean used both to lower and to prove, with what the proof still leaves trusted."
categories: [Machine Learning, Compilers]
tags: [compiler-concepts, lean, verification, compilers, mlir, stablehlo, llvm, jax]
image:
  path: /assets/images/compiler-concepts-3-lowerings-you-can-trust/hero.png
  alt: "Lowerings You Can Trust, Compiler Concepts for ML Engineers, Part 3: test, check, prove - with Lean. A large 7 / 0 = -1 with a question mark, the -1 linked to a rule card stablehlo.divide -> guarded divide, and four badges: TESTED, CHECKED EACH RUN, PROVED (MODEL), TRUSTED."
---

> **The series**
> 1. [LLVM: Who Chose Eight?](/2026/12/compiler-concepts-1-llvm-who-chose-eight/)
> 2. [How Lowering Works: From One Level to the Next](/2026/12/compiler-concepts-2-how-lowering-works/)
> 3. Lowerings You Can Trust: Test, Check, Prove, with Lean (this post)
> 4. [Who Decides What's Fast? Fusion, Cost Models and Autotuning](/2026/12/compiler-concepts-4-who-decides-whats-fast/)
>
> Videos: [the Compiler Concepts playlist](https://www.youtube.com/playlist?list=PLFaQbwyMu8WM). All parts: [posts tagged compiler-concepts](/tags/compiler-concepts/).
{: .prompt-info }

{% include embed/youtube.html id='HtMsGJgQ5lg' %}

When a compiler turns a program into the next level down, a step called a **lowering**, the step is supposed to keep the program's meaning. ML engineers rarely look at these steps, but we depend on them every time a framework hands a graph to XLA, every time an operator lowering or a kernel we wrote stands in for a framework op, and, more and more, every time an agent writes such a lowering for us. A wrong step often does not crash; it silently returns a wrong value for some inputs. This post asks how anyone can know such a step is right, and follows one small example the whole way: an integer divide.

Here is one line of JAX, an integer divide on four pairs of 32-bit numbers, run on the CPU with jax 0.10.2. The script prints the program JAX hands to its compiler, then the result:

```python
x = jnp.array([7, -7, -2147483648, 6], dtype=jnp.int32)
y = jnp.array([0, 0, -1, -2], dtype=jnp.int32)
print(jax.jit(lax.div).lower(x, y).as_text())
print("x =", x.tolist(), " y =", y.tolist(),
      " lax.div(x, y) =", jax.jit(lax.div)(x, y).tolist())
```

```text
    %0 = stablehlo.divide %arg0, %arg1 : tensor<4xi32>
...
x = [7, -7, -2147483648, 6]  y = [0, 0, -1, -2]
lax.div(x, y) = [-1, -1, -2147483648, -3]
```

_The printed module is cut to its one op, and the last print statement and the result line are re-wrapped to fit this page._

**StableHLO** is the tensor-level form JAX hands to its compiler, and `stablehlo.divide` is its elementwise divide. Six divided by minus two is minus three, as expected. But seven divided by zero gives minus one, and the most negative 32-bit integer, -2^31 = -2147483648, divided by minus one gives itself back. Who chose those answers, and is a compiler even allowed to choose?

The rest of the post answers that in five steps:

1. A public lowering rule, in one of StableHLO's own compiler passes, turns this one divide into nine guarded ops.
2. The guard exists because the two levels promise different things, and that difference is what "correct" means for a rewrite: the result may be more defined than the source, never less.
3. Trust in a rule comes in three strengths: test it, check each compilation, or prove it.
4. Lean, a programming language that also checks proofs, can both perform a lowering and prove things about it; we prove two properties of our copy of the divide guard.
5. Every proof leaves something outside it, and it helps to know exactly what.

The video spends longer on the published tools that test, check and prove real compilers, and adds a Lean model of one LLVM rule; here I keep to the divide and leave those to the video.

## What a lowering rule is

A compiler lowers a program in steps, from ops on whole tensors down to machine instructions. Each step rewrites the program into a level with fewer concepts and more explicit detail, and many steps are made of **rewrite rules**: a pattern to find and the replacement to put in its place.

The typical rule in an ML compiler turns one op on whole tensors into a loop-shaped op whose body handles one element. In MLIR, the compiler framework StableHLO is built on, that loop-shaped op is `linalg.generic` from the **Linalg dialect** (a dialect is a named set of ops and types that anyone can add to MLIR). A StableHLO add on four floats becomes a `linalg.generic` whose body is a single `arith.addf`. [Part 2](/2026/12/compiler-concepts-2-how-lowering-works/) walks through that rule and follows one add all the way to machine code. For this post the one idea we need is that a rule replaces an op at one level with ops at the next level down, and the two levels each have their own definition of what their ops mean.

## The divide, lowered

The integer divide gets the same treatment from the same pass, `stablehlo-legalize-to-linalg`, with one difference: its body is not a single divide. We ran the pass ourselves, from the StableHLO Python wheel at commit `cd46a3f`, on a StableHLO divide of two `tensor<4xi32>`. This is the body of the `linalg.generic` it emits:

```mlir
%1 = linalg.generic {... iterator_types = ["parallel"]} ... {
^bb0(%in: i32, %in_0: i32, %out: i32):
  %2 = arith.cmpi eq, %in_0, %c0_i32 : i32
  %3 = arith.cmpi eq, %in, %c-2147483648_i32_1 : i32
  %4 = arith.cmpi eq, %in_0, %c-1_i32_2 : i32
  %5 = arith.andi %3, %4 : i1
  %6 = arith.ori %2, %5 : i1
  %7 = arith.select %6, %c1_i32, %in_0 : i32
  %8 = arith.divsi %in, %7 : i32
  %9 = arith.select %5, %c-2147483648_i32, %8 : i32
  %10 = arith.select %2, %c-1_i32, %9 : i32
  linalg.yield %10 : i32
```

_Shortened: the `linalg.generic` line is cut, and the `arith.constant` lines that define -1, -2^31, 0 and 1 are left out._

`%in` is this element of x and `%in_0` this element of y. Nine ops instead of one. Three compares ask whether y is zero, whether x is the most negative integer, and whether y is minus one. Two logic ops combine them: the divisor is unsafe if y is zero, or if x is the most negative integer and y is minus one. `arith.select c, a, b` is Python's `a if c else b`, and the first select replaces an unsafe divisor with one, so the signed divide `arith.divsi` never sees a bad pair. Two more selects patch the answer: the most negative integer for the overflow case, minus one where y was zero. The same chain in Python, written by us to read alongside the ops:

```python
def lowered_div(x, y):
    bad = y == 0 or (x == INT_MIN and y == -1)
    q = divsi(x, 1 if bad else y)
    q = INT_MIN if (x == INT_MIN and y == -1) else q
    return -1 if y == 0 else q
```

Trace seven divided by zero. The divisor becomes one, seven over one is seven, and the last select returns minus one.

![Left, the nine guard ops after stablehlo-legalize-to-linalg, constants dimmed. Right, the same ops as a dataflow traced with x = 7, y = 0: y == 0 is true, so the unsafe divisor becomes the safe divisor 1, q = 7 / 1 = 7, INT_MIN if overflow leaves 7, and -1 if y == 0 gives -1. Below, 7 / 0 = -1, chosen by the last select.](/assets/images/compiler-concepts-3-lowerings-you-can-trust/divide-guard.png)

The guard is built by a helper called `makeSafeIntDiv` in the pass's source, and the two constants sit under two comments that state the choice outright:

```cpp
  // X / 0 == -1
  // INT_SMIN /s -1 = INT_SMIN
```

JAX's compiler on the CPU, XLA:CPU, takes its own route and returns the same four answers, as the JAX output above shows.

## Why the guard has to exist

Why nine ops instead of one? Because the two levels promise different things for the same two inputs.

The target of the rule is MLIR's `arith` dialect, and its documentation for `arith.divsi` says (spelling as in the source):

> Divison by zero, or signed division overflow (minimum value divided by -1) is undefined behavior.

**Undefined behavior** means nothing at all is promised: not a wrong value, but no promise about what the program does. The second case exists because the true answer, 2^31, does not fit in 32 bits, whose largest signed value is 2^31 - 1.

The source of the rule is StableHLO, and its spec says something weaker about the same inputs:

> If `rhs` is zero, or, for signed integer types, `lhs` is the minimum representable value and `rhs` is `-1`, the corresponding element of `result` is an implementation-defined value of the element type of `result`.

An **implementation-defined value** is some value of the right type, the implementation's choice. XLA's operation semantics say the same: integer division overflow "produces an implementation defined value".

So the lowering may pick any value for those inputs, but it must not bring in undefined behavior. It picks minus one and the most negative integer, and it guards the divide. That also explains the order of the ops. Computing the dangerous divide first and choosing the right answer afterwards would be too late: the undefined divide would already have happened, and nothing after it is promised. The divisor has to be made safe before the divide runs.

We also lowered the divide the rest of the way with a sequence of upstream MLIR passes (the sequence is ours), JIT-compiled it with MLIR's execution engine and ran it on the same inputs. It returns the same list as XLA:CPU:

```text
x = [7, -7, -2147483648, 6]  y = [0, 0, -1, -2]
div(x, y) = [-1, -1, -2147483648, -3]
```

_Output of our pipeline's run, re-wrapped to two lines._

![Two columns over a StableHLO (source) to arith (target) ladder. For 7 / 0 the source allows any value, the target gives -1: allowed, pick one value. For 6 / -2 the source gives -3 and a target cell marked undefined: not allowed. Caption: the target may be more defined than the source, never less.](/assets/images/compiler-concepts-3-lowerings-you-can-trust/pick-a-value.png)

## When a rewrite is correct: more defined, never less

The divide shows an asymmetry. Picking one value where the source allowed any is fine; bringing in undefined behavior where the source had a value is not. A smaller rule from LLVM, a widely used compiler framework, makes that precise. Running LLVM 18's `instcombine` pass on a 32-bit multiply by two gives a shift:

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

Shifting a binary number one place left doubles it. But LLVM's shift has a condition. The reference manual says `shl` computes `op1 * 2^op2 mod 2^n` for an n-bit value, and "If op2 is (statically or dynamically) equal to or larger than the number of bits in op1, this instruction returns a poison value." **Poison**, in the manual's words, "is a result of an erroneous operation". The manual adds that it is correct to replace a poison value with any value of its type.

With poison in the picture, the rule for a correct rewrite is: wherever the source gives a value, the target gives the same value; where the source is poison, the target may give anything. The target may be more defined than the source, never less. The formal name is **refinement**, and the checker Alive2 states it as "a target function displays a subset of the behaviors of a source function. Refinement allows a transformation to remove non-determinism, but not to add it."

At 8 bits the multiply rule holds. Now take a one-bit number. Two wraps to zero in one bit, so `x * 2` is always zero, a defined value. But shifting a one-bit number by one is shifting by the full width, which is poison. The target is less defined than the source, so at width one the rule is wrong. LLVM never applies it there; it folds the multiply to false instead:

```llvm
define i1 @times2_i1_literal(i1 %x) {
  %r = mul i1 %x, 2
  ret i1 %r
}
```

```llvm
define i1 @times2_i1_literal(i1 %x) {
  ret i1 false
}
```

![A rewrite rule in LLVM, mul x, 2 -> shl x, 1, with a chip 8 bits: holds. For a one-bit number, 2 is binary 10, its low bit is 0, so mul x, 2 is always 0; shl x, 1 shifts by the full width and gives poison. Two rows of cells for x = 0 and x = 1: the multiply gives 0 and 0, the shift gives poison and poison.](/assets/images/compiler-concepts-3-lowerings-you-can-trust/one-bit.png)

## Three strengths of evidence: test, check, prove

Knowing what correct means does not tell us how to gain confidence that a rule is correct. There are three strengths of evidence, and real compilers use all three.

The weakest is to **test**: run selected inputs through both sides and compare. Our four pairs agree, which is a test. At scale, testing finds real bugs. Csmith, a tool that feeds compilers random valid C programs and compares their outputs, reported more than 325 previously unknown bugs, and in the authors' words "Every compiler we tested was found to crash and also to silently generate wrong code when presented with valid input." But a test covers only the inputs it runs.

Stronger is to **check each run**, which is called translation validation: instead of trusting the compiler, check one particular compilation, this input program and this output, against its source. Alive2 does this for LLVM. Run over LLVM's own unit tests, it found 47 new bugs. It is bounded, unrolling loops only up to some bound, so it can miss bugs, but it is designed to avoid false alarms.

Strongest is to **prove**: state a property and prove it for every input, in a model of the program. For single rules, Alive proves LLVM peephole rules correct once per rule; of the 334 rules its authors translated, 8 were wrong. For a whole compiler there is CompCert, a C compiler with a machine-checked proof that if compilation succeeds, the assembly's behavior "improves on one of the allowed observable behaviors" of the C program, which is the same direction as more defined, never less. Even so, the CompCert manual says about 10% of it, "including elaboration, presimplifications, assembling and linking", is not verified, and testing still covers those parts.

![Three columns. 1 TESTED: divide, 4 pairs agree; Csmith found wrong code in every compiler it tested; covers only the inputs it runs. 2 CHECKED EACH RUN: Alive2 checks LLVM over LLVM's own tests; bounded, may miss bugs, avoids false alarms. 3 PROVED, strongest: our divide, a proof about a model of the guard, in Lean, with the guard's dataflow.](/assets/images/compiler-concepts-3-lowerings-you-can-trust/test-check-prove.png)

## Lean: a language that can lower and prove

To prove something about our divide we need a tool in which a lowering can be written down and a claim about it checked. **Lean** is a programming language in which you can also state theorems about programs and have them checked by the machine. It is compiled, through C, and the Lean 4 paper describes it as "an efficient functional programming language". Its memory is reference counted, so data that nothing else holds can be updated in place, and the paper's own example of where that matters is "a compiler applies optimizations by transforming abstract syntax trees". A lowering written in Lean is therefore a program you can run and also a function you can prove things about.

Here is a tiny one. The source is arithmetic expressions; the target is a stack machine with four instructions. `inductive` declares a type by listing its cases, and in `compile` each line after a vertical bar is one case, with `=>` read as "becomes" and `++` joining two lists:

```lean
inductive Expr where
  | lit : Int → Expr
  | var : String → Expr
  | add : Expr → Expr → Expr
  | mul : Expr → Expr → Expr

inductive Instr where
  | push : Int → Instr
  | load : String → Instr
  | add | mul
  deriving Repr

def compile : Expr → List Instr
  | .lit n => [.push n]
  | .var x => [.load x]
  | .add a b => compile a ++ compile b ++ [.add]
  | .mul a b => compile a ++ compile b ++ [.mul]
```

_Excerpt of our demo: the evaluator `Expr.eval` and the stack machine `run` are defined in the same file and left out here._

A literal becomes a push, a variable becomes a load, and a sum becomes the code for the left side, then the code for the right side, then `add`, which pops two numbers and pushes their sum. Compiling `(x + 2) * y` and running it with x = 3 and y = 4, Lean prints the program, the final stack and the directly evaluated value:

```text
[Instr.load "x", Instr.push 2, Instr.add, Instr.load "y", Instr.mul]
[20]
20
```

One example agrees. The theorem says every example agrees: for every assignment of values to variables `env` and every expression `e`, running the compiled code from the empty stack leaves exactly one number, the value of `e`:

```lean
theorem compile_correct (env) (e : Expr) :
    run env (compile e) [] = [e.eval env] := by
  simpa [run] using run_compile env e [] []
```

_Re-wrapped to fit; in the file the statement is on one line._

Lean checks the proof and reports what it rests on: `'compile_correct' depends on axioms: [propext]`, one of Lean's standard axioms. A direct proof by induction fails, because the hypotheses speak of the empty stack and the goal needs a non-empty one, so the proof goes through a stronger lemma, `run_compile`, about any stack, and the theorem follows from it.

The same function also runs as a real program. Compiled to native code with Lean 4.36.0 and `leanc -O3`, it lowers a balanced expression of 1,048,575 nodes in 86.8 to 103.0 ms across our three runs, single-threaded, on one shared AMD EPYC 9B14 host. That shows it is practical for this workload and nothing more; we measured no other tool, so there is no comparison.

## Proving the divide guard

Now the divide. For claims about fixed-width bit patterns, Lean has a push-button method, `bv_decide`. In its documentation's words it closes a goal "by obtaining a proof from an external SAT solver and verifying it inside Lean": it turns the claim into one large true-or-false puzzle, lets a solver answer (CaDiCaL, which ships with the Lean toolchain), and checks the solver's certificate in Lean.

We copied the nine guard ops into Lean, select by select, and wrote the convention down as a separate function. `BitVec 32` is a 32-bit pattern, `0#32` is zero as a 32-bit value, and `x.sdiv y` is signed division:

```lean
-- The convention the StableHLO lowering picks.
def srcDiv (x y : BitVec 32) : BitVec 32 :=
  if y = 0#32 then -1#32
  else if x = BitVec.intMin 32 ∧ y = -1#32 then BitVec.intMin 32
  else x.sdiv y
-- When arith.divsi is undefined behavior.
def divsiUB (x y : BitVec 32) : Prop :=
  y = 0#32 ∨ (x = BitVec.intMin 32 ∧ y = -1#32)
-- The lowered code, select by select.
def safeRhs (x y : BitVec 32) : BitVec 32 :=
  if y = 0#32 ∨ (x = BitVec.intMin 32 ∧ y = -1#32) then 1#32 else y
def lowered (x y : BitVec 32) : BitVec 32 :=
  let q := x.sdiv (safeRhs x y)
  let q := if x = BitVec.intMin 32 ∧ y = -1#32 then BitVec.intMin 32 else q
  if y = 0#32 then -1#32 else q

theorem lowered_no_ub (x y : BitVec 32) : ¬ divsiUB x (safeRhs x y) := by
  unfold divsiUB safeRhs; bv_decide
theorem lowered_correct (x y : BitVec 32) : lowered x y = srcDiv x y := by
  unfold lowered srcDiv safeRhs; bv_decide
```

_Excerpt of our demo, comments shortened and `divsiUB` re-wrapped to fit._

The first theorem says the guarded divisor never hits the undefined cases of `arith.divsi`. The second says our copy gives exactly what the convention says, for all 2^32 x 2^32 = 2^64 input pairs. Lean accepts both.

When a claim is false, Lean says so. Here is the same guard with one mistake, returning zero instead of minus one when y is zero (`if y = 0#32 then 0#32 else q`). `bv_decide` fails and prints a counterexample:

```text
d08b_bv_decide_counterexamples.lean:22:30: error: The prover found
a counterexample, consider the following assignment:
y = 0#32
x = 0#32
```

_Re-wrapped: the error is one line in Lean's output._

Neither theorem is about the real C++ pass. Both are about our copy of what it emits, and that the copy matches the pass is trusted, not proved.

![Left, the two theorems lowered_no_ub and lowered_correct, and a box for the C++ pass, StableHLO cd46a3f: not proved, trusted, emits the nine ops, with the chip TRUSTED: the copy must match what the pass emits. Right of a dashed line, the nine-op dataflow of our copy with two badges, PROVED (MODEL): the divisor is safe, and PROVED (MODEL): agrees with the convention, all 2^64 pairs.](/assets/images/compiler-concepts-3-lowerings-you-can-trust/guard-proof.png)

## What the proof leaves outside

A proof says a rewrite is allowed; it does not say the rewrite is faster. A proved rewrite can still be slower, so speed is modelled or measured, which is the subject of [Part 4](/2026/12/compiler-concepts-4-who-decides-whats-fast/).

A proof also rests on its own foundations, and Lean will list them. Asking for the axioms behind our two theorems gives:

```text
'lowered_no_ub' depends on axioms: [propext, Classical.choice,
  Quot.sound, lowered_no_ub._native.bv_decide.ax_1_5]
'lowered_correct' depends on axioms: [propext, Classical.choice,
  Quot.sound]
```

_Re-wrapped to fit._

The first three are Lean's standard axioms. The fourth was generated for this one theorem. It asserts that a compiled check returned true, because checking the solver's answer ran as compiled code, and the `bv_decide` documentation says as much: "bv_decide trusts the correctness of the code generator and adds a axioms asserting its result." The agreement theorem needed no such axiom, because `bv_decide`'s rewriting step closed it before the solver was needed. So the safety property trusts Lean's code generator, a compiler that is trusted rather than proved.

Tools also talk to each other through text, so the printers and parsers between them are trusted too. In our pipeline, the newer MLIR inside the StableHLO wheel (LLVM 24.0.0git) prints LLVM IR that this machine's LLVM 18 rejects:

```text
opt: d05/add.level6.ll:13:31: error: expected type
  %8 = getelementptr inbounds nuw [4 x i8], ptr %0, i64 %5
                              ^
```

_The tool path is cut to `opt`._

Here the mismatch fails loudly. When the text does parse, we trust that both sides read it the same way.

![Our Lean copy of the divide guard with its two PROVED (MODEL) badges, resting on a dashed box, outside the proof: still trusted, holding Lean's code generator (a compiler: trusted, not proved), and a second box, the toolchain around it, holding the printer and parser. Below, MLIR (LLVM 24.0.0git) prints add.level6.ll, and LLVM 18.1.8's opt stops at nuw with error: expected type.](/assets/images/compiler-concepts-3-lowerings-you-can-trust/outside-the-proof.png)

## What we know about the divide

Putting it together for our one divide. Tested: four input pairs give the convention's answers, both through XLA:CPU and through the lowered code we compiled and ran. Proved, in Lean, about our copy of the guard: the divisor is always safe, and the answers match the convention for every one of the 2^64 input pairs. Trusted: that our copy matches what the C++ pass emits, Lean's code generator, and the tools and text formats around them.

The division of labor follows from that. Cost models and measurement choose among correct rewrites, since a proof never says which one is faster. Compiler frameworks such as MLIR and LLVM lower at scale, with C++ rules that are tested and trusted rather than proved. Lean can lower too, as a real compiled program, and it can prove our model of a rule. A lowering is a set of rules that rewrite one level into the next, each correct only if it never makes a defined result less defined, and the trust we place in each one is worth stating as precisely as the rule itself.

## Sources

- StableHLO at [`cd46a3f`](https://github.com/openxla/stablehlo/tree/cd46a3f955b4fd6559254d827714026005c62899): the [spec, `divide`](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/docs/spec.md#divide); [`MapStablehloToScalarOp.h`](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/MapStablehloToScalarOp.h#L1023-L1088) (`makeSafeIntDiv`, lines 1023-1088); [`StablehloToLinalgPointwise.cpp`](https://github.com/openxla/stablehlo/blob/cd46a3f955b4fd6559254d827714026005c62899/stablehlo/conversions/linalg/transforms/StablehloToLinalgPointwise.cpp#L224-L254) (the elementwise rule)
- MLIR `arith` dialect, [`ArithOps.td`](https://github.com/llvm/llvm-project/blob/746f15b85750a8d75912dfd4c88d481cc9d5c6ad/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td#L649-L652) (`divsi`, lines 649-652); MLIR LangRef, [dialects](https://github.com/llvm/llvm-project/blob/llvmorg-18.1.8/mlir/docs/LangRef.md#dialects)
- XLA [operation semantics](https://github.com/openxla/xla/blob/5a9e73cbd92530cac2ac36f4736a774b2412afe2/docs/operation_semantics.md) at `5a9e73cb`
- LLVM 18.1.8 LangRef: [poison values](https://releases.llvm.org/18.1.8/docs/LangRef.html#poison-values), [`shl`](https://releases.llvm.org/18.1.8/docs/LangRef.html#shl-instruction)
- Csmith: "Finding and Understanding Bugs in C Compilers", PLDI 2011, [doi:10.1145/1993498.1993532](https://doi.org/10.1145/1993498.1993532)
- Alive: "Provably Correct Peephole Optimizations with Alive", PLDI 2015, [doi:10.1145/2737924.2737965](https://doi.org/10.1145/2737924.2737965)
- Alive2: "Alive2: Bounded Translation Validation for LLVM", PLDI 2021, [doi:10.1145/3453483.3454030](https://doi.org/10.1145/3453483.3454030)
- CompCert: [`Compiler.v`](https://github.com/AbsInt/CompCert/blob/14d616046360a0b2611ebdfc2f98368af402e1f7/driver/Compiler.v#L446-L449) (the top theorem, lines 446-449) and the [user's manual](https://compcert.org/man/manual.pdf), version 3.18
- Lean 4: "The Lean 4 Theorem Prover and Programming Language", CADE 2021, [doi:10.1007/978-3-030-79876-5_37](https://doi.org/10.1007/978-3-030-79876-5_37); Lean v4.36.0 source, [`Init/Tactics.lean`](https://github.com/leanprover/lean4/blob/v4.36.0/src/Init/Tactics.lean) (the `bv_decide` docstring) and [`Lean/Meta/Native.lean`](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Meta/Native.lean); the `bv_decide` paper, "Interactive Bitvector Reasoning using Verified Bit-Blasting", [doi:10.1145/3763167](https://doi.org/10.1145/3763167)

The JAX run, the StableHLO pass output, the compiled-and-run divide, the LLVM `instcombine` output, every Lean output and the timing above come from running our demos on one machine's CPU, with jax 0.10.2, the StableHLO wheel at `cd46a3f` (its MLIR is LLVM 24.0.0git), LLVM 18.1.8 and Lean 4.36.0. The Python version of the guard and the Lean copy of it are ours; the Lean stack compiler is our version of the classic first example of a verified compiler.

_The opinions expressed here are solely my own and do not express the views or opinions of my employer._

<!-- The front-matter image is kept for the home-page card and link previews; hide it on the post page. -->
<style>
  article header .preview-img, article header .preview-img + figcaption { display: none; }
</style>
