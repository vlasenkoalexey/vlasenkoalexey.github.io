---
date: 2026-12-21
url: https://www.linkedin.com/feed/update/urn:li:activity:7540850828476329984/
title: "Compiler Concepts for ML Engineers (video series)"
video_url: https://www.youtube.com/playlist?list=PLFaQbwyMu8WM
post_url: https://vlasenkoalexey.github.io/tags/compiler-concepts/
image:
---

I work with XLA every day, and I wanted to get deeper in my understanding of how the compiler actually works: what it decides about my code, and why.

Most compiler material I found is written for compiler engineers and goes deep into LLVM internals. I wanted something closer to the questions ML engineers run into, so I started making my own.

It is a four-part series: what LLVM decides on its own, how one tensor op is lowered down to machine code, how to trust that a lowering is correct, and who decides what is fast (fusion, cost models, autotuning).

It does not aim to go deep into LLVM. The goal is to build an intuition for how a compiler works, for the use cases ML engineers care about.

Videos: https://www.youtube.com/playlist?list=PLFaQbwyMu8WM
Written version, with code: https://vlasenkoalexey.github.io/tags/compiler-concepts/
