---
date: 2026-12-30
url: https://www.linkedin.com/feed/update/urn:li:activity:7544128144908345345/
title: "How Large Models Are Trained (video series)"
video_url: https://www.youtube.com/playlist?list=PLbCfs8LJxJ78
post_url: https://vlasenkoalexey.github.io/series/how-large-models-are-trained/
image:
---

When I first read the Scaling Book, I got curious: can you predict how long a training run takes with simple math, and does the answer match what the training papers say?

The math is the 6ND rule: about 6 operations per parameter per training token. Then you account for MFU (model FLOPs utilization), the share of the hardware's peak speed that goes into the model's math.

I also wanted to know how many published models follow the Chinchilla scaling law: train on about 20 tokens for every parameter. AI did the research, I turned it into a new video series, and the first two parts are out.

The results were quite surprising:
Part 1 - Scaling laws: does anyone still train by the rule?
Part 2 - The 6ND rule: why did 27 days of math take 78?

It is for ML engineers who know these rules of thumb and want to see how they hold up.

Videos: https://www.youtube.com/playlist?list=PLbCfs8LJxJ78
Written version, with code: https://vlasenkoalexey.github.io/series/how-large-models-are-trained/
