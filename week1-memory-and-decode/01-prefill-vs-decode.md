# Prefill vs decode

## In two sentences
Prefill is when you pass in a prompt and that prompt goes through entire model's weights and stores the initial kv cache.
Decode is when the model predicts the second token (first is from prefill itself) and then feeds that new generated token back again to generate the next one. 

Prefill is compute bound because the entire prompt has to be computed with the entire model's weight parallely. 
Decode is memory bound because we read the entire model's weight just to generate a new single token while rest of the gpu sits idle.

## My worked number
The question was basicaly same as 02-roofline one, so i will just answre the other 3 questions below: 

1. Why does an FP16 matmul's intensity come out to about M, the token count, when M is much smaller than K and N?
    - Already answered this same question in 02-roofline

2. Why does batching 64 decode sequences raise MLP intensity but leave decode attention intensity unchanged?
    -  Decode at batch 1 is memory bound. In the MLP, all 64 sequences use the same weights, so I read them once and do 64 times the work, and intensity rises almost 64 times. In attention, each sequence has its own KV cache, so FLOPs and bytes both grow 64 times and the ratio stays the same.

## With 4-bit weights, does the compute-bound crossover batch size go up or down, and by about how much?

**It goes down, by about 4x (3.88x with group scales).**

The crossover is the batch size B where intensity equals the ridge point (peak FLOPS / bandwidth).

Each weight does one multiply and one add per batch row, so 2B FLOPs per weight. Ignoring activation bytes:

| Weights | Bytes per weight | Intensity (FLOP/byte) |
|---|---|---|
| FP16 | 2 | 2B / 2 = 1 x B |
| 4-bit | 0.5 + 2/128 = 0.5156 | 2B / 0.5156 = 3.88 x B |

**Example with a ridge of 40 FLOP/byte (made-up number):**

- FP16: B = 40
- 4-bit: B = 40 / 3.88 = about 10

**Why:** the FLOPs stay the same, but there are about 4x fewer weight bytes to read. The weights arrive faster, so compute becomes the bottleneck at a smaller batch.

**Why 3.88x and not 4x:** each group of 128 weights also stores one FP16 scale (2 bytes).

**What it means:** the W4A16 gain fades as the batch grows. Past the crossover, compute is the limit, so reading fewer bytes no longer helps. The weights are still converted to FP16 before the multiply, so the math itself does not get cheaper.


## Interview question

Explain why decode is memory-bound and prefill is compute-bound, and estimate the batch size at which a Llama-3-8B FFN matmul becomes compute-bound on an H100 SXM.

- A kernel is memory bound when its intensity (FLOPs per byte) is below the GPU's ridge point, about 295 on an H100 SXM, and for an FP16 matmul the intensity is roughly M, the number of tokens that share one read of the weights. Decode adds one token per user per step, so at batch 1 the intensity is about 1 and it is memory bound, while prefill sends the whole prompt through at once, so a 1000-token prompt is at about 760 and is compute bound. The FFN crosses over at roughly 300 tokens per step (about 300 users in decode), but decode attention stays memory bound at any batch size because each user reads their own KV cache.

## What I got wrong

- **Called decode compute bound.** At batch 1 it is memory bound: about 1 FLOP per byte.
- **Compared sequences instead of tokens.** One user means M = 1 in decode, but M = prompt length in prefill.
- **Said 64 sequences read the weights 64 times.** The weights are shared and read once per step, so batching raises intensity. Only the KV cache is read per user.
- **Slipped on units.** 0.117 TFLOP / 117.4 MB is about 1000 FLOP per byte, not 1 (T is 10^12, M is 10^6). Quick check: FP16 intensity should be close to M.
- **Treated prefill as always compute bound.** A one-token prompt has the same intensity as decode at batch 1. Prefill is compute bound only because M is usually large.

## Open questions

- What happens to the 300-token crossover with 4-bit weights, and why?
- At what batch size does my W4A16 layer become compute bound on my 5080 (FP16 peak with FP32 accumulate: 86.8 TFLOPS, ridge about 111)?
- Batching does not raise decode attention's intensity. What change to the KV cache would?