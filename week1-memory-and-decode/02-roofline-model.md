# Roofline model and Ridge point 


We know that kernel is a function which basically does arithmetic and moves bytes btwn gpu main mem and chip.

The roofline model is a graph where x axis is the AI (arithmetic intensity - math done per byte). and the y axis is achieved math speed.

The limit forms a slanted line that rises with ai and flat ceiling at peak compute.

the ridge point is the corner where the slanted part meets the flat part. 
- A kernel to the left of ridge is memory bound (making it faster means moving less bytes or moving them more efficiently)
- A kernel to the right of ridge is compute bound (making it faster means using the math units better).


![roofline image](../images/roofline.png)


The basic steps for that : 
1. Count the flops
    - since it's fma, it's 2 x M x N x K FLOP/s 
2. Count the traffic 
    - based on the var, if it's fp32, which takes 4 bytes or int 4 whch is 0.5 bytes or 4 bits. 
    - Bandwidth is bytes per second. 1 gb/s is 10^9 bytes per second. 
    - On my rtx 5080, the measured bandwidth is about 779 GB/s

3. Now find AI
    - AI = FLOPs / Bytes moved.
    - for example, a gemv uses each weight once so it's intensity is low, whereas large gemm reuses each load many times, so it's intensity is high

4. Apply the roofline formula
    - Attainable FLOPs = min (peak compute, intensity x bandwidth)
    - the 'intensity x bandwidth' is basically slanted memory roof.
    - peak compute term is roof line. whichever is smaller is the celing.

5. finding ridge point
    - ridge point is the intenstiy where two roofs are equal. ridge = peak compute / bandwidth
    - for h100 SXM, dense fp16 tensor core peak is 989 TFLOPs and bandwidth is 3.35 tb/s. so the ridge is about 295 FLOP per byte.
    - a kernel below this GPU's ridge intensity is memory bound and above is compute bound.

6. use the respective roof for instruction
    - tensor core and cuda core have different roofs.

## example  using llama-3B decode on rtx 5080 (laptop)

(review notes/roofline.pdf for the calc. )

- lets take the gate projection that's used in swiglu. it's shape is 4096 x 14336

1. weight = 4096 x 14336 = 58720256
2. FLOPs = 2 x B x 58720256 = 117.4 million x B
3. FP16 : 58720256 x 2 = 117.4 mb and activation bytes are B x (4096 + 14336) x 2 = 36864 x B
4. FP16 at B = 1.. intensity = 117.4 M / 117.5 = about 1 FLOP per byte.
    - attainable = 1.0 x 779 gb/s = 0.78 TFLOP/s
    - 117.5 MB / 779 GB/s = 151 microseconds
5. 4 bit at B = 1, weights is 58.72 x 0.5 mb = 29.36 mb and scales take about (58.72 / 128) x 2 = 0.92 mb therefore total is 30.3 mb.
    - intensity = 117.4M / 30.3M = about 3.9 FLOP per byte. Minimum time = 30.3 MB / 779 GB/s = about 39 microseconds, which is about 3.9x faster.
6. 4-bit at B = 16: FLOPs = about 1.88 billion, and bytes = 30.3 MB + 0.59 MB = about 30.9 MB. 
    - Intensity = about 61 FLOP per byte. The memory roof is 61 x 779 GB/s = about 47 TFLOP/s, and the time is still about 40 microseconds.


## Questions that were asked to me : 

### 1. Roofline formula and what each term means

**Formula:** `attainable = min(peak compute, intensity × bandwidth)`

- **Peak compute** is the most FLOP/s the math units can do when data is already on chip.
- **Intensity × bandwidth** is the most FLOP/s that memory can supply at a given FLOP-per-byte ratio.

**Example (FP16):**

`attainable = min(134 TFLOP/s, intensity × 779 GB/s)`

- **134 TFLOP/s:** the FP16 compute ceiling, measured by testing on my machine (cuBLAS HGEMM). This is an achieved number, not a theoretical peak.
- **779 GB/s:** memory bandwidth for the RTX 5080 Laptop GPU.
- **Intensity:** total FLOPs divided by bytes moved, in FLOP/byte.

  `intensity = 2mnk / (bytes × (mk + kn + mn))`

  Here `bytes` is the size of one element (2 for FP16). The `mk + kn + mn` term covers reading A, reading B and writing C.

**Units:** GB/s × FLOP/byte gives GFLOP/s, so divide by 1000 to compare with TFLOP/s.


2. Why is an FP16 GEMV about 1 FLOP per byte no matter which GPU runs it?
    - when we calculate the intensity, it's bytes x mnk / bytes x (mk + kn + mn). 
    - here fp16 is 2 bytes. therefore, we get 2 mnk / 2 (mk + kn + mn) .. after canceling the 2, we get : mnk / (mk + kn + mn)
    - and when it's gemv, the b = 1, therefore (m = 1 (B is the batch). so we get nk / (k + kn + n)) and we finally get nk / k + n + kn ..
    - since kn  >>>> k + n (here for example, k = n = 4096), we ignore the k + n .. so we are left with nk / kn  =   1 flop per byte ratio
    - if we take b = 16, we get about 15.9 ratio which means that intensity is about B FLOP per byte for fp16... 
    - on connecting with roofline, we can see that this is about 15.9 and for h100 sxm the roofline is 295 flop per byte, which means at batch = 16, the kernel sis still memory bound cuz its less than the roofline.


3. Your kernel reaches 40% of peak FLOP/s at an intensity of 600 FLOP per byte on an H100 SXM. Which limit applies, and what would you look at next?
    - 600 FLOP/byte is above the H100's ridge of 295, so the kernel is compute bound. It only reaches 40% of peak, and memory bandwidth is only about 20% used, so DRAM isn't the problem. The math units aren't being kept busy with useful work. so next step would be ncu



# Q: Decode on Llama-3-8B is slow. Use the roofline to explain why. What would you change?

- for this, i had to know how to calculate tokens per second. 
- we get time per token = total bytes moved / how can you can move them.
- how fast can you move them = total bytes / speed (1tb/s) 
- example : for 6 gb model with 1tb/s, 
    - time per token = 6 gb / 1000 gb/s = 6ms
    - tokens per second = 1 / 0.006 = 166 tok/s

## Perfect answer
Decode is slow because it's memory bound. At batch 1 in FP16 it does
about 1 FLOP per byte, and an H100 needs about 295 to be compute bound.
Each token reads all 16 GB of weights, so at 3.35 TB/s that's at least
4.8 ms per token, or about 209 tokens/s at best. That uses only about
0.34% of peak compute.

I'd do three things:
1. Quantize to 4-bit. 16 GB becomes about 4 GB, so the best case drops
   from 4.8 ms to about 1.2 ms. This helps even a single user.
2. Batch. One read of the weights serves every user in the batch, so
   total throughput goes up, but each user's speed doesn't.
3. Speculative decoding. A small model guesses a few tokens and the big
   model checks them in one pass, so one weight read can give several.

I'd start with quantization. I wrote a 4-bit matrix-vector kernel in
CUDA that runs about 2.6x faster than cuBLAS FP16 on a 4096x4096 layer
on an RTX 5080 Laptop. Then I'd check in ncu what percent of memory
bandwidth the kernel actually reaches.

## What I said
Decode is slow because it's memory bound. At batch 1 in FP16 it does
about 1 FLOP per byte, and an H100 needs about 295 to be compute bound.
Each token reads about 16 GB of weights, and at 3.35 TB/s that's at
least about 4 ms, about 200 tokens/s at best, using only about 34% of
peak compute. I would do 4 things. First, quantize to INT4: 16 GB
becomes 4 GB, and 4.5 ms drops to about 1 to 2 ms. Second, batching: one
weight read serves 32 users, so intensity goes up to 32 FLOP per byte.
Total throughput goes up, but each user's speed doesn't. Third,
speculative decoding: a small model guesses a few tokens and the big
model checks them all in one pass. Last, I would ncu them.

## What I got wrong
- Said 34% of peak. It's 0.34% (1 / 295).
- Rounded loosely: it's 4.8 ms -> 1.2 ms, not 4.5 -> "1 to 2".
- Said "ncu them" with no purpose. Say what to check: % of bandwidth.
- Left out my own 4-bit kernel.
- Earlier tries: said "if it's memory bound" instead of committing, used
  the wrong units for the ridge, and brought up MoE (this model is dense).

# Follow-up: Why not push the batch to 300 and become compute bound?

## Perfect answer
The KV cache stops you. Weights are shared across users, but each user
has their own KV cache.
1. Capacity: Llama-3-8B needs about 128 KB of KV per token in FP16. At
   2K tokens that's about 0.27 GB per user, so 300 users need about
   80 GB. An 80 GB H100 has only about 64 GB left after the weights.
2. Bandwidth: every step also reads every user's KV cache, so bytes grow
   with the batch too. At 2K tokens, intensity levels off around 60 FLOP
   per byte, so no batch size reaches 295.
3. Latency: each step takes longer, so every user's tokens slow down.

So I'd raise the batch until I hit the memory or latency limit, and
shrink the KV cache (for example, INT8) to push that limit further.

## What I said
I didn't know. I guessed it was because each weight is read by each
different batch.

## What I got wrong
- It's the opposite: one weight read is shared by the whole batch.
  The KV cache is the part that isn't shared.