# KV Cache Sizing Math

A llm decode write text one token at a time. A token is a chunk of text and in order to produce the next token, every layer's attention looks back to all earlier tokens. it does this by looking at kv vectors. And these vectors never change once they are computed, so engines keep on storing them instead of recomputing them. The store is termed as kv cache . 


1. What gets stored
    - Each layer projects every tokens k and v vector. for each token, each layer must keep one K and one V.

2. Heads and head dimension
    - The head dimension is length of each head's vector, 128 for llama3-8B. 
    - In GQA, we know that several query heads share one KV head. Llama3-8B has 32 Q heads and only 8 KV heads, so each KV head serves 4 Q heads, and only 8 KV heads take up cache space

3. Formula 
    - Bytes per token = 2 x layers x KV heads x head dim x bytes per value. (the 2 is k and v)

4. Units
    - I am just writing this again to remember this ehhehehe
    - A byte is 8 bits. A KiB is 1024 bytes, a MiB is 1024 KiB and a GiB is 1024 MiB. A GB is 10^9 bytes, so 1 GiB is about 1.074 GB. Bandwidth (GB/s) is quoted in decimal units, while allocators usually report binary ones

5. Total cache and memory limit
    - Totak KV bytes = bytes per token x sum of current lengths over all active seqs. 
    - if every sequence has the same length, that is bytes per token x batch x context. 
    - our budget is gpu mem minus weights, minus activations and temp workspace, minus the cuda context. 
    - doubling the batch or the context costs exactly the same

6. Paging and Fragmentation
    - PagedAttention (already covered this in my inference engine repo)

7. Why size also meanss speed
    - In decode (generating one token per step), every step reads each sequence's entire KV cache from memory. Decode attention is therefore limited by memory bandwidth, and KV bytes divided by bandwidth gives a lower bound on attention time per step. A smaller cache lets you fit more requests and also makes each step faster.

## worked example

## Given ( i got this question and it's numbers from cladue but calc is my own :-) ) 

- GPU: 24 GB card
- Free after loading weights (`mem_get_info`): 8.5 GiB
- Peak activations + workspace: 1.5 GiB
- Model: 32 layers, 8 KV heads, head dim 128
- KV dtype: INT8
- Block size: 16 tokens
- Scales: one fp32 scale per block, per layer, per KV head, separate for K and V
- Request length: 4,096 tokens

## Questions

1. What is the memory budget for the KV cache, in GiB?
    - free space left minus activations and workspace : 8.5 - 1.5 = 7 GiB left for KV cache

2. How many KV bytes per token, without scales?

    - values per token = 2 x 8 x 128 = 2048 values.
    - int8 vals so 2048 x 1 = 2048 bytes
    - bytes per token = 2048 x 32 layers = 65536 = 64 KiB

3. How many scale bytes per token?
    - 2 x 8 x 32 x 4 bytes / 16 block size = 2048 / 16 = 128 bytes

4. Max concurrent requests, ignoring scales?
    - one request = 4096 x 65 kib = 256 MiB
    - 7 GiB = 7168 mb / 256 = 28 requests

5. Max concurrent requests, including scales?
    - Scales add 4096 x 128 bytes = 0.5 Mib, therefore one request now will be 256.0 MiB
    - 7168 / 256.5 = 27.94 = 27 requests
    - Scales add only 0.2%

6. Max concurrent requests with an fp16 KV cache (no scales)?
    - One request is 512 MiB. so 7164 / 512 = 14 requests

## Interview question 

### Q: We serve Llama-3-8B in BF16 on a single 80 GB GPU. Estimate how many concurrent 8K-context requests fit, and tell me what you would change to double that number.

- weights = billions of params x bytes per value = 8 x 2 = 16 GB
- KV per token = 2 (K and V) x 8 KV heads x 128 head dim x 2 bytes x 32 layers = 128 KiB
- KV per request = 128 KiB x 8K tokens = 1 GiB
- requests = (GPU - weights - reserve) / KV per request

## Perfect answer
The weights take 16 GB: 8 billion params at 2 bytes each. I'll reserve
about 4 GB for activations and workspace, which leaves about 60 GB for
the KV cache.

Llama-3-8B has 8 KV heads because of GQA, so KV is about 4 KB per token
per layer, or 128 KB per token across 32 layers. At 8K tokens that's
about 1 GB per request, so about 60 requests fit.

To double it, I'd quantize the KV cache to INT8. Each request drops to
about 0.5 GB, so 60 goes to about 120. The scales add well under 1% if
there's one per block.

The risk is quality. I'd compare BF16 and INT8 KV on perplexity and on
long-context tasks, since that's where the model leans on the cache most.

## What I said
KV is 2 x 8 x 128, about 2000 values, so about 4000 bytes per token per
layer and 128 KB per token. At 8K context that's about 1 GB per request.
Weights are 16 GB, which leaves 64 GB. Reserving 3 to 4 GB for
activations and workspace leaves 60 GB. INT8 KV halves each request to
about 500 MB, so about 120 users fit. The problem with INT8 is that we
might have to see the precision, and the biggest part is carrying the
scales in FP32.

## What I got wrong
- First try: removed only 10 GB for weights and workspace together. The
  weights alone are 16 GB.
- Second try: doubled the count by cutting context to 4K. That changes
  the requirement instead of meeting it.
- Second try: forgot the reserve for activations and workspace.
- Never said "60 goes to 120" together.
- Called the scales the biggest problem. The real risk is quality.
- Said "see the precision" without naming a check.

## Follow-up: Say INT8 KV hurts quality too much and you have to stay in BF16. How else could you get close to double?

## Perfect answer
I'd stop reserving the full 8K for every request. With a paged KV cache,
each request only holds blocks for the tokens it has used. If requests
average 4K tokens, about 120 fit instead of 60, still in BF16 and still
with an 8K limit. I built a paged KV cache like this in my own
inference engine.

The risk is that many requests grow at once and the blocks run out. Then
the scheduler has to preempt a request and recompute or swap its KV.

Two more options:
1. Prefix caching. If requests share a system prompt, store its KV once.
2. If every request really fills 8K, paging doesn't help and I need more
   memory. A second 80 GB GPU with the model split across both gives
   about 136 GB for KV (160 - 16 - 8), so about 136 requests.

Quantizing the weights to 4-bit helps less: it frees about 12 GB, so 60
goes to about 72.

## What I said
Reduce the request length from 8K to 4K. If that can't change, change
the architecture and use 4 KV heads instead of 8.

## What I got wrong
- Cutting context to 4K changes the requirement again.
- 4 KV heads does halve the cache, but the head count is fixed by
  training, so it means retraining the model.
- Missed paging, which I already built in my own engine.