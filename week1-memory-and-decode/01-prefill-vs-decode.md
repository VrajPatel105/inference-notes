# Prefill vs decode
Date:12/16/2026 (there has been some changes. this  topic will be done after 2 days again. Before this i will cover roofline tmrw (12/17) then i will again continue this)

## In two sentences
Prefill is when you pass in a prompt and that prompt goes through entire model's weights and stores the initial kv cache.
Decode is when the model predicts the second token (first is from prefill itself) and then feeds that new generated token back again to generate the next one. 

Prefill is compute bound because the entire prompt has to be computed with the entire model's weight parallely.
Decode is memory bound because we read the entire model's weight just to generate a new single token while rest of the gpu sits idle.

## My worked number



## Why inference teams care

## My interview answer (3 sentences)

## What I got wrong

## Open questions