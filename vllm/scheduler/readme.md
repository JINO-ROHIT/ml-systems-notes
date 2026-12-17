### the scheduler

the scheduler in my opinion is the core of a serving engine. it decides which requests to process, how many tokens to process for each request in a given iteration, which requests to preempt and coordinates the allocation of kv cache blocks.

a good scheduling algorithm is the difference between a user waiting too long for a response and getting one almost immediately. the goal is to minimize time to first token (TTFT) and inter-token latency (ITL) while maximizing throughput.

reference - https://docs.vllm.ai/en/stable/configuration/engine_args/#observabilityconfig

> cool time to do a source code breakdown.

we first look at the main scheduler class script(/vllm/v1/core/sched/scheduler.py)


#### initialization

i see a bunch of important params already being used here.

1. max_num_running_reqs

this is the maximum number of sequences the model runner is configured to process in a single iteration.

say you have 1000 incoming requests and max_num_seqs = 256. at most 256 requests can be running concurrently rank. the remaining requests wait for their turn.

this parameter is also used to determine the size of per-request buffers and cuda graph capture sizes.

why cant we just set this to something ridiculously high like 10000?

every running request requires resources, for instance kv cache memory. as generation progresses, the kv cache of each request keeps growing.

say you have 40gb available for kv cache and each request eventually requires 1gb.

- 20 requests - you potentially underutilize the gpu.
- 40 requests - all requests can fit.
- 80 requests - eventually you run out of kv cache space, forcing preemptions and recomputation.

ideally you want to set it to a value to maximize concurrency without causing excessive memory pressure and preemptions.

2. max_num_active_reqs

this determines how many requests the scheduler actually allows into the RUNNING state.

now why do we need this if we already have max_num_running_reqs?

say we have -

max_num_running_reqs = 256
max_num_active_reqs = 64

the model runner has enough slots for 256 requests, but the scheduler only allows 64 requests to be active at a time.
by default, both values are equal.

just because we have enough memory to serve 256 requests concurrently, does that mean we should?

consider two hypothetical decode batches.

| Batch size | Time per iteration | Throughput |
|---|---:|---:|
| 32 | 10 ms | 3,200 tokens/s |
| 256 | 40 ms | 6,400 tokens/s |

we doubled our throughput, but each user now waits 4x longer between consecutive tokens.

this parameter lets us control that tradeoff without changing the underlying model runner capacity.

- too high - potentially higher inter-token latency (ITL).
- too low - lower throughput and longer waiting queues.

3. max_num_scheduled_tokens/max_num_batched_tokens

so far we've been looking at the number of requests. but each request can have a completely different number of tokens to process.

- max_num_batched_tokens - maximum number of tokens the model runner can process in a single iteration.
- max_num_scheduled_tokens - maximum number of tokens the scheduler can issue in a single iteration.

this is essentially the token budget shared across all requests.

now why do we need two different token limits?

consider speculative decoding, where additional tokens may be appended to the batch by the model. we might want to reserve some capacity for those tokens.

max_num_batched_tokens = 2048
max_num_scheduled_tokens = 1920

here the scheduler can issue at most 1920 tokens, leaving room for 128 additional tokens.

by default both values are equal.

one important thing to remember is that a request being in the RUNNING state doesn't guarantee that it gets scheduled in every iteration. it still needs sufficient token budget and kv cache availability.

consider a scenario where you have 100 requests currently decoding and a new request comes in with a 10000-token prompt.

assuming chunked prefill is enabled and each decode request needs one token per iteration.

case 1 - max_num_batched_tokens = 16384

- 100 decode tokens
- 10000 prefill tokens

we can process everything in a single iteration. great for the new request's TTFT, but the existing 100 users now have to wait for this relatively expensive iteration to finish.

case 2 - max_num_batched_tokens = 2048

- 100 decode tokens
- 1948 prefill tokens

we split the prefill across multiple iterations. existing users get their tokens faster, but the new request takes longer to receive its first token.