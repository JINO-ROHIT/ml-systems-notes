# the scheduler

the scheduler in my opinion is the core of a serving engine. it decides which requests to process, how many tokens to process for each batch in a given iteration, which requests to preempt and coordinates the allocation of kv cache blocks.

a good scheduling algorithm is the difference between a user waiting too long for a response and getting one almost immediately. the goal is to minimize time to first token (TTFT) and inter-token latency (ITL) while maximizing throughput.

reference - https://docs.vllm.ai/en/stable/configuration/engine_args/#observabilityconfig

> cool time to do a source code breakdown.

we first look at the main scheduler class script(/vllm/v1/core/sched/scheduler.py)


## initialization

i see a bunch of important params already being used here.

1. max_num_running_reqs

this is the maximum number of sequences the model runner is configured to process in a single iteration.

say you have 1000 incoming requests and max_num_seqs = 256. at most 256 requests can be running concurrently on a rank. the remaining requests wait for their turn.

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

## the core methods

lets start from the 5 core method and then branch out from there.
1. schedule() - this decides which requests to run in this round.
2. _update_after_schedule()	- update request status after scheduling
3. update_from_output()	- processing model inference results
4. add_request() - Add a new request to the waiting queue
5. finish_requests()

### 1. schedule()

the first thing to know inside the scheduler is that we dont have the seperation of decoding or prefill phase seperately here. each request is just given a token budget and a spec budget if its a spec model.

say i send a request to vllm. where do i find it? if i know the request id, i can look it up in `self.requests[request_id]`.


this is a simplified flow for how requests are scheduled in a serving engine

```text
                      first chunk fits
new request -> waiting -----------------> running ---> finished
                  ^                          |
                  |_______ preempted ________|
```

but say i want to know who gets to run next, we need to understand two queues for this.
- self.waiting - requests waiting to get admitted. a request we preempted can also end up back here with output tokens it generated earlier.
- self.running - a python list of requests we've admitted. we go through this list first on every call to schedule().

how do we decide how the requests are put in what queues? yes! the scheduling algorithms!

1. fcfs (first come first served) - we use a deque. new requests join at the back and we pick from the front. a preempted request gets put back at the front.
2. priority - we assign priorities to each requests here. a request with priority 1 gets picked before one with priority 5. if both have the same priority, the one that arrived earlier goes first.


it's better to walk through the remaining code with an example in mind. say we have a token budget of 8, room for 3 active requests and enough kv blocks. A and B are already running. C and D are waiting.

```text
running = [A, B]
waiting = [C, D]
```

1. A has a 5 token prompt and we've sampled f. we need to process f to get the next token.
2. B has a 10 token prompt. we've already processed 7 tokens in the previous iteration.
3. C has a 20 token prompt. the first 16 tokens are a common system prompt we have in the prefix cache.
4. D has a 2 token prompt.

assume fcfs, chunked prefill and local prefix caching. we'll use the same budget of 8 for both token limits and keep async scheduling and speculative decoding off for this example.

we see at the top of the schedule() method, these 3 lists get re-initialized each iteration

```python
scheduled_new_reqs: list[Request] = []
scheduled_running_reqs: list[Request] = []
preempted_reqs: list[Request] = []
```

- `scheduled_running_reqs` - requests we picked from `self.running` this round.
- `scheduled_new_reqs` - requests we admitted from a waiting queue this round. this includes resumed requests.
- `preempted_reqs` - running requests we had to put back in the waiting queue this round.


the main while loop

```python
req_index = 0
while req_index < len(self.running) and token_budget > 0:
    request = self.running[req_index]
    if input_budget <= draft_slots:
        break
```

we pick A first. the loop stops if we run out of tokens or if the only input slots left are the ones we need for drafting.


##### block 3 - how much work is pending?

lets go back to case 2 from initialization for a minute. say we have 100 requests decoding and request 101 comes in with a 10000 token prompt. we have a budget of 2048 tokens per iteration, chunked prefill enabled and room for all 101 requests. assume no prefix cache hits.

**iteration 1**

we first schedule 1 token for each of the 100 running requests. that leaves us with 2048 - 100 = 1948 tokens.

we use the remaining budget to schedule the first 1948 tokens of request 101's prompt. this is our first prefill chunk. we move request 101 from `self.waiting` to `self.running` as soon as we admit that chunk.

**iteration 2**

assuming none of the requests finished, we now have 101 requests in `self.running`.

| requests | work pending per request |
|---|---:|
| 1 to 100 (decode) | 1 token |
| 101 (prefill) | 10000 - 1948 = 8052 tokens |

do we schedule all 8052 tokens now? we get a fresh budget of 2048, but the 100 decodes take 100 tokens again. so we can schedule another 1948 prompt tokens, leaving 6104 for later iterations.

how does the running loop figure out that one request needs 1 token and another needs 8052?

```python
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```

- `num_tokens_with_spec` - prompt tokens + output tokens so far + speculative tokens.
- `num_output_placeholders` - positions reserved for outputs from steps still in flight with async scheduling.(ill come back to async stuff later)
- `num_computed_tokens` - how far we've progressed through the sequence. this can include work we've already scheduled on the gpu.


##### block 4 - how much of that work fits?

```python
if 0 < long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = long_prefill_token_threshold
num_new_tokens = min(
    num_new_tokens, token_budget, input_budget - draft_slots
)
```

long_prefill_token_threshold limits how many tokens a single long prefill request can consume in one scheduling iteration.

say we have a token budget of 2048 and three incoming requests.

| Request | Prompt length |
|---|---:|
| A | 10000 |
| B | 100 |
| C | 200 |

case 1 - long_prefill_token_threshold = 0 (disabled)

| Request | Tokens scheduled | Budget remaining |
|---|---:|---:|
| A | 2048 | 0 |
| B | 0 | 0 |
| C | 0 | 0 |

A consumes the entire token budget. B and C have to wait even though their prompts are relatively small.

case 2 - long_prefill_token_threshold = 1024

| Request | Tokens scheduled | Budget remaining |
|---|---:|---:|
| A | 1024 | 1024 |
| B | 100 | 924 |
| C | 200 | 724 |

B and C can now complete their prefill in the very first iteration, improving their TTFT.


say B had 1000 tokens left instead of 3. after scheduling A we'd have 7 tokens left. with an effective long prefill threshold of 3, B can use 3 and C still gets a chance to run. if B is the only request, the scheduler disables this cap.


```python
num_new_tokens = min(
    num_new_tokens,
    self.max_model_len
    - request.num_computed_tokens
    - self.num_sampled_tokens_per_step,
)
```

this block is a check to ensure we dont exceed the model context length.

