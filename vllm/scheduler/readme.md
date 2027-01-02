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


##### block 5 - can we store the kv?

```python
while True:
    new_blocks = self.kv_cache_manager.allocate_slots(
        request,
        num_new_tokens,
        num_lookahead_tokens=self.num_lookahead_tokens,
    )

    if new_blocks is not None:
        # The request can be scheduled.
        break
```

say each block holds 16 tokens. if we've computed 31 tokens for A, token 32 still fits in the second block. token 33 needs a third block. this is why we check `new_blocks is not None`. getting back zero new blocks can still mean success. why? it means we have sufficient space to store for the request within the existing block already.


when we cannot create a new kv block when its actually needed is when pre-emption happens.

```python
if self.policy == SchedulingPolicy.PRIORITY:
    preempted_req = max(
        self.running,
        key=lambda r: (r.priority, r.arrival_time),
    )
else:
    preempted_req = self.running[-1]
```

say A needs a new block and we have none left. under fcfs we'd pick B, the last request in `self.running`. if we can free B's blocks immediately, we preempt B and retry A's allocation.


##### block 6 - add A and B to this batch


```python
scheduled_running_reqs.append(request)
request_id = request.request_id
req_to_new_blocks[request_id] = new_blocks
num_scheduled_tokens[request_id] = num_new_tokens
token_budget -= num_new_tokens
input_budget -= num_new_tokens + draft_slots
req_index += 1
```

this block is also pretty simple. once we success on allocating kv cache successfully, we add the new request onto the list of running requests and adjust the token budget accordingly for the current run.


##### block 7 - can we admit another request?

```python
stopped_on_kv = bool(preempted_reqs)
if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
    if self.cache_aware_window and not defer_prefills:
        self._reorder_waiting_by_cached_prefix()
```

if we just preempted B, we skip the waiting loop for this round. otherwise we could end up trying to admit B again immediately. when enabled, cache aware admission can reorder eligible requests near the front of the fcfs queue to favour longer cached prefixes.

each waiting queue has a corresponding deque for requests we might have to skip during this scan -

```python
step_skipped_waiting: deque[Request] = deque()
step_skipped_kv_holding: deque[Request] = deque()
step_skipped_async_kv: deque[Request] = deque()
```

why did we need these queues?

say our waiting queue looks like this -

waiting = [C, D, E]

C is waiting for its structured output grammar to compile.

if we simply skip C using continue without removing it, the next time we peek at the queue we'll get C again!

so we temporarily move C out of the way.

waiting = [D, E]
step_skipped_waiting = [C]

we can now try scheduling D and E. at the end of the waiting loop, we put C back.

each of the three waiting queues has its own temporary deque for this purpose.


now do we have enough capacity?


```python
num_running = len(self.running) + self.num_waiting_for_streaming_input
loads_only = (
    num_running >= self.max_num_active_reqs or token_budget <= 0
)
```

we have 2 running requests, a limit of 3 and 4 tokens left. we can admit C. notice how we also count sessions waiting for streaming input. they still hold a slot.

if loads_only = False, we have an available request slot and some token budget remaining.

##### block 8 - which waiting queue do we check first?

```python
request_queue = self.kv_holding_waiting
if not request_queue and self._pause_state == PauseState.UNPAUSED:
    request_queue = self._next_waiting_queue(take_async_kv)
```

we check `self.kv_holding_waiting` first. if it's empty and the scheduler is unpaused, we choose between `self.waiting` and `self.async_kv_waiting`. in our local example only `self.waiting` has requests.

so when `loads_only = False` and we have room to admit another request, our local example looks like this -

```text
self.kv_holding_waiting = []
self.async_kv_waiting   = []
self.waiting            = [C, D]
```

we end up picking `self.waiting`. but why do we even need the other two queues?

**1. what is an async kv load?**

lets take a separate example with 2 gpus. say a user sends a 1000 token prompt. gpu 0 does the prefill and gpu 1 is going to do the decode.

```text
    gpu 0                              gpu 1
+-------------+                    +-------------+
|   prefill   |                    |   decode    |
|             |    kv transfer     |             |
|   kv cache  | -----------------> |   kv cache  |
+-------------+                    +-------------+
```

gpu 0 has already computed the kv for the prompt. to continue generating tokens on gpu 1, we need to get that kv over to gpu 1. while the transfer is happening, gpu 1 can keep working on other requests.

**2. why do we need `self.async_kv_waiting`?**

say we're the scheduler on gpu 1 and we allow one async kv load at a time. B and C need kv from gpu 0. D can run locally.

imagine we put all 3 requests in a single queue in the order they arrived -

```text
waiting = [B, C, D]
```

we start B's transfer. next up is C, but B is already using the only transfer slot. if we stop looking here, D ends up waiting for a transfer it doesn't even need. this is called **head-of-line blocking**.

when we limit async loads, vllm can separate requests that might need a transfer. before starting B's transfer we'd have -

```text
self.async_kv_waiting = [B, C]
self.waiting          = [D]
```

[`_next_waiting_queue()`](https://github.com/vllm-project/vllm/blob/20c2094c5ae9e23876bd77b1806100522e244068/vllm/v1/core/sched/scheduler.py#L3258-L3268) compares the requests at the front of these two queues. under fcfs, B arrived first so we pick B.

once B's transfer starts and we find that C needs a transfer too, we set `take_async_kv = False` for the rest of this scan. C stays at the front of `self.async_kv_waiting` and we can still try D.

**3. where did B go?**

before we can start copying B's kv to gpu 1 we need somewhere to put it. say gpu 1 has 8 free kv blocks and we need 6 of them for B.

```text
before allocation     [ ][ ][ ][ ][ ][ ][ ][ ]    8 free
transfer in progress  [B][B][B][B][B][B][ ][ ]    2 free
```

B already holds 6 blocks but we can't decode using kv that hasn't arrived yet. we set its status to `WAITING_FOR_REMOTE_KVS` and put it in `self.kv_holding_waiting` when we requeue requests at the end of the scan.

**4. why check `self.kv_holding_waiting` first?**

say D needs 5 blocks to get started. we were able to check D while B's transfer was in progress, but we only had 2 free blocks so D had to wait.

now B's transfer has finished and it needs just 1 more block to run. here's what we see on the next call to `schedule()` -

```text
self.kv_holding_waiting = [B]
self.async_kv_waiting   = [C]
self.waiting            = [D]
```

- if we try D first, we still can't allocate 5 blocks. allocation fails and we break out of the waiting loop before we even get to B.
- if we try B first, we can give it the extra block and start decoding. once B finishes and releases its blocks, D has a chance to run.

what if B's transfer is still in progress when we check? we temporarily skip B and keep looking. this is where the `step_skipped_kv_holding` deque from block 7 comes in.

so for B the sequence of events looks like this -

```text
async_kv_waiting
       |  allocate blocks and start the transfer
       v
kv_holding_waiting
       |  transfer completes and B gets admitted
       v
    running
```

back to our original example. everything happens locally, so we go straight from `self.waiting` to `self.running` once we admit a request. lets see what happens when we peek at C.

##### block 9

we've picked `self.waiting` in block 8. A and B are running, we have 4 tokens left in the budget and room for one more request.

**1. why peek before we pop?**

```python
request = request_queue.peek_request()
request_id = request.request_id
```

say we start with `self.waiting = [C, D]`. what would each of these calls do?

| call | request returned | queue after the call |
|---|---|---|
| `peek_request()` | C | [C, D] |
| `pop_request()` | C | [D] |

we want to look at C first. we still have to figure out if it's ready to run and if we can allocate the kv blocks it needs.

**2. what could C be waiting for?**

```python
ready_to_schedule = self._handle_blocked_waiting_request(request)
if not ready_to_schedule:
    skip_request(request_queue)
    continue
```

a fresh request can already be in the queue while we're still preparing it. `_handle_blocked_waiting_request()` checks for 3 blocked states -

| request status | what are we waiting for? |
|---|---|
| `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` | the grammar for the requested output format (e.g. a json schema) to finish compiling |
| `WAITING_FOR_REMOTE_KVS` | the kv transfer from block 8 to finish |
| `WAITING_FOR_STREAMING_REQ` | the client to send the next chunk of input |

for a regular request in the `WAITING` state this function returns `True`.

**3. what happens if C isn't ready?**

say C is waiting for its structured output grammar to compile. if we leave it at the front and just do a `continue`, who do we get the next time we peek? C again!

so the first thing [`skip_request()`](https://github.com/vllm-project/vllm/blob/20c2094c5ae9e23876bd77b1806100522e244068/vllm/v1/core/sched/scheduler.py#L1198-L1210) does is pop C and record that we skipped it -

```python
request_to_skip = from_queue.pop_request()
self.deferred_waiting.add(request_to_skip)
```

remember the temporary queues from block 7? C came from `self.waiting` and doesn't hold any kv blocks, so we end up in the last branch -

```python
step_skipped_waiting.appendleft(request_to_skip)
```

our state now looks like this -

```text
self.waiting          = [D]
step_skipped_waiting  = [C]
self.deferred_waiting = {C}
```

now `continue` takes us back to the top of the waiting loop **inside the same call to `schedule()`**. the next time we peek, we get D. if we used `break` here we'd exit the loop and D would miss its chance to run in this batch.

**4. how does C get back into the queue?**

at the end of the waiting loop we do this -

```python
if step_skipped_waiting:
    self.waiting.prepend_requests(step_skipped_waiting)
```

say D's 2 prompt tokens fit and we admit it. here's what we end up with -

```text
self.running          = [A, B, D]
self.waiting          = [C]
self.deferred_waiting = {C}
token_budget          = 2
```

why is C in two places? `self.waiting` tells us where to pick C up again. `self.deferred_waiting` is a set that tracks which requests are blocked or were skipped. we still have just one waiting request.

**5. can we still skip a request after the readiness check?**

```python
if request.num_stale_output_tokens and not request.drop_stale_output:
    skip_request(request_queue)
    continue
```

say we preempted a request while the gpu was still generating a token for it. if we're going to deliver that token, we wait for it to come back. otherwise we could resume the request and sample the same position twice.

```python
if self.lora_config and waiting_lora_blocked(request):
    skip_request(request_queue)
    continue
```

say we can use 2 distinct lora adapters at a time. A uses adapter 1 and B uses adapter 2. C needs adapter 3, but D also uses adapter 1. we can skip C and try D since D can reuse an adapter we're already using.

back to our original example. C is ready and passes both checks. it's still at the front of `self.waiting`. before we pop it, lets see how much of its prompt we actually need to compute.


##### block 10 - how much of C's prompt can we reuse?

A and B have already taken up 4 of our 8 tokens. C is at the front of `self.waiting` with a 20 token prompt. can we finish C's prefill with just 4 tokens left in the budget?

**1. what is prefix caching?**

say we processed a request X earlier and now C comes in with the same system prompt but a different question.

```text
X    [you are a physics tutor ...][what is gravity? ]
C    [you are a physics tutor ...][what is friction?]
      <--- same first 16 tokens --> <--- 4 tokens --->
```

assume these are the token counts after tokenization. when we processed X we already computed the kv for the first 16 tokens. if those blocks are still in the cache, why compute them again for C?

the order matters here. in a causal transformer the first 16 tokens can't attend to the question that comes after them. changing the question leaves their kv unchanged. if we changed the first token instead, even the tokens that stayed the same could now have different kv.

**2. check the local prefix cache**

we enter the [prefix lookup](https://github.com/vllm-project/vllm/blob/20c2094c5ae9e23876bd77b1806100522e244068/vllm/v1/core/sched/scheduler.py#L1271-L1295) when `request.num_computed_tokens == 0`. how can that be 0 if we just said we've already computed 16 tokens?

this is the first time we're scheduling C. its own counter starts at 0. we still need to find out how much work we can reuse from X.

```python
(
    new_computed_blocks,
    num_new_local_computed_tokens,
    request.shared_prefix_boundary,
    hit_diverged,
) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)
```

say each kv block holds 4 tokens. lets label C's tokens a through t.

```text
[a b c d] [e f g h] [i j k l] [m n o p] [q r s t]
 block 0   block 1   block 2   block 3    still need
 <---------- 16 cached tokens -------->   to compute
```

- `new_computed_blocks` gives us references to the 4 existing blocks. we haven't allocated any new blocks for C yet.
- `num_new_local_computed_tokens` tells us how many tokens those blocks cover. 4 blocks x 4 tokens = 16.
- `request.shared_prefix_boundary` and `hit_diverged` help handle shared prefix checkpoints and differences in cache hits across cache groups. we can leave these aside for our regular transformer example.

**3. what if some of the kv is on another gpu?**

remember the kv connector from block 8? we can ask it how much more of the prompt it can supply, starting from the last full block we found locally.

```python
ext_tokens, load_kv_async = (
    self.connector.get_num_new_matched_tokens(
        request, block_aligned_local
    )
)
```

say we have the first 8 tokens locally and another instance has the first 16. how many tokens can we reuse?

```text
positions      1–8       9–16      17–20
local         [cached]
remote        [cached]  [cached]
what we use   [local ]  [fetch ]  [compute]
```

we only need 8 additional tokens from the remote instance. counting the first 8 twice would give us 24 cached tokens for a 20 token prompt!

```python
num_computed_tokens = (
    num_new_local_computed_tokens + num_external_computed_tokens
)
assert num_computed_tokens <= request.num_tokens
```

if `load_kv_async` is true, finding a match doesn't mean the kv has arrived. we set `num_new_tokens = 0` for C this round and allocate space for the transfer. we can try D while we wait.

**4. how much work is left for C?**

back to our local example. we have 16 tokens locally and 0 remotely. assuming no replay is needed, the line that decides how much work is left is -

```python
num_new_tokens = request.num_tokens - num_computed_tokens
```

20 - 16 = 4. why use `request.num_tokens` here instead of `request.num_prompt_tokens`? a preempted request can already have output tokens. we'd need to include those when rebuilding its kv.

now what if we didn't find any of C's prompt in the cache? we'd have 20 tokens left to compute. with chunked prefill enabled we still have to fit this chunk into the remaining budget -

```python
num_new_tokens = min(num_new_tokens, request_token_budget)
```

| | 16 token cache hit | cache miss |
|---|---:|---:|
| tokens left to compute | 4 | 20 |
| tokens we schedule this round | 4 | 4 |
| tokens we feed the model | q r s t | a b c d |
| prompt tokens left after this round | 0 | 16 |
| can we sample C's first output token this round? | yes | no |

we spent the same 4 tokens in both cases. the difference is **which 4 tokens** we processed. with the cache hit we got all the way to t, the last token of the prompt.

**5. didn't we already call `allocate_slots()` in block 5?**

yes, for A and B. those requests were already running. for C we also need to tell the kv cache manager which existing blocks to reuse. look at these two arguments in the [second call to `allocate_slots()`](https://github.com/vllm-project/vllm/blob/20c2094c5ae9e23876bd77b1806100522e244068/vllm/v1/core/sched/scheduler.py#L1661-L1680) -

```python
num_new_computed_tokens=num_new_local_computed_tokens,
new_computed_blocks=new_computed_blocks,
```

the first gives us the count (16) and the second tells us where the kv for those 16 tokens lives. with no speculative lookahead, we only need one more block for C.

```text
C's block table after a successful allocation

block 0    [a][b][c][d]    reused
block 1    [e][f][g][h]    reused
block 2    [i][j][k][l]    reused
block 3    [m][n][o][p]    reused
block 4    [ ][ ][ ][ ]    reserved for q, r, s and t
```

why is block 4 still empty? we're inside `schedule()`. we've decided where the kv will go. the model runner still has to compute it.

there are three cases worth looking at around the [waiting allocation](https://github.com/vllm-project/vllm/blob/20c2094c5ae9e23876bd77b1806100522e244068/vllm/v1/core/sched/scheduler.py#L1658-L1778) -

- allocation fails - we break out of the waiting loop. C stays in the queue. we can still run A and B.
- async kv transfer - we allocate space for the incoming kv, set the status to `WAITING_FOR_REMOTE_KVS` and schedule 0 input tokens for C. we can spend the remaining budget on D.
- local hit and allocation succeeds - we can finally move C into `self.running`.

##### block 11 - when does C actually enter the running list?

at the end of block 10 we've found 16 cached tokens for C and allocated one more block for the remaining 4 tokens. A and B have already used 4 of our 8 tokens. here's where we are -

```text
self.running = [A, B]
self.waiting = [C, D]
token_budget = 4
input_budget = 4
```

**1. move C from waiting to running**

remember how we only peeked at C in block 9? now that we know we can schedule it, we can finally pop it.

```python
request = request_queue.pop_request()
self.deferred_waiting.discard(request)
self.running.append(request)
```

- `pop_request()` returns C and leaves D at the front of `self.waiting`.
- `discard(request)` removes C from the deferred set if we skipped it earlier. if C was never in the set, nothing happens.
- `append(request)` adds C to the running list. we now have `[A, B, C]`.

**2. why add C to another list?**

```python
scheduled_new_reqs.append(request)
```

didn't we just add C to `self.running`? why do we need `scheduled_new_reqs` as well?

| list | requests | what does it tell us? |
|---|---|---|
| `self.running` | A, B, C | who has a running slot? |
| `scheduled_running_reqs` | A, B | who did we pick from the running list this iteration? |
| `scheduled_new_reqs` | C | who did we admit from a waiting queue this iteration? |

the model runner already knows about A and B from earlier iterations. it's seeing C for the first time, so we need to send C's prompt, sampling parameters and block ids. this also explains the next few lines.

**3. which kv blocks do we send?**

```python
if self.lora_config and request.lora_request:
    scheduled_loras.add(request.lora_request.lora_int_id)
req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
    request_id
)
```

if C uses a lora adapter we record its id so we can check the adapter limit for the next request. now look at `get_blocks(request_id)`. remember what we did for A and B in block 6?

```python
req_to_new_blocks[request_id] = new_blocks
```

why can't we just do the same thing for C?

```text
C's block ids       [0] [1] [2] [3] [4]
                     <--- reused -->  ^
                                      only new block
```

if we only sent block 4, the model runner would know where to write the kv for q, r, s and t. but where would it read the kv for the first 16 tokens from?

so for C we send the entire block table. for A and B the worker already has their previous block tables, so we only need to send the updates.

**4. how much budget do we have left?**

```python
num_scheduled_tokens[request_id] = num_new_tokens
token_budget -= num_new_tokens
input_budget -= num_new_tokens + draft_slots
```

we're scheduling 4 tokens for C and speculative decoding is off, so `draft_slots = 0`.

```text
num_scheduled_tokens = {"A": 1, "B": 3, "C": 4}
token_budget         = 4 - 4     = 0
input_budget         = 4 - 4 - 0 = 0
```

**5. why is the computed token count still 16?**

```python
request.status = RequestStatus.RUNNING
request.num_computed_tokens = num_computed_tokens
```

we have 16 cached tokens and we just scheduled 4 more. shouldn't `request.num_computed_tokens` be 20?

the model runner needs two pieces of information. where do i start reading C's input and how many tokens do i read?

```text
token position     0  1  2  ...  15 | 16  17  18  19
C's prompt         a  b  c  ...   p |  q   r   s   t
                   <--- cached ---> | <-- process -->
```

the starting position is 16 and `num_scheduled_tokens["C"]` is 4. so the input for this step is `request.all_token_ids[16:20]`, which gives us q, r, s and t.

if we advanced the counter to 20 before building `SchedulerOutput`, we'd be pointing past the end of the prompt. once we've recorded the starting position in the output, `_update_after_schedule()` advances the scheduler's counter to 20.

what if C had no cache hit? we'd still schedule 4 tokens for C and move it into `self.running`. the difference is that C would have 16 prompt tokens left for subsequent iterations. this is also how our 10000 token prompt ends up in the running loop on iteration 2.

**6. what happens to the requests we skipped?**

after the waiting loop we put back the requests we skipped. notice where the new async loads end up -

```python
if step_skipped_kv_holding:
    self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
for request in step_started_kv_loads:
    self.kv_holding_waiting.add_request(request)
if step_skipped_waiting:
    self.waiting.prepend_requests(step_skipped_waiting)
if step_skipped_async_kv:
    self.async_kv_waiting.prepend_requests(step_skipped_async_kv)
```

`step_started_kv_loads` holds requests that acquired blocks during this scan. next time around we'll check them in `kv_holding_waiting` along with the other requests that already hold blocks.

did we skip D in our example? we never even peeked at D. by the time we admitted C, we'd used all 8 tokens and all 3 running slots. D stayed in `self.waiting` the whole time.

```text
self.running           = [A, B, C]
self.waiting           = [D]
scheduled_running_reqs = [A, B]
scheduled_new_reqs     = [C]
preempted_reqs         = []
```
