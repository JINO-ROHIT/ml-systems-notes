# ml-systems-notes

a personal collection of notes on ml systems engineering covering distributed computing, parallelism, quantization, and pytorch internals.

> everything here is a work in progress. i add notes as i do experiments and projects.


## contents

- [distributed-techniques](./distributed-techniques/) - distributed training fundamentals: nccl collectives (gather, all-gather, reduce, all-reduce, scatter, reduce-scatter), mixture-of-experts, parallelism strategies (dp, ddp, zero, tensor/pipeline parallelism), and torch.distributed basics.

- [quantization](./quantization/) - model quantization from first principles: symmetric/asymmetric quantization, llm.int8(), awq, smoothquant, gptq/obs/obq, and quip.

- [torch-notes](./torch-notes/) - pytorch internals

- [jax-scaling-book](./jax-scaling-book/) - roofline analysis exercises for matrix multiplication in jax/tpu context.

- [compute](./compute/llm-flops.md) - calculating flops for the forward and backward passes of an llm from first principles.

- [cuda-stream-and-queue](./cuda_stream_and_queue/) - how cuda streams, kernel launch queues and events work.

- [cuda-graphs](./cuda_graphs/) - kernel launch overhead, graph capture and replay, batch padding and piecewise cuda graphs.

- [perf-optimization](./perf_optimization/) - common performance bottlenecks and optimizations for llm inference.

- [speculative-decoding](./speculative_decoding/) - spec dec from first principles.

- [sglang](./sglang/) - kv cache internals, memory pools and radix cache benchmarks.

- [dynamo](./dynamo/) - notes on nvidia dynamo.
