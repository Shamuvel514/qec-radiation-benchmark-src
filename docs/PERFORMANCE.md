# Performance

Measured by `python -m qecbench.cli bench` on the machine below. Times are best-of-N
wall-clock seconds. Your numbers will differ; rerun the command on your hardware.

- Python 3.13.18, NumPy 2.5.3
- Platform: Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39
- Processor: x86_64

## Full default sweep (8 values of p x 20 batches x 1000 trials = 160,000 trials)

| Draw order | Seconds | Trials / s |
|---|---:|---:|
| separate | 0.0031 | 52,322,703 |
| matrix | 0.0021 | 75,341,308 |

## Sampler throughput at p = 0.05

| Implementation | Trials | Seconds | Trials / s |
|---|---:|---:|---:|
| Naive pure-Python loop | 200,000 | 0.0428 | 4,678,005 |
| Vectorised NumPy | 10,000,000 | 0.1223 | 81,750,172 |

Vectorised speed-up over the naive loop: **17x**.
