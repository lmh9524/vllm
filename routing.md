# Gemma 4 FP8 prefill routing on RTX PRO 5000 72GB

For [vLLM #74607](https://github.com/vllm-project/vllm/pull/74607), I replayed the four original prompts at each length with the Gemma 4 26B A4B IT FP8 Dynamic checkpoint. Each prompt passes through 30 MoE layers. An expert counts as active if it receives at least one token in that layer.

| Prompt tokens | Active experts out of 128 (min / median / max) | Busiest eight experts' share (median / max) | Reduction in aligned rows |
| ---: | ---: | ---: | ---: |
| 768 | 79 / 96.5 / 115 | 43.25% / 78.71% | 32.69% |
| 1024 | 79 / 98 / 118 | 43.15% / 79.35% | 28.49% |
| 2048 | 79 / 102 / 119 | 43.41% / 80.26% | 18.83% |

For each prompt and layer, I ranked experts by assignment count. Each histogram sums to eight assignments per token. For tile size B, the aligned row count is the sum of `B * ceil(count / B)` over the 128 experts. Changing B from 128 to 64 saved padding in every observation. The last column compares the totals over 120 observations per length.

## Active experts by layer

The four numbers in each cell follow the original prompt order (0 through 3). The [CSV](routes.csv) includes all 128 expert counts for each prompt and layer.

| Layer | 768 tokens | 1024 tokens | 2048 tokens |
| ---: | --- | --- | --- |
| 0 | 91, 91, 79, 87 | 92, 91, 79, 88 | 92, 90, 79, 87 |
| 1 | 101, 103, 110, 96 | 101, 104, 110, 96 | 105, 106, 113, 101 |
| 2 | 96, 105, 99, 109 | 96, 105, 102, 107 | 100, 106, 102, 109 |
| 3 | 100, 103, 103, 101 | 100, 103, 106, 102 | 100, 105, 107, 104 |
| 4 | 87, 96, 95, 96 | 87, 101, 97, 97 | 96, 108, 102, 100 |
| 5 | 88, 101, 91, 103 | 89, 103, 97, 103 | 94, 107, 100, 109 |
| 6 | 88, 91, 89, 94 | 87, 93, 88, 92 | 90, 95, 92, 97 |
| 7 | 89, 98, 96, 100 | 94, 100, 97, 101 | 93, 102, 103, 101 |
| 8 | 102, 105, 102, 99 | 101, 109, 104, 99 | 107, 111, 110, 100 |
| 9 | 93, 99, 98, 96 | 92, 99, 98, 98 | 96, 103, 106, 103 |
| 10 | 91, 92, 94, 91 | 93, 98, 97, 91 | 96, 103, 100, 95 |
| 11 | 91, 90, 92, 97 | 93, 90, 95, 96 | 100, 103, 101, 100 |
| 12 | 97, 101, 97, 94 | 98, 101, 103, 95 | 106, 105, 108, 100 |
| 13 | 100, 105, 101, 98 | 100, 104, 103, 101 | 105, 107, 105, 103 |
| 14 | 98, 108, 102, 100 | 99, 102, 101, 104 | 106, 115, 107, 110 |
| 15 | 111, 112, 111, 113 | 116, 113, 112, 114 | 119, 116, 113, 119 |
| 16 | 87, 93, 88, 89 | 88, 92, 92, 89 | 94, 99, 97, 93 |
| 17 | 99, 97, 91, 93 | 98, 96, 91, 96 | 101, 101, 91, 101 |
| 18 | 93, 97, 90, 93 | 93, 100, 92, 95 | 95, 101, 95, 97 |
| 19 | 95, 93, 87, 90 | 91, 91, 90, 92 | 97, 97, 93, 97 |
| 20 | 90, 95, 91, 93 | 93, 97, 92, 95 | 94, 103, 96, 97 |
| 21 | 92, 99, 91, 95 | 95, 98, 91, 95 | 98, 102, 99, 102 |
| 22 | 92, 100, 81, 94 | 92, 98, 85, 97 | 97, 103, 92, 100 |
| 23 | 109, 109, 101, 105 | 105, 109, 104, 103 | 117, 115, 108, 111 |
| 24 | 102, 100, 95, 103 | 102, 104, 102, 101 | 105, 108, 107, 109 |
| 25 | 103, 105, 104, 94 | 102, 112, 106, 102 | 113, 114, 109, 112 |
| 26 | 92, 103, 90, 92 | 98, 101, 91, 98 | 99, 107, 101, 99 |
| 27 | 110, 115, 110, 109 | 108, 118, 113, 112 | 115, 118, 113, 114 |
| 28 | 102, 106, 99, 104 | 104, 109, 102, 104 | 101, 112, 105, 106 |
| 29 | 91, 89, 95, 87 | 97, 89, 99, 91 | 96, 95, 102, 96 |

## Replay conditions

The original timing runs had routing capture disabled. This follow-up measured routing only. I replayed the archived token IDs on one RTX PRO 5000 72GB with vLLM `0.36.0rc1.dev13+g6dac147cd`, the [candidate config](https://github.com/vllm-project/vllm/pull/74607/commits/9a1ef89bc3c40bbd6aa657c8591ae7100180cf31), CUDA graphs, 24.25 GiB of CPU weight offload and a 1 GiB KV cache. I cleared the prefix cache before each request and observed zero cached tokens. Each request generated one token, which matched the original run.

The [reviewer's stress tests](https://github.com/vllm-project/vllm/pull/74607#pullrequestreview-6424288051) also cover routing confined to eight or sixteen experts. Those cases fall outside the range of these prompts.
