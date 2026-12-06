# LLM Inference & Serving Benchmark 2026

> 100,000 simulated inference runs · 17 open-weight models · 13 accelerators · 8 serving stacks · dual Parquet/CSV · modern chart gallery included · **CC BY-SA 4.0**

A relational benchmark for anyone studying **how open-weight LLMs actually get served**: throughput, time-to-first-token, $/1M tokens, energy and memory behavior across vLLM, SGLang, TensorRT-LLM, TGI, LMDeploy, llama.cpp, Ollama and MLX on the GPUs people really deploy on (H100/H200/A100/L40S/RTX 4090/MI300X/Gaudi 3…).

## Multi-table relational architecture

| Table | Rows | What it holds |
|---|---|---|
| `data/inference_benchmark_telemetry` | **100,000 runs** (20 cols) | One row per simulated benchmark run: stack × GPU × model × quantization × context × batch → TTFT (ms), TPOT (ms), tokens/sec, end-to-end sec, GPU util %, power draw (W), energy (Wh), cost $/1M tokens, KV-cache & weight GB estimates, outcome (`ok` / `CUDA out of memory` / `infra timeout`) |
| `data/model_catalog` | 17 models | Public facts: Llama 3.1/3.3, Qwen2.5 (+Coder), Mistral, Mixtral 8x7B/8x22B, DeepSeek-V3 & R1-Distill, Gemma 2, Phi-4, GLM-4 — params, layers, hidden dim, heads, context window, license |
| `data/gpu_specs` | 18 accelerators | Public specs: VRAM, memory bandwidth, TDP, FP16 TFLOPs, release year, class (datacenter → consumer → cloud-ASIC) |
| `data/serving_stacks` | 10 stacks | Public facts: engine type, implementation language, continuous batching, paged attention, quantization support |
| `data/cloud_gpu_pricing` | 20 offerings | Representative advertised on-demand prices, Q3 2026 (AWS / GCP / Azure / Lambda / RunPod / Vast.ai / CoreWeave / OVH…), USD per GPU-hour |
| `data/stack_gpu_profile` | 104 pairs | Pre-aggregated stack × GPU profile: median & p95 throughput, TTFT, cost, energy, error rate — instant dashboards |

**Every table ships twice**: Snappy Parquet for sub-second analytics + plain CSV.

## Modern chart gallery (`images/`)

Publication-ready, dark-theme charts rendered from the telemetry (150 DPI PNG) — use them in slides, blogs or notebooks:

1. `01_throughput_leaderboard.png` — median decode speed, top 12 GPUs
2. `02_ttft_vs_context.png` — TTFT vs context length per serving stack (H100)
3. `03_cost_per_mtok_stack.png` — cost per 1M tokens distribution per stack
4. `04_speed_vs_size.png` — decode speed vs parameter count (bandwidth wall)
5. `05_energy_per_mtok.png` — Wh per 1M tokens, sustainability ranking
6. `06_outcomes_kv_cache.png` — outcome mix + KV-cache pressure by GPU
7. `07_quantization_speedup.png` — FP8/INT8/INT4 relative speed vs FP16

`cover.jpg` is the 16:9 dataset cover.

## Quickstart

```python
import pandas as pd

t = pd.read_parquet("data/inference_benchmark_telemetry.parquet")
ok = t[t.outcome == "ok"]

# fastest stack on H100 for 70B-class models
ok[ok.gpu == "NVIDIA H100 SXM"] \
  .query("model.str.contains('70B|72B')", engine="python") \
  .groupby("serving_stack").tokens_per_sec.median().sort_values(ascending=False)
```

```sql
-- DuckDB: cost frontier per accelerator
SELECT gpu,
       median(cost_usd_per_1m_tokens) AS med_cost,
       median(tokens_per_sec)         AS med_tps
FROM 'data/inference_benchmark_telemetry.parquet'
WHERE outcome = 'ok'
GROUP BY gpu ORDER BY med_cost;
```

## Methodology & data provenance (please read)

- **Telemetry rows are simulated** (`benchmark_date` 2026-03-01 → 2026-09-26, seed `20261009`, NumPy/NumPyRandom generators). The generator is a documented statistical model: decode throughput follows a memory-bandwidth roofline (`bandwidth × efficiency / weight_GB`) with batch scaling `√batch`; TTFT follows prefill FLOPs (`2 × params × context`) over FP16 TFLOPs × MFU; energy = power × time; cost = blended single-GPU on-demand $/hr ÷ throughput. Weights per quantization: 16/8/8/4 bits; KV-cache ≈ `context × params / 700 × batch/8` GB. Runs whose weights + KV-cache exceed VRAM fail with `CUDA out of memory` (~34% of rows — that *is* the story of serving 70B-class models).
- **Reference tables contain publicly documented facts** (model dimensions, GPU specs) and clearly-labeled *representative* market prices — always verify current vendor pricing before financial decisions.
- No real vendor benchmark numbers are reproduced or implied; treat simulated columns as a modeling sandbox, not a procurement source.

## Inspiration & research use cases

- Train a **cost/latency predictor**: given (model, GPU, stack, context, batch) predict tokens/sec, TTFT and $/1M tokens — then plug it into an autoscaler simulation.
- Study the **memory wall**: which (model × quantization × GPU) combos fit, and how KV-cache grows with batch & context.
- **Green-AI analysis**: energy per 1M tokens by accelerator; carbon math from your grid's gCO2/kWh.
- Benchmark **quantization trade-offs**: FP8/INT8/INT4 speed vs FP16 across 17 models.
- Teach systems ML: the generator's formulas are simple enough to lecture from.

## License & attribution

**CC BY-SA 4.0** — share adaptations under the same license and credit *dianatofficial / LLM Inference & Serving Benchmark 2026*. Model and GPU names are trademarks of their respective owners; reference-table facts were compiled from public documentation.

## Version notes

- **v1.0 — 2026-10-08** — Initial release: 100K-run telemetry, 5 reference tables, stack×GPU profile, 7-chart gallery, cover.
