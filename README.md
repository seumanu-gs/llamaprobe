# llamaprobe

Find the **largest context window (`-c`) that fits in your VRAM** for each batch-size combination, measure **how much VRAM is really left**, and **compare pp/tg speed** at different KV-cache depths. It does this with real `llama-bench` runs, not estimates.

It was built for people who tune llama.cpp by hand on small GPUs: fixed `-ngl` or `-ot` expert placement, a VRAM budget in mind, and the question "how much context can I squeeze in?".

> **Heads-up:** the script's console output and CSV headers are currently in Portuguese. A column glossary is in [Reading the output](#reading-the-output).

## Why

llama.cpp's `--fit` can pick a context size for you, but it does not cover this case:

- In the versions we inspected, `--fit` only changes the context when `-c` is unset, and it **aborts completely if `-ngl` or `-ot` is set**. "Fixed layers, automatic context" is not supported.
- Its memory projection is static. It is a linear estimate, rounded down, and it is not re-measured. It cannot see lazy allocations that happen on the first real requests (the Vulkan backend does this, for example).
- Memory pressure can fail in two ways. The process may crash (OOM or `device lost`). Or the driver may silently evict buffers from VRAM into system RAM (GTT) and the model keeps running, but crawls.

llamaprobe measures the real thing: it runs `llama-bench` at a given context size, samples VRAM and GTT while it runs, and searches for the largest context that works.

## What it does

For every batch configuration you give it:

1. **Memory search.** Finds the largest `n_ctx` that runs without crashing, and the largest one that still leaves at least `--margin` MiB of VRAM free at peak.
2. **Spill protection.** Detects VRAM being evicted to RAM (GTT growth above a reference taken at the minimum context). In the memory search the benchmark is terminated as soon as the limit (`--spill-mib`) is exceeded, because the sample is no longer meaningful.
3. **Speed comparison.** At the chosen context, measures pp and tg t/s at several KV depths (`--depths`) and at the maximum depth.
4. **Optional `-fitt` calibration.** With `--server`, finds the smallest `-fitt` that makes `llama-server`'s own `--fit` choose the same context.
5. **Resumable.** Every test is appended to a JSONL file. Re-running the same command continues from the cache.

## Requirements

- Linux with an **AMD GPU on the `amdgpu` driver**. VRAM is read from `/sys/class/drm/cardN/device/mem_info_vram_*` and `mem_info_gtt_used`. NVIDIA and Intel are not supported.
- Python 3 (standard library only).
- A llama.cpp build that includes `llama-bench` and supports `-d/--n-depth`.
- For `--server`: `llama-server` from the same build.

Run it from a **TTY with nothing else on the GPU** (no desktop session). The script warns if more than ~300 MiB of VRAM is already in use before the first test.

> **Safety:** the tests deliberately approach the VRAM limit. The search approaches from below to avoid crashes, but a GPU reset or driver hang is possible. Save your work first.

## Quick start

```bash
python3 llamaprobe.py -m ~/models/model.gguf \
    --batches 256,512,640,1024 --margin 512 --ctx-max 131072 \
    -- -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
```

Everything **before** `--` is a llamaprobe option (`-m`, `--out`, `--batches`, ...). Everything **after** `--` is passed straight to `llama-bench` (`-ngl`, `-fa`, `-ctk`, `-ctv`, `-ot`, `-t`, ...).

### MoE models with expert offload (`-ot`)

`llama-bench` separates multiple overrides with **`;`**, not `,`. A single regex with `|` works as is:

```bash
python3 llamaprobe.py -m model.gguf --bench ./llama-bench \
    --batches 512,640,1024 --margin 768 --ctx-max 49152 --start 16384 \
    --pp 1024 --depths 0,8192 --min-tg 10 --out run-a.jsonl \
    -- -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -ot "YOUR_REGEX=CPU"
```

- Do **not** use `--server` together with `-ot`: llama.cpp's fit aborts when overrides are set, so the calibration cannot work.
- To compare different `-ot` layouts, run once per layout with a different `--out`. The CSV name is derived from `--out`.

## How the search works

Each test is an independent `llama-bench` process with a fixed total context `n_ctx`. The KV cache is allocated for that size and filled up to `n_ctx - 16` tokens (memory tests: `-p 0 -n 16 -d <depth>`).

1. Test `--ctx-min` (reference point).
2. Test `--start` (second point).
3. Memory grows roughly linearly with context, so fit a line through the two largest clean points and jump to where it crosses the limit. The first jump aims a little low so it approaches from below.
4. Alternate secant jumps with bisection once a failing point is known. Stop when the failing and passing points are within `--step`, or when the linear model says another step will not fit.
5. `--ctx-max` is a ceiling only. If it is reached without failure, the result is reported as that value, which means "fits at least this far". Raise it and re-run; cached tests are reused.

A context size is rejected when the run fails, times out, the peak VRAM exceeds `total - margin`, GTT grew by more than `--spill-mib` over the minimum-context reference, or tg is below `--min-tg` (if set).

Memory tests do not measure pp. They only run a short tg after filling the KV, and measuring pp as well would double the cost. pp and tg numbers come from the speed phase.

## Reading the output

```
VRAM total 8176 MiB | pp=1024 tg=32 | célula = pp t/s / tg t/s na profundidade d
b/ub       ctx limite  livre  ctx c/512MiB  livre  fitt  pp/tg d=0  pp/tg d=8192  pp/tg @max
---------  ----------  -----  ------------  -----  ----  ---------  ------------  ----------
512/512    98304       75     81920         550    -     431/35.0   371/31.7      166/17.5
1024/1024  90112       82     73728         557    -     502/35.0   431/31.7      206/18.5

Flags (empírico; -fit off porque o -c já está decidido):
  -c 81920 -b 512 -ub 512 -fit off
  -c 73728 -b 1024 -ub 1024 -fit off
```

*(Illustrative numbers.)*

| Column | Meaning |
| --- | --- |
| `b/ub` | `-b` / `-ub` used for this row |
| `ctx limite` | Largest context that ran without failing or spilling |
| `livre` (1st) | VRAM left free at peak at that context, in MiB |
| `ctx c/<N>MiB` | Largest context that also leaves at least `--margin` MiB free |
| `livre` (2nd) | VRAM left free at peak at that context |
| `fitt` | Calibrated `-fitt` in MiB (only with `--server`) |
| `pp/tg d=<D>` | Prompt-processing t/s / generation t/s with `<D>` tokens already in the KV cache |
| `pp/tg @max` | Same, at the maximum depth of the chosen context |

Markers in cells and logs:

- `⚠spill`: VRAM was evicted to RAM during that test.
- `FALHOU`: the test failed.
- `⚠ mclk travado`: the memory clock stayed in its lowest DPM state during the whole test, so numbers may be underestimated. Normal oscillation between states does not warn. Silence it with `--no-mclk-warn`.

Files written: `<out>` (raw JSONL, one record per test, also the resume cache) and `<out without extension>.csv` (the summary table).

## Using the results

- **Empirical (recommended):** use the printed flags, e.g. `-c 81920 -b 512 -ub 512 -fit off`. Context, batch and ubatch are already decided by measurement, so turn the fit off.
- **Through `--fit`:** if you prefer to let `llama-server` choose, run with `--server` and use the printed `-fitt` with no `-c`. A calibrated `-fitt` is usually larger than `--margin`. The difference is the memory that the static estimate cannot see.

Always validate the final setting with a real, long session. A short benchmark cannot reproduce every long-session effect such as fragmentation or growth over many requests. Leaving a comfortable `--margin` covers part of that.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `-m, --model` | required | Path to the GGUF model |
| `--bench` | `llama-bench` | Path to the `llama-bench` binary |
| `--batches` | `512` | Comma-separated `-b` values (`-ub` equal), or `b:ub` pairs, e.g. `256,512,2048:512` |
| `--margin` | `512` | Minimum free VRAM (MiB) at peak for the "with margin" result |
| `--ctx-min` | `4096` | Smallest context tested; also the GTT reference point |
| `--ctx-max` | `131072` | Search ceiling |
| `--start` | `32768` | Second search point |
| `--step` | `2048` | Search resolution in tokens (rounded down to a multiple of 256) |
| `--pp` | `2048` | Prompt tokens in the speed test. Keep it at least as large as the biggest `-ub`, or the batch size has no effect on the measurement |
| `--tg` | `32` | Generated tokens in the speed test |
| `--depths` | `0,8192,32768` | KV depths at which pp/tg are compared |
| `--reps` | `1` | Repetitions in the speed test |
| `--spill-mib` | `256` | GTT growth over the reference that counts as eviction. In memory tests the benchmark is terminated at once. `0` disables |
| `--min-tg` | `0` | Reject contexts where tg falls below this (t/s). `0` disables |
| `--no-mclk-warn` | off | Do not warn about a stuck memory clock |
| `--skip-perf` | off | Only find the context and VRAM numbers; skip the speed phase |
| `--timeout` | `1800` | Seconds allowed per test |
| `--out` | `llamaprobe.jsonl` | Results/cache file |
| `--fresh` | off | Ignore the cache |
| `--drm-dev` | auto | e.g. `/sys/class/drm/card1/device` |
| `--server` | none | Path to `llama-server`; enables `-fitt` calibration |
| `--server-extra` | empty | Extra `llama-server` flags for the calibration, **without** `-ngl`/`-ot`, e.g. `"-fa on -ctk q8_0 -ctv q8_0"` |
| `--port` | `8099` | Port used by the calibration server |
| `--fit-timeout` | `120` | Seconds to wait for the fit decision |
| `-v, --verbose` | off | Print each command and cached results |

## Practical notes

- **Cost.** Every test fills the KV cache for real, so deep tests take as long as prefilling that many tokens (minutes at low prefill speeds). A search takes roughly 5 to 6 memory tests per batch, plus the speed phase. Use `--skip-perf` first, a lower `--ctx-max`, and fewer `--depths`.
- **Cache key.** Tests are keyed by model path and size, the arguments after `--`, the benchmark path, batch sizes, context and test shape. Changing the extra arguments re-runs everything. Changing the llama.cpp build does not invalidate the cache, so use `--fresh` after upgrading.
- **Low CPU use at first.** During prefill, llama.cpp usually offloads matrix multiplications for CPU-resident weights to the GPU when the batch is large, so only a thread or two is busy. All threads work during token generation.
- **Margin reference.** `--margin` is measured against `mem_info_vram_total`, which the script prints on its first line. Peak usage includes whatever the TTY already uses.
- **One bad batch does not stop the run.** An unexpected error in one batch prints a traceback and continues with the next. Completed tests stay in the cache.
- **Pinned host buffers.** GTT growth is compared with the minimum-context reference of the same configuration, so constant pinned buffers (for example from CPU-offloaded tensors) do not trigger false spill alarms. If GTT legitimately grows with context in your setup, use `--spill-mib 0` and rely on `--min-tg`.

## Assumptions and limitations

Check these against your build; run once with `-v` and a small `--ctx-max` to see the exact commands.

- `llama-bench` accepts `-d/--n-depth`, and uses `n_ctx = n_prompt + n_gen + n_depth`.
- `llama-bench -o json` returns `n_prompt`, `n_gen` and `avg_ts` per test.
- The `-fitt` calibration depends on the `llama-server` log containing `context size reduced from X to N` and `successfully fit params` (or `failed to fit`).
- VRAM numbers come from amdgpu sysfs, so only AMD GPUs are supported.
- The speed phase measures `llama-bench` conditions, not your full application. Multimodal projectors, parallel slots and long sessions are not exercised.
- The memory model assumes peak VRAM grows roughly linearly with context. Strong non-linearities only cost extra tests, not wrong results, because every accepted point was actually run.

## Credits

Written by Claude (Anthropic) in an iterative session with the repository author, who defined the goals, ran the tests on real hardware and reported the problems that shaped the final version: early abort on VRAM eviction, the `-ot` workflow, and the crash-handling fixes.
