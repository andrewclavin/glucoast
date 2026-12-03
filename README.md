# glucoast

Phase 0 carb harness. It sends meal photos to several vision models with one
fixed prompt, stores every model's itemized estimate in a local SQLite file,
matches each meal to the carbs logged on the pump within 30 minutes, and
reports how far off each model was, per meal, per food item and over time.

It runs entirely on one laptop over a folder of photos. There is no phone app
and no glasses SDK yet. It describes past meals only: nothing here suggests a
dose, and the pump entry stays the record of truth.

## What's in it

| Part | Where | What it does |
|---|---|---|
| Capture sources | `src/glucoast/capture/` | Where photos come from. `folder` reads a folder copied off the phone. New sources (the glasses toolkit, the phone camera) implement one small interface. |
| Pre-processing | `src/glucoast/preprocess.py` | Groups photos into meals (10 minute gap), drops frames with a face, picks the sharpest of the rest, re-encodes it with all metadata (EXIF, GPS, device) stripped, and caps the long side at 1568 px. |
| Prompt | `src/glucoast/prompt.py` | One versioned prompt (`v1`). Per food: name, weight in grams first, then carb percentage, then carbs. The meal total is always the sum of the items; a low and high bound come with it. |
| Estimators | `src/glucoast/estimators/` | One adapter per backend behind the same interface: `claude` (Anthropic SDK), `gpt` (OpenAI SDK), `meta` (a Llama vision model on any OpenAI-compatible host), `local` (Ollama on this laptop). `fake` is for tests. |
| Store | `src/glucoast/store.py` | SQLite: `meal_events`, `meal_estimates` (model, prompt version, tokens, cost, latency), `estimate_items`, and `item_corrections`, a separate layer so fixes never overwrite what a model said. |
| Pump match | `src/glucoast/pump.py` | Reads `ts_utc` and `carbs_g` from the t1d-jepa 5-minute grid by path and pairs each meal with the closest carb entry within 30 minutes, one to one. |
| Scoring | `src/glucoast/scoring.py` | Per model: mean and median absolute error, bias, % error, % within 10 g, how often the low-high range held the logged carbs, latency, cost. Also by week, by meal tag, and per item from corrections. |

## Privacy

- This repo is public. Photos, frames, the database, reports, CGM and pump
  exports, the grid and keys never go in it. `.gitignore` blocks `data/`,
  `.env`, images and video, and data files (`*.csv`, `*.parquet`, `*.json`,
  `*.sqlite` and more), and `tests/test_repo_hygiene.py` fails if those rules
  stop covering them. Keep your photo folder outside the repo too, and run
  `git status` before each commit.
- The t1d-jepa repo stays separate; this one only reads its grid file.
- Only the cleaned frame leaves the laptop, and only to the cloud models you
  run. The `local` backend never leaves the machine.
- The face check uses OpenCV's bundled face models. It catches faces looking
  at or across the camera; it doesn't flag hands or arms, and it can miss a
  face that is small, turned away or half hidden. Look through
  `data/frames/` after your first run to check what was sent.

## Setup (macOS)

1. Python 3.11 or newer, then from the repo folder:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

2. Ollama for the local model. Install the app from ollama.com, or:

   ```sh
   brew install ollama
   ollama serve            # leave running in its own terminal (the app does this for you)
   ollama pull qwen3-vl:32b
   ollama pull qwen3-vl:8b   # faster fallback
   ```

   The 32B model needs roughly 20 GB of memory at Ollama's default
   quantization. For an 8-bit build, check the tags listed for qwen3-vl on
   ollama.com and set `GLUCOAST_OLLAMA_MODEL` to it. Ollama listens on
   127.0.0.1 only by default; leave it that way.

3. Keys and paths:

   ```sh
   cp .env.example .env
   ```

   Fill in `.env`:
   - `GLUCOAST_GRID_PATH`: full path to `processed/grid_5min.parquet` in your t1d-jepa folder.
   - `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `META_API_KEY`: one key per cloud model you want to run.
   - `GLUCOAST_GPT_MODEL` and `GLUCOAST_META_MODEL`: the vision models you want from those providers. The defaults are placeholders; check each provider's current model list.
   - `GLUCOAST_META_BASE_URL`: Meta's Llama API by default; any OpenAI-compatible host that serves a Llama vision model works (Together, Groq, Fireworks).
   - Optional `GLUCOAST_PRICE_*` values (USD per million tokens) to get cost per meal.

4. Check everything is ready:

   ```sh
   glucoast doctor
   ```

## Running it

Any meal photos work, from the phone's own camera now and from the glasses
later. iPhone HEIC files are read directly. Copy them into a folder outside the
repo, for example `~/glucoast-photos/`, keeping their original capture data:
in Photos on the Mac, select them and use File > Export > Export Unmodified
Original. Matching to the pump uses each photo's capture time; a photo without
one falls back to the file's modified time, which after copying is usually the
copy time, and the run prints a warning listing those photos. Then:

```sh
glucoast run ~/glucoast-photos --limit 3     # trial on the first 3 meals
glucoast run ~/glucoast-photos               # everything; re-runs skip finished work
glucoast report                              # tables in the terminal, saved under data/reports/
```

Useful options:

- `--backends claude,local` runs a subset. `--skip-unready` runs whichever models are ready.
- `--gap-minutes 10` sets how far apart two photos must be to count as separate meals.
- `--window 30` sets the pump match window in minutes. `glucoast match` re-runs matching on its own.
- `glucoast report --truth confirmed` scores against confirmed totals once those exist.

A failed call (network, refusal, unreadable answer) is stored with its error
and retried on the next run. A successful estimate for the same meal, model
and prompt version is never repeated.

### Recording corrections

Corrections are what make the per-item error tables work. They are stored
beside the model's answer, never over it.

```sh
glucoast show                        # latest meal, with item and estimate ids
glucoast correct 3fa2c1 weight_g 150 # that item really weighed 150 g
glucoast correct 3fa2c1 carb_pct 75
glucoast correct 9b10de invented     # that item wasn't on the plate
glucoast add-missing 55d499 "apple juice" 200 11   # a food the model missed
```

## Tests

```sh
pytest
```

Everything runs on generated plates and a made-up grid. No API calls, no real
data.

## Changing the prompt

Edit `src/glucoast/prompt.py` and bump `PROMPT_VERSION`. Old estimates keep
their version, the next run estimates every meal again under the new one, and
the report shows each version on its own row.
