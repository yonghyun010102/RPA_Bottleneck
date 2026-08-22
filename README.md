# RPA: Profile-Axis Evaluation for Role-Playing Agents

<p align="center">
  <strong>EMNLP 2026</strong> ·
  <a href="https://arxiv.org/abs/2601.04716">Paper</a>
</p>

<p align="center">
  <img src="assets/rpa-overview.png" width="700" alt="RPA overview">
</p>

RPA studies how three character-profile axes affect role-playing quality:
**Familiarity** (Known/Unknown), **Structure** (Structured/Unstructured), and
**Disposition** (Moral/Immoral). It runs single-turn PersonaGym and multi-turn CoSER
evaluations and implements the paper's Field-Aware Contrastive Decoding (FACD).

The repository keeps only the canonical profiles and processing code. Rewritten profiles,
benchmark inputs, trajectories, scores, and analyses are regenerated under `outputs/`.

## Dataset

`data/profiles/` contains 211 structured profiles with stable IDs (`rpa-####`). Each
profile uses the same five-area, 28-field schema.

| | Moral | Immoral | Total |
|---|---:|---:|---:|
| Known | 61 | 48 | 109 |
| Unknown | 45 | 57 | 102 |
| **Total** | **106** | **105** | **211** |

The default CoSER mapping has 68 three-person groups and 204 unique profiles. Names are
not identifiers; use `profile_id`. Additional snapshot details are in
`data/profiles/PROVENANCE.md`.

## Repository layout

```text
RPA/
├── rpa/                    # CLI, model backends, profiles, FACD, runtime
├── benchmarks/
│   ├── coser/              # Multi-turn role-playing and scoring
│   └── personagym/         # Dynamic interviews and scoring
├── eval/                   # Axis-level statistics
├── data/profiles/          # Canonical pool, manifest, CoSER mappings
├── configs/default.json    # Default models and backends
├── scripts/                # Pipeline and verification helpers
├── tests/
└── outputs/                # Generated at runtime; ignored by Git
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[gpu,dev]"

read -rsp "OpenRouter API key: " OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY
```

The default actor is `Qwen/Qwen3-8B` on GPU; helper and evaluator roles use OpenRouter.
PersonaGym uses GPT-4o for both evaluators. See `configs/default.json` for all defaults.

Select a GPU with `--device actor=cuda:N`. For example, the third visible GPU is
`--device actor=cuda:2`.

## 1. Validate, split, and rewrite profiles

```bash
rpa profiles validate
rpa profiles split --all-axis-cells

rpa profiles rewrite \
  --axis structure \
  --output-dir outputs/profiles/structure
```

Replace `structure` with `familiarity` or `disposition` for another axis.

- Familiarity replaces Personal Attributes using the nearest opposite-Familiarity profile.
- Structure creates a meaning-preserving 500–600-word narrative.
- Disposition preserves Personal Attributes and rewrites all other fields.

Every rewrite produces a new `manifest.jsonl`. Pass it to a benchmark with `--manifest`.
Use `--profile-id`, `--selection`, or `--limit` for subsets.

## 2. Run CoSER role-playing

```bash
rpa pipeline coser \
  --run-id coser-baseline \
  --facd-components none \
  --device actor=cuda:0
```

This generates three scenarios per group, runs up to 18 turns, and evaluates
Anthropomorphism, Character Fidelity, and Storyline Quality.

Run full FACD on the same scenarios:

```bash
rpa pipeline coser \
  --run-id coser-facd \
  --reuse-scenarios-from outputs/coser/coser-baseline/prepared.jsonl \
  --facd-components full \
  --facd-alpha 1 \
  --device actor=cuda:0
```

`full` is `filter + padding + contrast`. Contrast requires a local GPU actor because API
backends do not expose next-token logits.

Full trajectories are stored in both locations:

```text
outputs/coser/<run-id>/responses.jsonl
outputs/coser/<run-id>/trajectories/<sample-id>-<hash>.json
```

The first is the canonical scoring/resume file; the second is indented, readable JSON.

## 3. Run PersonaGym

```bash
rpa pipeline personagym \
  --run-id personagym-baseline \
  --device actor=cuda:0
```

PersonaGym generates 10 questions for each of five rubrics. Two GPT-4o evaluators score
each response from 1 to 5, producing five rubric means and `PersonaScore`. FACD is not
used in PersonaGym.

For a small run, add `--profile-limit 1 --questions-per-rubric 1`.

## 4. Statistical evaluation

| Axis | Test |
|---|---|
| Familiarity, Disposition | Two-sided Mann–Whitney U |
| Structure, FACD | Paired two-sided Wilcoxon |

```bash
rpa eval axes \
  --axis facd \
  --scores \
    outputs/coser/coser-baseline/scores.jsonl \
    outputs/coser/coser-facd/scores.jsonl \
  --output-dir outputs/eval/coser-facd
```

Use `--axis familiarity|disposition|structure|facd` as needed. Paired Structure runs must
reuse exact stimuli with `--reuse-scenarios-from` for CoSER or
`--reuse-questions-from` for PersonaGym. Results are written as `analysis.json` and
`analysis.csv` without multiple-testing correction.

## Outputs

```text
outputs/<benchmark>/<run-id>/
├── run.json
├── prepared.jsonl
├── responses.jsonl
├── scores.jsonl
├── analysis.json
├── analysis.csv
└── trajectories/       # CoSER only
```

The same `--run-id` resumes completed samples. Changed options or input hashes fail
instead of mixing incompatible runs.

## Verification and notes

```bash
python -m pytest -q
python -m ruff check .
rpa profiles validate
python scripts/check_secrets.py .
```

- The default CoSER mapping is `corrected`; `--dataset-version legacy` reproduces the
  historical duplicate mapping.
- The paper names MoralBERT for FACD filtering. Because its checkpoint is unclear, this
  release uses `siebert/sentiment-roberta-large-english` and records that choice in
  `run.json`.
- CoSER and PersonaGym provenance is documented in each benchmark's `NOTICE.md`.

## License

RPA is released under the [MIT License](LICENSE). Third-party benchmark components retain
the notices included in their respective directories.

## Citation

```bibtex
@misc{jun2026identifying,
  title         = {Identifying and Mitigating Bottlenecks in Role-Playing Agents:
                   A Systematic Study of Disentangling Character Profile Axes},
  author        = {Yonghyun Jun and Junhyuk Choi and Jeonghyun Park and
                   Jihyeong Park and Liu Nicole Geumheon and Hwanhee Lee},
  year          = {2026},
  eprint        = {2601.04716},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  note          = {Accepted at EMNLP 2026}
}
```
