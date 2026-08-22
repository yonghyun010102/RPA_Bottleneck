# PersonaGym provenance

The task definitions, setting pool, prompt structure, and rubric criteria in
this directory are adapted from the local copy of **PersonaGym: Evaluating
Persona Agents and LLMs** by Vinay Samuel et al. The upstream materials are
licensed under the MIT License; a copy is retained in `LICENSE`.
Official source: https://github.com/vsamuel2003/PersonaGym

The RPA integration replaces provider-specific calls with dependency-injected
text generators, uses JSON output validation, and implements the paper's two
independent evaluator ensemble. It supports dynamic interviews only.

For paired structure-axis runs, `reuse_personagym_questions` accepts a
successful interview JSONL artifact and a target profile manifest. It reuses
the exact selected settings, five rubric task names, question order, question
IDs, and question text, but regenerates every actor answer from the target
profile. The CLI exposes this protocol as `--reuse-questions-from` on
PersonaGym `run` and `pipeline`; setting and question generators are not called
in that mode. Pair and input fingerprints make changed stimuli, profiles, or
actor generation options explicit resume collisions.
