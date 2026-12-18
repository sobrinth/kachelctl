# kachelctl: architecture documentation

Structured after [arc42](https://arc42.org). Decisions are recorded as ADRs in [`decisions/`](decisions/).

| # | Chapter |
|---|---|
| 1 | [Introduction and goals](chapters/01_introduction_and_goals.md) |
| 2 | [Architecture constraints](chapters/02_architecture_constraints.md) |
| 3 | [Context and scope](chapters/03_context_and_scope.md) |
| 4 | [Solution strategy and roadmap](chapters/04_solution_strategy.md) |
| 5 | [Building block view](chapters/05_building_block_view.md) |
| 6 | [Runtime view](chapters/06_runtime_view.md) |
| 7 | [Deployment view](chapters/07_deployment_view.md) |
| 8 | [Cross-cutting concepts](chapters/08_crosscutting_concepts.md) |
| 9 | [Architecture decisions](chapters/09_architecture_decisions.md) |
| 10 | [Quality requirements](chapters/10_quality_requirements.md) |
| 11 | [Risks and technical debt](chapters/11_risks_and_technical_debt.md) |
| 12 | [Glossary](chapters/12_glossary.md) |

Facts about llama.cpp in these documents were checked against master `e80a04c` (2026-12-14) when first written; later
additions name their own build and date. Anything not checked is marked *unverified*.
Research notes behind the decisions (prior art, the expert review) are summarised in chapter 4 and in the ADRs.
