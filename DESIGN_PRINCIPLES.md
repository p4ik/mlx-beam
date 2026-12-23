# Design principles

These principles guide every change to mlx-beam. A change that conflicts with one is reworked, not merged.

1. **Building blocks, not model code.** beam aims to serve as many models as possible, without code for individual models. When a model brings something new, it becomes a building block that is named after its capability and that other models can use. What really concerns only one model goes into that model's file or recipe, not as a special case in code that all models use.
2. **Reference models, not one-off tests.** beam is verified on reference models: together they cover every form and are tested in the acceptance run on the reference models. When a new form arrives, a reference model for it is added.
3. **Lean base package.** `mlx-beam` contains only what operation needs: text path, cache and API. Everything else, such as images, audio or conversion, is an extra in its own package. `mlx-beam` runs without any extra and depends on none.
4. **Options serve operation.** The base package offers options only for what is set in operation. Tools for measuring and testing belong in the tests or in the lab extra.
5. **No silent fallback.** beam does exactly what is explicitly requested. If it cannot, it does not start, or it rejects the request and gives the reason; it never silently delivers something else.
6. **Automatic modes are visible.** An automatic mode such as `--exact-verify auto` picks the best option that works and reports its choice in `/health` and in the log.
7. **Startup only prepares.** At startup beam loads and compiles. What the model or the code already determines, it reads from the manifest, the configuration or the code instead of finding it out through trial runs. What depends on the machine, beam measures in operation from the work it does anyway, not through extra trial runs.
8. **Checking is the job of the tests.** Whether beam computes correctly and accurately is checked by the tests and the acceptance run, not by beam in operation. Whatever fails their rules is a bug; it is fixed, not worked around with a special rule in the code.
9. **The reference decides.** Where a model has a reference implementation by its authors, usually in Transformers, beam computes as it does. A deviation needs a strong reason, stated in the code and in the pull request.
10. **Forcing keeps units whole.** Where beam forces what a model writes, such as the end of a reasoning block at its budget, it does so only between whole units: a character, a marker, a call. A unit the model has begun is finished first.
11. **Imports point down.** beam is built in layers: start, API, prompt, engine, models, foundation. A module uses its own layer and the layers below it, never a layer above it. CI checks the order.
