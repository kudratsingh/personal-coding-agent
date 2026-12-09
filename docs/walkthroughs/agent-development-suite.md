# Static preflight for an independent agent development suite

The usual agent case registry binds authored repository files, public tests, evaluator-only
checks and reference edits to SHA-256 hashes. The suite preflight builds on that registry.
It checks that coverage tags agree with a case's edit shape and that the existing context planner
can display the authored targets. It follows each reference edit with the stock in-memory editor
and prompt builder, without importing or running the case.

Use five coverage tracks.

| Track | Minimum cases | Shape |
|---|---:|---|
| Python fundamentals | 6 | One implementation target |
| Debugging | 5 | One repair target |
| Repository inspection | 5 | One indirect target with candidates in multiple modules |
| Multi-function | 4 | Two distinct targets written in successive turns |
| Iterative repair | 4 | Two distinct targets, with public feedback designed to change after the first correction |

Each case keeps the existing development-only schema and adds
`provenance.independent_suite` with a `track`, a distinct `family` and an `authorship`
declaration of `independently-authored-development-only`. Test the required behavior and the
behavior that should remain unchanged separately. Multi-function cases should require both
edits. For iterative cases, author a public failure that exposes a second problem once the first
edit lands. Static preflight confirms the authored edit route with all public tests in view.
The ordinary sandbox validation and reference oracle must still confirm that route under actual
feedback and execution before scoring agents.

Keep populated suites and reports in a local ignored directory. Independently review the task
families and compare them with authorized local training and development sources before freezing.
The preflight catches duplicate family tags and canonical reference AST collisions within the
suite. An external overlap review and any remaining limitations belong in the private suite record.

```sh
uv run --locked python -m tools.agent_dev_run register --cases /local/ignored/cases
uv run --locked python -m tools.agent_dev_suite \
  --cases /local/ignored/cases --tokenizer /local/tokenizer.json
```

The second command prints the registry and tokenizer digests, coverage counts and per-case
static planning records. On failure it exits nonzero before publishing a record. Both commands
perform text processing only. Any later agent execution requires a separately approved bound
experiment and the existing sandbox checks.
