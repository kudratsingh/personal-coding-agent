# Feedback-conditioned repair contrasts

Prepare local development candidates with `tools.prepare_agent_repair_contrasts`.
Each pair shares the task, repository state, shown snippets and preceding
mistake. Two different public observations are paired with two different
single-function replacements. The previous action is recorded even if it
changed no AST. Only the new function reply contributes to SFT loss.

The builder checks that all prompt blocks survive, both replies fit and route
through the normal edit parser, and the pair has distinct proposed targets.
The preparation request sets minimum family and workflow counts and a maximum
number of rows per identifier-canonicalized AST shape.

The output uses a candidate record schema that the SFT row loader rejects.
Before admission, independently
verify the previous error and both repairs against the case contracts. Run
public, correctness and preservation checks on the intended repair. Cross
the repairs and require each to fail the other's correctness checks so a
single generic answer could not fit both. Apply the training and development
family boundaries before proposing a training mixture. Repository fixtures
and approval evidence stay outside Git.
