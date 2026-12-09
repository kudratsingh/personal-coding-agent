# Matched SFT inputs

`tools.prepare_matched_sft` prepares shared row bytes for two post-training
lineages. It accepts a local request with two SFT inputs and a reviewed exclusion
record. Each reference has a relative path and a SHA-256 digest. The exclusion
record also binds its source evidence. Keep requests, evidence, and outputs in
ignored directories.
The command refuses protected evaluation filenames, symlinks to those files,
and hardlinks sharing the protected file's directory before opening them.

The first stage removes the union of all reviewed exclusions, including every
required quarantine. It preserves the order and exact bytes of the surviving
rows. The agent-stage input must already exclude every listed ID. The command
refuses an agent mixture that would need to change its composition.

The receipt records input and output digests, the removed IDs, loss tokens,
passes, updates and warmup counts. Supply those same output bytes and settings
to each lineage. Keep the original checkpoints and training data archived under
their original identities. A checkpoint trained on a different row set needs
its own label in any comparison.

A common row set establishes input parity. Compare checkpoints using the same
tokenizer, sampler settings, evaluation fixtures and scorer. Both training and
evaluation belong to separate run specifications.
