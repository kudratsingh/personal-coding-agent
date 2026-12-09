# Data admission for a one-pass continuation

The [rehearsal builder](rehearsal-data.md) records selected documents, token
shards and source provenance. A continuation also needs to exclude documents
from the parent run and preserve its validation and benchmark separation.
`tools.continuation_data` provides two offline checks against local metadata
and already prepared shards. Both commands bind the input plan to an exact
SHA-256. Their JSON goes to standard output. Neither command acquires data.

## Check a source listing

```sh
uv run --locked python -m tools.continuation_data source-plan \
  --plan private/example/source-plan.json --plan-sha256 <sha256>
```

The `continuation-source-plan-v1` object has `kind`, `max_bytes` and
`sources`. Each source declares `domain` (`web` or `python`), `dataset`, a
40-character immutable `revision`, `files`, and `rights`. File entries have
relative `path`, exact `size_bytes` and content `sha256`. The tool adds the
container sizes and rejects over-budget, missing-domain or duplicate listings.

Capture each source's rights review before any acquisition. The `rights`
entry contains `checked_on` (ISO date), `terms_sha256`,
`owner_approval_sha256`, and `attribution`. A web source declares
`license: "ODC-By-1.0"` under this policy. A Python source instead supplies
`opt_out_sha256` for the separately reviewed removal snapshot. These metadata
fields preserve the inputs to a rights decision. The tool checks consistency
of the references and relies on the owner's rights review for their meaning.

## Verify an extension

After separately authorized data preparation, create the input plan and run:

```sh
uv run --locked python -m tools.continuation_data admit \
  --input-root private/example --plan private/example/admission-plan.json \
  --plan-sha256 <sha256>
```

The `continuation-data-plan-v1` object contains:

| Field | Meaning |
| --- | --- |
| `kind`, `fingerprint_policy` | Use `continuation-data-plan-v1` and `continuation-fingerprint-v1` |
| `parent_checkpoint_sha256` | Exact frozen parent checkpoint |
| `tokenizer_sha256`, `tokenizer_identity`, `vocab_size`, `bos_id` | File hash, logical identity, vocabulary and start token |
| `order_seed`, `tokens` | Nonnegative one-pass order seed and positive integer `web` and `python` quotas, including BOS |
| `source_plan`, `removal_snapshot`, `contamination_receipt` | Local relative path and SHA-256 objects for the reviewed input records |
| `prior`, `protected`, `candidates` | Local relative path, SHA-256 and exact row count for fingerprint JSONL files |
| `shards` | Ordered descriptors containing `domain`, relative `path`, `sha256`, `manifest_sha256` and `tokens` |

Populate the prior list with fingerprints from every full source document used
by the verified parent, including cut documents. Use the parent build's
document provenance to join the verified source rows and compute full
fingerprints. Compute them before cutting. The protected list contains
`scope` and `fingerprint` per row, with coverage of `validation`,
`development` and `benchmark`. Use authorized fingerprint evidence where
source access is restricted. The admission check takes fingerprints as input
and never opens a sealed split.

The fingerprint fields are `content_sha256`, `tokens_sha256`,
`normalized_sha256`, `ast_sha256` and `simhash64`.
`scratchcoder.data.continuation.fingerprint` computes them from local source
text and a full encoded-token digest. It uses case-folded Unicode-normalized
text, an exact parsed Python AST where applicable, and a 64-bit SimHash of
five-word shingles. The index queries four non-overlapping 16-bit bands and
verifies Hamming distance at most three. Its SQLite database is temporary.
The scope check catches exact content, encoded token, normalized text,
structural and near-document matches. Short documents have exact and
normalized signals even when they cannot form shingles. These checks cover
the supplied manifests and are conservative overlap signals. Exact parser
trees and document-level SimHash have limited coverage of paraphrases,
identifier renames and embedded fragments.

Each candidate row is in shard order. It has `fingerprint`, `domain`,
`source_sha256` and `source_row`, `license_basis`, `license_ids`,
`repository`, `repo_path`, `tokens`, `full_tokens` and
`shard_tokens_sha256`. Record a license basis of `header` or
`repository_metadata` for Python and `dataset_terms` for web. The local
`continuation-removals-v1` snapshot contains `kind`, `repositories` and
`owners` and must match the hash approved for the Python sources. Repository
and owner comparisons are case-insensitive. The raw-source classification,
including an explicit header's precedence, belongs to source review.
Each container hash and source row number may appear only once, even when two
entries have different fingerprints. Before real admission, verify the join
from each candidate source row to its full-document fingerprints and confirm
that the prior fingerprints cover all admitted Run B documents.

Before admission, obtain a separate
`continuation-contamination-receipt-v1` with `kind`, `candidate_sha256`,
`fingerprints_sha256`, `scopes`, `status` and `unresolved`. It binds the
exact candidate and protected fingerprints lists and declares the three
protected scopes in the order above. Attest `status: "passed"` and
`unresolved: 0` only after the existing fragment-level contamination
screens and authorized integrity evidence clear those candidates. A missing
or mismatched receipt blocks admission.

The final check reopens every shard and sidecar and compares each document's
token digest, order and count with its candidate row. It enforces the
domain quotas, rejects any earlier-corpus, protected or within-extension
match, and only accepts a cut at the final token of a domain. It emits the
parent and tokenizer identities, exact shard hashes, and the one-pass order
and multiset digests for the continuation worker. The screen digest binds the
source plan, removal snapshot, prior and protected lists, candidate list and
contamination receipt under the named fingerprint policy. Verification needs
read-only immutable inputs and working disk for the temporary fingerprint
index. Run the synthetic reference tests with
`uv run --locked pytest tests/test_continuation_data.py`.
