# M5.10 Model Artifacts

## Lifecycle

After a persisted M5.9 human selection resumes the LangGraph workflow, the
`final_training` node validates that selection against its completed candidate
run and the experiment's current approved plan. It reloads the original dataset
from its persisted dataset reference and checks the stored SHA-256 identity.
The selected registered estimator and persisted preprocessing configuration are
then reconstructed as one scikit-learn pipeline and fitted on all eligible rows.
No new test split is made; candidate test metrics remain unchanged and are not
recomputed as final-training metrics.

The fitted pipeline is serialized as a `.pkl` file, loaded again, checked for
its expected pipeline/model structure, smoke-tested for prediction, and hashed.
Only after verification are the final run and artifact marked completed/verified
in PostgreSQL. PostgreSQL stores metadata and a private storage reference, not
the model binary.

## Storage configuration

Set `ARTIFACT_STORAGE_DIR` to select the artifact directory. The default is
`data/artifacts` relative to the project root. Keep this directory private and
back it up alongside the database. API responses never return the filesystem
path.

## API

- `GET /api/v1/experiments/{experiment_id}/artifact` returns the current
  selection's generation status and public metadata. Before generation it
  returns `status: "not_started"`.
- `POST /api/v1/experiments/{experiment_id}/artifact/retry` resumes only the
  final-training LangGraph node, using the persisted human selection. It does
  not re-run candidate training, ranking, or the Advisor.
- `GET /api/v1/artifacts/{artifact_id}/download` streams a verified artifact
  after checking its experiment, run and current-selection ownership, file size,
  and SHA-256 checksum.

The metadata response includes artifact, final-run and selection IDs, type,
filename, format, byte size, checksum (only when verified), creation time and a
failure message when available. It omits the private storage URI and internal
configuration.

## Retry and recovery

One artifact record and deterministic final-run ID are associated with each
selection. PostgreSQL advisory locking serializes concurrent generation across
workers; a unique selection index is the persistence backstop. Generation writes
to a temporary file and atomically replaces the target. A retry reuses an
existing artifact only when its configuration hash, checksum, pipeline shape
and prediction smoke test pass. Incomplete files are removed and failed
generation can be retried without re-running earlier workflow stages. A new
human selection revision gets its own artifact identity; a selection cannot be
revised after final training has started.
