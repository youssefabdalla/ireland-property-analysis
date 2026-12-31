# Ireland Property Analysis — Implementation Plan

Last updated: 2026-12-29

This plan covers the next work: LLM explanations, single-record scoring, a
Streamlit demo, and a small AWS deployment with Terraform.

It is written in simple words so it is easy to follow later.

---

## 1. Goal

Build a small, trustworthy demo that can:

1. Explain in plain English why a flagged property record is unusual.
2. Let a user enter one property record and see if it is flagged or not.
3. Show the results in a Streamlit app.
4. Run on AWS with Terraform, at low cost, with no secrets or model weights
   in the GitHub repo.

The project rule stays the same: a detector flag is a **review signal**, not
proof of fraud, a bad sale, or a bad valuation.

---

## 2. Decisions already made

| Topic | Decision |
|---|---|
| Hosting | AWS App Runner |
| Model file | Load `models.joblib` from S3 (do not bake into the image) |
| LLM | AWS Bedrock only (no Hugging Face token, no Secrets Manager) |
| LLM client | `boto3` Bedrock Converse API + Pydantic (no `instructor`) |
| Explanation cache | `/tmp` + in-memory only (S3 stays read-only) |
| Demo access | Public (no login) |
| Terraform state | S3 backend from day one (native S3 locking, no DynamoDB) |
| Terraform version | >= 1.10 (needed for `use_lockfile = true`) |
| Deploy | Manual first, then GitHub Actions OIDC later |
| Container | One small Docker image for the Streamlit app |
| App Runner size | 1 vCPU / 2 GB RAM (benchmark locally first) |
| Data / index | S3 bucket (parquet + rules + metadata) |
| Vector database | Not needed for v1 |

---

## 3. What the codebase shows today

Facts checked in the repo:

- Pipeline commands: `download-raw`, `clean-properties`,
  `train-anomaly-models`, `detect-anomaly`, `run-property-pipeline`.
- `data/scored/scored_properties.json` has **52,848 rows**.
  - 51,287 rows have 0 flags.
  - 1,561 rows are flagged (2.95%): 1,193 vote-1, 253 vote-2, 111 vote-3,
    4 vote-4.
- File sizes:
  - `data/cleaned/cleaned_properties.parquet` = 1.92 MB
  - `data/scored/scored_properties.json` = 28.4 MB
  - `models/models.joblib` = 106.57 MB
- `explanations.py` already checks record ID, snapshot hash, cited fields,
  rule ID, detector flags, and vote count. It then writes a **template**
  explanation.
- `features.py` only reads a Parquet file. There is **no single-record**
  feature path.
- `detect-anomaly` does **not** check that the cleaned file matches the
  model's training hash.
- `pyproject.toml` has no `pydantic` or `boto3` yet.
- `.dockerignore` currently ignores `*.json` (this will drop
  `model_metadata.json` and test fixtures).
- `find_project_root()` runs at **import time** in `features.py`,
  `explanations.py`, `clean_data.py`, and `download_raw_data.py`. A slim
  Docker image without `pyproject.toml` will crash on import.
- `scored["explanation"]` mixes `None` and two dict shapes (`ok` and
  `insufficient_evidence`). Writing that directly to Parquet is fragile.
- `.gitignore` already ignores `data/`, `models/models.joblib`, and `.env`.
- CI runs Ruff + Pytest and `poetry check --lock`.
- Python range: 3.12 to 3.13.

---

## 4. Must fix before building new features

### 4.1 Date parsing bug (highest priority)- DONE

- ~~`ingestion.py` parses `Date of Sale (dd/mm/yyyy)` **without**
  `dayfirst=True`.~~
- ~~`features.py` uses `dayfirst=True`, but that does nothing on dates that
  were already parsed.~~
- ~~About **35.9% of rows** have ambiguous dates (`day <= 12` and
  `month <= 12`). The month distribution for those rows looks swapped.~~
- ~~This affects `month_sin` / `month_cos` features and the date shown to the
  LLM.~~

~~Fix:~~

~~1. Add `dayfirst=True` in `ingestion.py`.~~
~~2. Add a test: `01/03/2010` must become `2010-03-01`.~~
~~3. Re-clean, retrain, and rescore. The snapshot hash will change.~~

### 4.2 Snapshot check in `detect-anomaly` (DONE)

~~`run_pipeline.py` checks the cleaned hash before scoring, but standalone
`detect-anomaly` does not. Add a check against~~
~~`trained_on_cleaned_sha256` from `models/model_metadata.json`, or include
both hashes and return `insufficient_evidence` on mismatch.~~

### 4.3 Single-record feature path(DONE)

~~Refactor `features.py` into:~~

- ~~`build_features(records, artifacts)` — shared logic.~~
- ~~`get_features(file, artifacts)` — existing file path.~~
- ~~`get_record_features(record, artifacts)` — one record.~~

Unknown county or missing fields must return a structured `unscorable`
result with a reason, not raise or silently drop.

### 4.4 Scored output for the app(DONE)

#### 4.4.1
~~Remove JSON from the scored output and write only
`scored_properties.parquet` for the Streamlit app.~~

#### 4.4.2
~~Store the nested `explanation` column as a JSON-encoded string, or flatten
it into `explanation_status`, `explanation_text`, and `explanation_reason`.~~
~~Do not write mixed `None`/dict objects directly to Parquet.v

_Following are deffered till implementation is needed_
### 4.5 Lazy paths for Docker and S3

`find_project_root()` runs at import time and raises if `pyproject.toml` is
missing. Make default path resolution lazy, and allow an env var such as
`APP_DATA_DIR=/tmp/app-data` for S3-downloaded artifacts. This keeps the
slim Docker image working.

### 4.6 Thresholds in the evidence packet

`model_metadata.json` stores fitted detector thresholds, but `scoring.py`
does not output them. The evidence packet should include thresholds from
`model_metadata.json` so the LLM and UI have context for raw scores. Note
that scores are not comparable across detectors.

### 4.7 Rate limit for the public demo

Add a small in-memory per-session and global daily call cap before the
public demo goes live. This is about 15 lines of code and prevents surprise
Bedrock bills.

---

## 5. Implementation order

Do the steps in this order. Each step has a clear finish line.

### Step 0 — Fix the date bug and re-run the pipeline

- Fix `ingestion.py` date parsing.
- Add the date test.
- Re-clean, retrain, rescore.
- Commit the new `models/model_metadata.json` on purpose.
- Update `docs/ai/sources.md` to remove the date-parsing caveat.
- Re-verify example record `43882` after rescoring; it is a placeholder
  until then.

**Done when:** tests pass and the cleaned dates look correct.

### Step 1 — Single-record scoring (no LLM yet)

- Refactor `features.py` as in 4.3.
- Add `PropertyRecordInput` (Pydantic) and `score_record`.
- Add CLI `check-property --input-json record.json`.
- Add snapshot check from 4.2.
- Reject `price_per_sq_m <= 0`, `NaN`, or `inf` as `unscorable` before
  `np.log`.
- Accept ISO `YYYY-MM-DD` first; use `dayfirst=True` only for `dd/mm/yyyy`
  strings.
- Add tests: parity with batch scoring, unknown county, missing fields,
  date formats, raw vs cleaned input.

**Done when:** a known vote-4 record returns the same flags as the scored
JSON, and bad input returns `unscorable` with a reason.

### Step 2 — Evidence packet and reference stats

- Add `anomaly/evidence.py`:
  - `build_evidence_packet`
  - `load_rules`
  - `compute_reference_stats`
  - `load_scored_records`
- Include fitted thresholds from `model_metadata.json`.
- Normalize dates to ISO and decimals to readable numbers.
- Omit address and eircode by default.
- Add `--dry-run` to print the packet without calling an LLM.

**Done when:** `--dry-run` prints a clean packet and tests cover it.

### Step 3 — LLM explanation service (Bedrock only)

- Add dependencies: `pydantic`, `boto3`.
- Add `llm/schemas.py` (Pydantic input and output).
- Add `llm/providers.py`:
  - `ExplanationClient` protocol
  - `BedrockClient` using the Bedrock Converse API with tool use
  - `FakeClient` for tests
- Add `llm/service.py`: prompt, call, validate, cache.
- Add prompt file `docs/ai/prompts/explain_anomaly_v1.md`.
- Add CLI `explain-anomaly --record-id 43882`.
- Add cache keyed by `(snapshot_sha256, record_id, prompt_version, model_id)`
  in `/tmp` and memory only.
- Validate every cited field, detector, rule ID, caveat, and number.
- On failure: retry once, then return `insufficient_evidence`.
- Add the rate limit from 4.7.

**Done when:** a flagged record returns a validated explanation, invalid
LLM output never reaches the output, and CI uses `FakeClient` (no network).

### Step 4 — Streamlit app (local first)

Pages:

1. Home — what the app does and the review-signal caveat.
2. Flagged records — filter by vote band, county, year.
3. Record detail — fields, detector scores/flags, template explanation,
   optional LLM explanation.
4. Check a property — form for one record, calls `score_record`.
5. Data quality — row counts, vote distribution, snapshot hash, model
   metadata.

Notes:

- Load data with `st.cache_data`, models with `st.cache_resource`.
- Call the package in-process; no separate API for v1.
- Use `st.spinner` around LLM calls.
- Run locally against local files first.
- Use lazy paths / `APP_DATA_DIR` from 4.5.
- Bundle `docs/ai/anomaly_rules.md` in the image or pass `rules_file`
  explicitly everywhere.

**Done when:** all five pages work locally.

### Step 5 — Docker image

- Add a small `Dockerfile` for the Streamlit app.
- Fix `.dockerignore`: do not ignore `*.json` globally; allow
  `models/model_metadata.json` and test fixtures.
- Do not copy `data/`, `models/models.joblib`, or `.env` into the image.
- Bundle `docs/ai/anomaly_rules.md` (small tracked doc) or pass
  `rules_file` explicitly.
- Ensure `pyproject.toml` is present or paths are lazy (4.5).
- Run as a non-root user.
- Start command:
  `streamlit run app.py --server.port 8080 --server.address 0.0.0.0`.
- Health check: `/_stcore/health`.

**Done when:** `docker run` serves the app on port 8080.

### Step 6 — Terraform foundation

Layout:

```text
infra/
  main.tf        # provider, S3 backend, variables, outputs
  storage.tf     # app data S3 bucket
  registry.tf    # ECR repository
  apprunner.tf   # IAM roles, auto-scaling, App Runner service
```

Resources (about 10):

- S3 app data bucket + versioning + public access block + SSE.
- ECR repository.
- IAM role for App Runner instance: S3 read + Bedrock invoke.
- IAM role for App Runner access: ECR pull.
- App Runner auto-scaling config: min = max = 1.
- App Runner service: 1 vCPU / 2 GB RAM.
- Outputs: service URL, bucket name, ECR URL.

No Secrets Manager, no VPC, no ALB, no DynamoDB. S3 stays read-only for the
app; the explanation cache is `/tmp` + memory only.

Pin `required_version >= "1.10"` in `infra/main.tf` for `use_lockfile`.

Bootstrap the state bucket once with AWS CLI, then use:

```hcl
terraform {
  backend "s3" {
    bucket       = "<tf-state-bucket>"
    key          = "ireland-property-analysis/terraform.tfstate"
    region       = "eu-west-1"
    use_lockfile = true
  }
}
```

**Done when:** `terraform apply` is repeatable and state lives in S3.

### Step 7 — Manual deploy

1. Bootstrap state bucket.
2. `terraform apply -target=aws_ecr_repository` first.
3. Build and push the Streamlit image to ECR.
4. Upload to the data bucket:
   - `cleaned/cleaned_properties.parquet`
   - `scored/scored_properties.parquet`
   - `models/models.joblib`
   - `models/model_metadata.json`
   - `rules/anomaly_rules.md`
5. Full `terraform apply` (creates the App Runner access role and service).
6. Open the App Runner URL and verify.

**Done when:** the public URL loads data from S3 and explains a record.

### Step 8 — Evaluation and docs

- Add 20–30 golden cases in `tests/fixtures/explanation_cases.json`.
- Deterministic checks with `FakeClient`.
- Optional live eval script for pass rate and token usage.
- Update `README.md`, `docs/ai/anomaly_rules.md`, `docs/ai/sources.md`,
  `models/MODELS.md`.

**Done when:** `poetry run pytest` passes offline and docs match the code.

### Step 9 — GitHub Actions OIDC deploy (later)

- Add an OIDC role in Terraform.
- Add a workflow to build, push, and update App Runner.
- Keep manual deploy working as a fallback.

**Done when:** a merge to main deploys safely.

---

## 6. Order changes from the earlier plan

- **Date fix moved to Step 0.** It blocks correct explanations and correct
  single-record scoring.
- **Streamlit moved before AWS.** Build and test the app locally first.
- **Terraform can start in parallel with Steps 1–5.** S3, ECR, and IAM do
  not depend on app code. The App Runner service needs the image, so create
  it after Step 5.
- **ECS Fargate is dropped.** App Runner replaces it.
- **Secrets Manager is dropped.** Bedrock uses IAM, so no secret is needed.
- **Vector database is dropped for v1.** The "AI index" is the scored
  parquet plus the rule markdown in S3.

---

## 7. Jira mapping

### Keep and update

| Jira | Current title | What to change |
|---|---|---|
| SCRUM-36 | Create a small AWS foundation with Terraform | Scope to S3 + ECR + IAM + App Runner + S3 backend. No Secrets Manager. |
| SCRUM-40 | Host the Streamlit demo on AWS | Use App Runner. Load model/data from S3. |
| SCRUM-39 | Store AI index data and secrets on AWS | Narrow to S3 data/index only. No Secrets Manager. |
| SCRUM-22 | Containerize the property pipeline with Docker | Scope to the Streamlit image. Fix `.dockerignore`. |
| SCRUM-43 | Deploy the demo to AWS safely | Keep. Do after manual deploy. Use OIDC. |
| SCRUM-28 | AI 1: Collect trusted data and rule documents | Mostly done (`docs/ai/sources.md`, `anomaly_rules.md`). Mark done or close. |
| SCRUM-29 | AI 2: Define a clear data issue report | Use Pydantic schema for the explanation. |
| SCRUM-30 | AI 3: Test evidence-based explanations | Build the golden-case eval harness. |
| SCRUM-31 | AI 4: Show evidence-based explanations in the app | Add to the Streamlit record detail page. |
| SCRUM-32 | UI 1: Build a simple Streamlit demo home | Keep. |
| SCRUM-33 | UI 2: Run the pipeline and review data quality | Keep. Read from S3 in the app. |
| SCRUM-34 | UI 3: Show Irish property price trends | Keep, but lower priority than the anomaly pages. |
| SCRUM-35 | UI 4: Show pipeline and model health | Keep. Show snapshot hash and model metadata. |
| SCRUM-10 | Epic: AI help for explaining data problems | Keep. This is the headline epic. |
| SCRUM-7 | Epic: Demo app and charts | Keep. |
| SCRUM-9 | Epic: AWS deployment and operations | Keep. |
| SCRUM-8 | Epic: Machine learning and MLOps | Keep. |
| SCRUM-6 | Epic: Python data pipeline | Close or mark done. The pipeline exists. |

### Cancel or defer

| Jira | Current title | Recommendation |
|---|---|---|
| SCRUM-37 | Run the demo job on ECS Fargate | **Cancel.** App Runner replaces it. |
| SCRUM-38 | Create an EKS cluster with Terraform | **Cancel or defer.** Not needed. |
| SCRUM-44 | Epic: Kubernetes | **Cancel or defer.** Not needed. |
| SCRUM-25 | Run the crawler as a Kubernetes CronJob | **Defer.** |
| SCRUM-27 | Deploy scheduled jobs to Amazon EKS | **Defer.** |
| SCRUM-11 | Epic: Property databases | **Defer.** Not needed for v1. |
| SCRUM-16 | Define a PostGIS property schema | **Defer.** |
| SCRUM-17 | Add PostGIS distance and school-zone searches | **Defer.** |
| SCRUM-18 | Design DynamoDB alerts and application records | **Defer.** |
| SCRUM-19 | Add a combined PostgreSQL and DynamoDB layer | **Defer.** |
| SCRUM-24 | Build a scheduled data crawler | **Defer.** |
| SCRUM-26 | Recalculate property liveability scores | **Defer or cancel.** Not central. |
| SCRUM-21 | Track repeatable ML experiments | **Defer.** Nice to have, not blocking. |
| SCRUM-20 | Build and evaluate a local property anomaly baseline | **Mark done.** PyOD pipeline exists. |
| SCRUM-23 | Run the container pipeline on AWS | Already done / not needed. Leave as history. |

### New Jira tasks to create

| New task | Why |
|---|---|
| Fix date parsing bug and re-run pipeline | Blocks correct features and explanations. |
| Add single-record scoring and `check-property` CLI | Needed for the "check one property" feature. |
| Add snapshot-vs-model hash check in `detect-anomaly` | Prevents explaining a snapshot the model was not trained on. |
| Add evidence packet builder and reference stats | Grounds the LLM in real data. |
| Add Bedrock LLM explanation service with `boto3` Converse API + Pydantic | Core LLM feature. |
| Add `explain-anomaly` CLI and cache | Lets you explain one record and avoid repeat cost. |
| Add explanation evaluation cases | Tests that explanations are grounded. |
| Add Streamlit app pages | The demo UI. |
| Add Dockerfile for Streamlit and fix `.dockerignore` | Needed for App Runner. |
| Add Terraform S3 backend bootstrap and app stack | AWS foundation. |
| Write manual deploy runbook | Repeatable deploy steps. |
| Add scored parquet sidecar | Faster app loading than 28 MB JSON. |

---

## 8. Architecture

```mermaid
flowchart LR
  U[User browser] --> AR[App Runner<br/>Streamlit container]
  AR --> S3[(S3 bucket<br/>data + rules + model)]
  AR --> BR[Bedrock<br/>LLM]
  ECR[ECR<br/>container image] --> AR
```

- One container.
- One S3 bucket for app data.
- One S3 bucket for Terraform state (separate).
- No VPC, ALB, ECS cluster, OpenSearch, or vector DB.

---

## 9. S3 layout

```text
s3://<app-bucket>/
  cleaned/cleaned_properties.parquet
  scored/scored_properties.parquet
  models/models.joblib
  models/model_metadata.json
  rules/anomaly_rules.md
```

The app downloads these to `/tmp/app-data/` on first use and caches them in
memory. Lazy-load so the health check responds before the 106 MB model
download finishes. The explanation cache is `/tmp` + memory only; S3 stays
read-only. If you later want a persistent cache, use one JSON object per
key (`explanations/<key>.json`) and add scoped `s3:PutObject`.

---

## 10. Risks and things to watch

- **Bedrock model access** must be enabled manually in the AWS console for
  your region.
- **App Runner region availability** — confirm before choosing the region.
- **`.dockerignore` ignores `*.json`** — fix before building the image.
- **Date bug** — fix before deploy or the demo shows wrong dates.
- **Scored JSON is 28 MB** — use the parquet sidecar in the app.
- **Lazy loading** — required so the health check passes quickly.
- **Cost cap** — keep App Runner min = max = 1 on a public demo.
- **Public demo** — anyone can trigger LLM calls; add the rate limit from
  4.7 before going live.
- **No secrets in Terraform state** — Bedrock uses IAM, so there is no
  secret value to store.
- **Model version = S3 object version** — keep the model and data snapshot
  together.
- **Import-time paths** — `find_project_root()` must be lazy or
  `pyproject.toml` must be in the image.
- **Memory** — 1 vCPU / 2 GB RAM; benchmark locally before applying.
- **Terraform version** — pin `>= 1.10` for `use_lockfile`.
- **Parquet explanation column** — serialize as JSON string or flatten.

---

## 11. Open questions

1. Which AWS region? (Check App Runner + Bedrock model availability.)
2. Which Bedrock model ID?
3. Should the app show address/eircode? (Default: no.)
4. Should the Streamlit app read the 28 MB JSON or only the parquet sidecar?
   (Default: parquet.)

Decided: use `boto3` directly (no `instructor`), `/tmp` + memory cache only,
and add the rate limit before the public demo.
