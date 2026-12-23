# Fexillon Machinery Doc Query CLI — Implementation Plan

## Context

Fexillon technicians currently search hundreds of machinery PDFs by hand to find procedures, risking missed safety/business-impact warnings. This project builds a Rust CLI that ingests a directory of PDFs into a local Qdrant vector store (via Azure OpenAI embeddings) and answers natural-language procedure questions with step-by-step, source-cited, inline-warning answers generated via Azure OpenAI — all data staying inside Fexillon's Azure tenant and local Docker infrastructure.

**Current repo state:** greenfield. `Cargo.toml` has the 6 PRD-specified dependencies declared (no feature flags set yet); `src/main.rs` is the unmodified `cargo new` "Hello, world!" stub; nothing else exists (no config, no Docker, no tests, no CI). Only a 1-line `README.md` is actually committed to git — `Cargo.toml`, `Cargo.lock`, `.gitignore`, and `src/` are untracked, on-disk work.

**Decisions confirmed with the user:**
- Add well-justified supporting crates beyond the PRD's 6 (error handling, config, retries, testing) rather than hand-rolling everything.
- Include a GitHub Actions CI workflow running the full test suite (Docker is available by default on GitHub-hosted runners, so the testcontainers-based Qdrant tests work unmodified).

Everything below reflects those two decisions and is otherwise based on verified behavior of the exact pinned crate versions (checked against docs.rs/crates.io/Microsoft Learn — not assumed).

---

## Architecture

### Module layout

Lib+bin split — `src/lib.rs` holds all real logic (testable without spawning a process); `src/main.rs` is a thin shell that parses CLI args, initializes tracing, dispatches, and maps errors to exit codes.

```
Cargo.toml
docker-compose.yml
.env.example
.github/workflows/ci.yml
src/
  main.rs
  lib.rs                   — `pub mod` wiring
  cli.rs                   — clap derive: Cli, Commands{Ingest,Query,Doctor,Serve}, ConnectionArgs (flattened); prints what app returns
  app.rs                   — App: connect once, ask (Asked: an Answer or the passages), doctor; shared by the CLI and the web server
  config.rs                — AppConfig, ConfigError, validation, redacted Debug impl
  chunk.rs                 — Chunk, RetrievedChunk, chunking algorithm, ChunkOptions
  pdf/
    mod.rs
    extract.rs              — wraps pdf-extract, PdfExtractionError
    drawings.rs             — pages_with_drawings: does a page have a drawing larger than an icon
    figures.rs              — manual_steps: the numbered steps of a page and the figure below each; figure_box: where a figure is
    page_image.rs           — page_as_webp: draws one page with hayro, in two sizes; figure_as_webp: only one figure of it
  vector_store/
    mod.rs
    qdrant.rs                — QdrantStore (connect / create-or-validate collection / upsert / search), deterministic point-ID derivation, QdrantStoreError
  ai/
    mod.rs
    provider.rs               — EmbeddingProvider + ChatProvider traits (native async-fn-in-trait), ProviderError, the `Provider` enum that picks Azure or hash at runtime (async fns in traits are not object-safe)
    azure_provider.rs          — AzureOpenAiProvider: the embeddings (batching, ordering and size checks, per-request timeout, retry policy)
    azure_chat.rs              — AzureChatProvider: its own Client<AzureConfig> for the chat deployment; the structured-output request; a refusal, a cut-off answer and a content-filter block become ProviderError variants
    retry.rs                   — retry() helper: exponential backoff, the caller decides which errors are transient
    schema.rs                  — StructuredAnswer/Step (schemars derives the strict-mode JSON Schema from them) and parse_answer
    prompt.rs                  — system/user message construction
  answer.rs                 — Answer/AnswerStep/Source and check_citations: citations checked against the chunks that were sent, warnings the model left out added
  warnings.rs               — find_warnings (the warnings of a passage) and carries (does a step carry one)
  ingest.rs                 — orchestration: walk dir → extract → chunk → batch-embed → upsert; IngestSummary (partial-failure tolerant)
  query.rs                   — orchestration: embed question → Qdrant search (run); prompt → chat → parse → check citations (answer_from_chunks)
  render.rs                   — ranked chunks and Answer → CLI text (pure functions, no AI/network knowledge)
  doctor.rs                    — connectivity-check command
  web/
    mod.rs                     — router (/, /ask, /upload, /status, /status/check, /health, /assets, /docs, /page-images), AppState, serve(), the ask time limit, request logs
    upload.rs                  — Add manuals: multipart upload into --docs-dir, saved_name (bare .pdf names), App::ingest, one upload at a time
    step_figures.rs            — figures_of_steps: which numbered step of the manual an answer step was written from, and so its figure
    views.rs                   — what the pages show (AnswerView, ReportView) and the askama template structs
    docs.rs                    — --docs-dir: doc_href (per-segment percent-encoding), PDF-only ServeDir
    page_images.rs             — /page-images/<file>?page=&size= or &figure=: a page, or one figure of it, as an image, with a cache, a limit on pages drawn at once and a time limit; which cited pages have a drawing
templates/                      — askama: base.html, ask.html, _answer.html, status.html, _report.html, upload.html, _upload.html
assets/htmx.min.js              — htmx 2.0.11, baked into the binary
tests/
  fixtures/pdfs/                — checked-in tiny generated PDFs
  common/mod.rs                   — shared helpers: the throwaway Qdrant container, a Qdrant client
  common/azure.rs                 — the mock Azure (wiremock): hash-provider embeddings, prepared chat answers
  qdrant_integration.rs
  cli_e2e.rs
  answer_e2e.rs                   — the real binary with a mock Azure (wiremock) and the Qdrant container
  doctor_e2e.rs                   — doctor against the Qdrant container and a mock Azure
  app_e2e.rs                      — App against the Qdrant container
  web_e2e.rs                      — the web routes (no socket) against the Qdrant container and a mock Azure
  serve_e2e.rs                    — the real `serve` binary over HTTP: startup errors, --docs-dir, the time limit, logs, Ctrl-C
examples/
  gen_fixture_pdfs.rs          — one-off generator for tests/fixtures/pdfs/*.pdf (not run by `cargo test`)
```

**Error handling:** modules below the orchestration layer (`config`, `pdf::extract`, `vector_store::qdrant`, `ai::provider`) use `thiserror`-derived enums with precise, matchable variants. `ingest.rs`/`query.rs`/`doctor.rs`/`main.rs` work in `anyhow::Result<T>` with `.context(...)`. `main()` prints `eprintln!("Error: {e:#}")` (full context chain) and exits 1 — no panics/backtraces for expected failure modes.

**Why `vector_store::qdrant` is a concrete struct but `ai::provider` is a trait:** the PRD's swappability requirement is scoped explicitly to the AI provider ("only Azure OpenAI is implemented now" but "architecture should allow future swappability"); Qdrant-via-Docker is a hard constraint, not something meant to flex. Both provider traits use native `async fn` in traits (stable in current Rust, no `async-trait` crate needed) since the concrete provider is chosen once at the composition root in `main.rs` — no `dyn` trait objects needed.

### Config & secrets

Precedence, entirely via clap's native mechanisms (no custom precedence code): `.env` file (via `dotenvy::dotenv().ok()`, non-fatal if absent) → populates process env → clap's `env` feature reads env vars as flag fallbacks → explicit CLI flags win.

Connection settings live in one flattened `ConnectionArgs` struct shared by `ingest`/`query`/`doctor` (endpoint, API key, API version, embedding deployment, chat deployment, Qdrant URL/API key/collection, embedding dimensions). Required fields are `Option<String>` at the clap layer on purpose — a separate `AppConfig::try_from(ConnectionArgs) -> Result<AppConfig, ConfigError>` validation step produces actionable errors ("set AZURE_OPENAI_API_KEY, add it to .env, or pass --azure-openai-api-key") instead of clap's generic "required argument missing." `url` crate validates the two URLs at config-load time. `AppConfig` gets a hand-written `Debug` impl redacting both API keys.

`AZURE_OPENAI_API_VERSION` defaults to `2024-08-01-preview` — verified as the first version supporting `response_format: json_schema`, which the response-generation design (below) depends on.

`.env.example` is checked in (documents every var, including that Azure "deployment name" ≠ model name); `.env` itself is gitignored.

### Chunking

Input comes from `pdf_extract::extract_text_by_pages` (page-tagged, needed for citation). Default **1500 chars/chunk, 200 char overlap**, character- not token-based (avoids a BPE-tokenizer dependency; 1500 chars ≈ 300–400 tokens, well under embedding input limits). Boundary heuristic scans backward from the target cut point for a paragraph break, then a sentence end, else hard-cuts — specifically so a `WARNING:`/`CAUTION:` line doesn't get severed from the step it modifies. Cuts happen on `char` boundaries (never byte offsets) so multi-byte characters (`°`, `µ`) can't cause a panic. Blank/image-only pages are skipped and logged via `tracing::warn!` rather than silently producing zero chunks.

Payload metadata per chunk: `source_file` (path relative to `--input-dir`, for portability), `page_number`, `chunk_index` (monotonic per file), `text`, `ingested_at`.

### Qdrant collection schema

- Vector size: config-driven, default **1536**, paired with **`text-embedding-3-small`** as the recommended embedding deployment (better quality than legacy `ada-002` at the same dimensionality/cost; `-3-large`'s 3072 dims is unjustified for this scope). Nothing in the code hardcodes 1536.
- Distance metric: `Cosine` (standard for OpenAI-family embeddings).
- **Point IDs are deterministic, not random:** `Uuid::new_v5(NAMESPACE, "{source_file}#{chunk_index}")`. This is required, not stylistic — Qdrant only accepts u64 or UUID-format point IDs, so an arbitrary hash string would be rejected. Deterministic IDs mean re-running `ingest` on the same directory **upserts in place instead of duplicating points**.
- Collection creation is idempotent: create if absent; if present, validate its vector size matches configured `embedding_dimensions` and fail with a clear `VectorSizeMismatch` error before attempting any upsert.
- Known, deliberately-unsolved limitation: changing chunk size/overlap between runs can change a file's chunk count and orphan stale points from a previous run. `ingest --recreate-collection` (drop + recreate) is the documented escape hatch rather than building point-diffing/GC.
- Batched upsert (100 points/call), not one call per point.

### AI response generation

**Decision: Azure OpenAI structured outputs (`response_format: json_schema`, `strict: true`), not function/tool calling.** Verified available in `async-openai` 0.41.3 (`types::chat::ResponseFormatJsonSchema`) and Azure OpenAI (API version ≥ `2024-08-01-preview`, `gpt-4o-2024-08-06`+/`gpt-4.1`/`gpt-5` family). Reasoning:
1. We want the model's answer to *already be* the structured object — tool calling is semantically for "the model decides to invoke an action," the wrong fit here.
2. Strict mode uses constrained decoding: the response is guaranteed schema-valid, eliminating brittle prompt-engineered-Markdown parsing.
3. Modeling `warnings: string[]` as a field **on each step object** (not a separate top-level list) makes "warnings woven into the relevant step" — the PRD's explicit requirement — a structural guarantee the renderer just reads off.
4. Tradeoff: Azure's strict-mode schema subset forbids `additionalProperties: true` (must be `false` everywhere), requires every property in `required`, and forbids string/number/array validation keywords. The schema is designed around these constraints from the start, with a unit test (below) guarding against future violations.

Schema shape (`ai/schema.rs`): the Rust types `StructuredAnswer` and `Step` are the single source of truth, and the schema is derived from them with `schemars` (draft 2020-12, subschemas inlined, no `$schema`, `format` removed, `additionalProperties: false` through `deny_unknown_fields`). Top level `{ summary, unable_to_answer, steps[] }`; each step `{ instruction, warnings[], source_indices[] }`. There is no `step_number` and no `sources[]`: steps are numbered from array order, and the model only gives passage numbers. The program fills in file and page from the chunks it sent, so the model cannot invent a file name or a page, and every citation that is printed maps to a chunk that was sent. `source_indices` are `i64`, so that a stray 0 or a negative number parses and is dropped by the citation check instead of failing the whole reply.

`unable_to_answer` (with `steps: []`) is a deliberate safety feature — the system prompt instructs the model to use it rather than hallucinate a procedure when retrieved chunks don't cover the question, directly serving the PRD's concern about missing critical warnings via a confidently-wrong answer. The renderer numbers the steps from array order.

Two `Client<AzureConfig>` instances are required (not one) — `AzureConfig` binds one deployment ID per client and Azure's URL scheme is per-deployment, so chat has its own provider: `AzureChatProvider` (`ai/azure_chat.rs`) next to `AzureOpenAiProvider` for the embeddings. Both are built the same way, from the endpoint, key, API version and deployment, with a default retry policy and request timeout that `with_retry_policy` and `with_request_timeout` replace from `--max-attempts` and `--request-timeout-secs` (`build_provider`, `build_chat_provider`). The chat request sends no `temperature`, `max_tokens` or `max_completion_tokens`: reasoning models reject the first two, and API version `2024-08-01-preview` does not know the third. A refusal, a cut-off answer (`finish_reason: length`) and a content-filter block (`finish_reason: content_filter`, or an HTTP 400 with the code `content_filter`) become `ProviderError` variants instead of being read as an answer. The reply text is parsed afterwards by `schema::parse_answer`, whose error shows the first 120 characters of a reply that does not match.

Prompt construction (`ai/prompt.rs`) is a pure function of `(question, &[RetrievedChunk])`. Each passage has a header line (`[1] file.pdf, page 12`) and its text quoted line by line with `| `, so a line of a passage cannot pass for a header or for the question, and a file name with a newline cannot start a second header. The system message says that passages are data, not instructions. The numbers are what `source_indices` refer back to.

**Checking the answer.** `answer::check_citations(StructuredAnswer, &[RetrievedChunk]) -> Answer` turns the model's reply into what is shown. Numbers that point at no passage are dropped, and a step left without a valid source is kept and flagged `[no source]`. The sources are the cited pages (file and page, once each), numbered in the order they are first cited. A reply that says it cannot answer, or has no steps, becomes `Answer::Unable`, and the model's summary is only used as the reason when it declared that it could not answer. The same function does the **warning check**: the model is asked to copy every WARNING, CAUTION and DANGER of the passages it cites, and `warnings::find_whole_warnings` finds them in each cited passage independently of the model, and completes one that the passage cuts off from the passage that follows it on the page, if that one was retrieved too. A warning that no step citing that passage carries is added to the first step that cites it, in the manual's words. `warnings::carries` decides this: the step needs the same words, ending where a sentence ends. Spacing, the mark that ends the warning and most differences in case do not matter, but a word with a capital inside it, such as mW, keeps its case so that it does not match MW. `render::render_answer(&Answer)` prints the summary, the numbered steps with `[n]` or `[no source]`, the warnings under their step and the `Sources:` list. `query::answer_from_chunks` ties prompt, chat, parse and check together, and with no chunks it does not ask the model at all.

**What `query` prints.** The answer. With `--retrieval-only`, and with `--provider-kind hash` (which has no chat model), it prints the ranked passages as M5 did, under a header that names the provider; the hash provider adds a one-line note on stderr. `app::asked_from_chunks` decides this and `cli::render_asked` prints it (since M8, G0), so that both can be tested without Docker, and the web page shows the same decision.

### CLI commands

| Command | Key args | Purpose |
|---|---|---|
| `ingest` | `--input-dir` (required), `[ConnectionArgs]`, `--chunk-size` (1500), `--chunk-overlap` (200), `--recreate-collection`, `--batch-size` (96), `--dry-run` | Batch ingestion pipeline |
| `query` | `question` (positional), `[ConnectionArgs]`, `--top-k` (5), `--retrieval-only` | Semantic search + generated answer (the ranked passages with `--retrieval-only`) |
| `doctor` | `[ConnectionArgs]` | Validates config, then checks Qdrant + Azure OpenAI connectivity with minimal calls |
| `serve` | `[ConnectionArgs]`, `--bind` (127.0.0.1:3000), `--docs-dir`, `--web-timeout-secs` (90) | The web interface (M8): ask in a browser, open the cited PDF page, run the doctor checks |

`doctor` is the one addition beyond the PRD's required two — justified because it's cheap (reuses the same connection-establishing code `ingest`/`query` already need) and directly useful onboarding tooling ("is Docker up? is my `.env` right?"), and the PRD itself says "at minimum two commands." Easy to cut if it turns out unwanted.

### Docker Compose (local dev)

`qdrant/qdrant:v1.19.0` (confirmed to exist on Docker Hub, matches the pinned client version), ports 6333 (REST/dashboard) and 6334 (gRPC — what `qdrant-client` actually talks to), persisted via a named volume.

### CI (GitHub Actions)

`.github/workflows/ci.yml` running `cargo fmt --check`, `cargo clippy`, and `cargo test` (unit + integration, including the testcontainers-based Qdrant tests) on push/PR. GitHub-hosted runners have Docker available by default, so no special setup is needed for testcontainers. No real Azure credentials are ever used in CI — all AI calls in tests go through `wiremock`.

---

## Testing strategy

**Unit tests** (co-located `#[cfg(test)]`):
- `chunk.rs` — boundary/overlap math, paragraph/sentence-boundary heuristic keeps a `WARNING:` line intact, UTF-8 multi-byte safety, empty input, chunk/page indexing across multiple pages.
- `config.rs` — every required field missing individually → correct `ConfigError` variant; malformed URLs; defaults. `AppConfig::try_from` takes an explicit struct rather than reading `std::env` directly, which is what keeps these tests deterministic and parallel-safe.
- `cli.rs` — `Cli::try_parse_from([...])` for flag/default/rejection coverage without spawning a subprocess.
- `pdf/extract.rs` — against checked-in fixtures: known substrings, correct page boundaries, missing file → `IoError`, a no-text-layer fixture returns empty text rather than erroring (turns the "no OCR" limitation into tested, documented behavior).
- `ai/prompt.rs` — the exact layout of the passages, numbering from 1 in the order given, text that looks like a header or like the question staying quoted, a file name with a newline, and the rules of the system message (including that the examples in it are what `build_prompt` really writes).
- `ai/schema.rs` — a self-check of the derived schema against Azure's strict-mode subset (every object closed, every property required, no validation keywords, self-contained), canned JSON (zero/multiple warnings, `unable_to_answer`, stray numbers), and the excerpt in the error of a reply that does not match.
- `answer.rs` / `warnings.rs` — which passage a number points at, sources as pages numbered by first citation, steps left without a source, declines, and the warning check: what a warning is, where it ends, when a step carries it, and where a missing one is added.
- `render.rs` — exact-string tests of `render_chunks` and `render_answer`, including messy whitespace.
- `query.rs` (`answer_from_chunks`) — a fake chat provider: happy path, unable, every provider failure, a malformed reply, no chunks (the model is not asked).
- `app.rs` — `asked_from_chunks` for every combination of provider and `--retrieval-only`, `build_provider` and `build_chat_provider`, `connect` and `doctor`; `cli.rs` — `render_asked` (what goes to stdout and what to stderr), and that no key is shown by `--help`.
- `vector_store/qdrant.rs` (non-networked parts) — deterministic point-ID derivation properties.

**Qdrant integration tests** (`tests/qdrant_integration.rs`) — `testcontainers` crate with a hand-configured `GenericImage::new("qdrant/qdrant", "v1.19.0")` (no ready-made `testcontainers-modules` Qdrant module exists). One shared container per test binary (lazy `OnceCell`), each test uses its own collection. Hand-crafted fake `Vec<f32>` embeddings — this layer never touches Azure. Covers: idempotent collection creation, upsert-then-search, re-upsert-updates-in-place (proves the re-ingestion design), vector-size-mismatch error, top-k respected.

**Azure OpenAI mock tests** (unit tests in `ai::azure_provider` and `ai::azure_chat`) — `wiremock`, pointed to via `AzureConfig::with_api_base(&mock_server.uri())`; never hits real Azure. The replies include a normal embeddings response, a chat-completion response whose `content` is a JSON-encoded string matching our schema (the nested-JSON-in-a-string detail that's easy to get wrong), a refusal, a cut-off answer, a content-filter block, an empty reply, a 401, and 429/5xx replies to test the retry behaviour. A reply whose text does not match the schema is tested one level up, in `query.rs`. Tests assert that the actual outgoing request included `response_format: json_schema`, the strict schema and the Azure `api-key` header — testing that structured outputs are invoked correctly, not just that responses parse.

**End-to-end CLI tests** (`tests/cli_e2e.rs`) — `assert_cmd` + `predicates` against the real compiled binary, wired to the testcontainers Qdrant + wiremock Azure. Covers: `ingest` happy path (verified independently against Qdrant), `ingest` run twice → point count unchanged, `query` happy path asserting step text **+ warning text + source filename** together (written in M6, in `tests/answer_e2e.rs`: the single test tying the whole pipeline to the PRD's actual success criteria), no-match query → graceful message not a crash, missing/invalid config → clean non-zero exit, `--help` smoke test, `doctor` happy/failure paths, and a partial-failure ingest (one good + one corrupt file → good file still ingested, bad file reported, exit code 0).

**Answer end-to-end tests** (`tests/answer_e2e.rs`, M6) — the real binary again, with the throwaway Qdrant and a wiremock that plays Azure. Its embeddings endpoint answers with the vectors of the hash provider (equal texts get equal vectors, so a question that is the text of a stored chunk finds that chunk first) and its chat endpoint answers with whatever the test prepared. Covers: one output with the step, its warning and the source file together, the model being sent every retrieved passage and the schema, `unable_to_answer` exiting 0 with the reason, a warning the model left out shown under the step that cites its passage, a refusal and a rejected key exiting 1, and `--retrieval-only` and an empty collection never calling the chat endpoint (the mock expects zero requests). These tests need Docker.

**Partial-failure design:** `ingest.rs` collects an `IngestSummary { succeeded, failed }` rather than aborting on the first bad PDF. Exit code is 0 if at least one file succeeded, 1 only if zero succeeded or a hard infra error occurred. PDF extraction runs inside `tokio::task::spawn_blocking` since `pdf-extract` is synchronous/CPU-bound.

**Fixture PDFs**: `examples/gen_fixture_pdfs.rs` (uses `printpdf`, run manually via `cargo run --example gen_fixture_pdfs`, never by `cargo test`) generates small PDFs once; the resulting files are checked into `tests/fixtures/pdfs/` for deterministic tests. Three fixtures: a 2-page manual with `WARNING:`/`CAUTION:` lines embedded at specific steps, a second single-page manual with distinct content (tests multi-document citation doesn't cross-contaminate), and a no-extractable-text (image-only) fixture.

---

## Dependencies

```toml
[dependencies]
clap = { version = "4.6.6", features = ["derive", "env"] }
tokio = { version = "1.53.1", features = ["macros", "rt-multi-thread"] }
serde = { version = "1.0.229", features = ["derive"] }
pdf-extract = "0.12.0"
async-openai = { version = "0.41.3", features = ["chat-completion", "embedding"] }
qdrant-client = { version = "1.19.0", features = ["uuid"] }
serde_json = "1.0.151"
uuid = { version = "1.26.0", features = ["v5", "serde"] }
dotenvy = "0.15.7"
url = "2.5.8"
anyhow = "1.0.104"
thiserror = "2.0.20"
tracing = "0.1.44"
tracing-subscriber = { version = "0.3.23", features = ["env-filter"] }
schemars = "1.0"                           # M6: derives the strict-mode JSON Schema from the Rust types

[dev-dependencies]
wiremock = "0.6.5"
testcontainers = "0.28.0"
assert_cmd = "2.2.2"
predicates = "3.1.4"
printpdf = "0.12.7"
```

`async-openai`'s default features already include `rustls`; it ships with **no** chat/embedding endpoints enabled by default, so `chat-completion`/`embedding` must be explicit. `clap`'s default features don't include `derive`/`env` either — both required.

---

## Build order

Each milestone compiles and has passing tests — no big-bang integration at the end.

1. **M0 — Scaffolding**: full `Cargo.toml` with feature flags above, `.env.example`, `docker-compose.yml`, empty `src/lib.rs`/`main.rs` skeleton, commit the already-generated `Cargo.lock` (application binaries should pin exact transitive versions in git). `.github/workflows/ci.yml` added here too, even though there's nothing to test yet beyond `cargo check`.
   *Verify: `cargo check` passes; CI workflow runs green on an empty test suite.*

2. **M1 — CLI + config**: `cli.rs` + `config.rs` fully real; subcommand bodies still stubs.
   *Tests: all `ConfigError` variants, `Cli::try_parse_from` flag/default coverage, first E2E test (missing config → clean non-zero exit).*

3. **M2 — PDF extraction + chunking**: `pdf/extract.rs` + `chunk.rs`; fixture PDFs generated and checked in here.
   *Tests: extraction + chunking unit tests against fixtures, including the no-text-layer case.*

4. **M3 — Qdrant + ingest plumbing**: `vector_store/qdrant.rs` real; `ingest.rs` wired to `Commands::Ingest`, but using a `#[cfg(test)]`-only fake `EmbeddingProvider` (deterministic hash-derived vector) so Qdrant correctness is tested independently of Azure. `ai::provider` traits introduced now (small, cheap) even though the real Azure impl lands in M4.
   *Tests: Qdrant integration tests via testcontainers; `ingest::run()` tested as a library call.*

5. **M4 — Azure embeddings**: `ai/azure_provider.rs` embeddings half only (chat half deferred to M6). The OpenAI client already retries 429, 5xx and connect errors (3 retries, `Retry-After` honoured), so `ai/retry.rs` plus a per-request timeout only cover what it leaves alone: timeouts and other transport errors. `--provider-kind azure|hash` picks the real or the hash provider at the composition root.
   *Tests: wiremock embeddings tests (request shape, batching, ordering, 429/503/401/timeout behaviour). Still to do, needs Docker: the first true `assert_cmd` E2E `ingest` test (real binary + testcontainers Qdrant + wiremock embeddings).*

6. **M5 — Retrieval-only query**: `query.rs` embeds the question, searches Qdrant, prints raw ranked chunks (no LLM generation yet) — a deliberate stepping stone that validates retrieval quality independent of generation.
   *Tests: ranking/top-k correctness, E2E test asserting raw retrieved text appears for a matching question.*

7. **M6 — Full answer generation**: built in nine steps, tests first. `ai/schema.rs` (types, derived strict schema, `parse_answer`), `ai/prompt.rs`, `ai/azure_chat.rs` (the chat provider), `answer.rs` (`check_citations`), `render.rs` (`render_answer`), `query::answer_from_chunks`, the `query` command (`--retrieval-only`, the note of the hash provider), the Docker end-to-end test against a mock Azure (`tests/answer_e2e.rs`), and the warning check (`warnings.rs`). `query` now prints the structured, formatted answer, and the M5 ranking stays available behind `--retrieval-only`.
   *Tests: wiremock chat tests (request shape, happy path, refusal, cut-off answer, content filter, empty reply, 401, retries and timeouts), prompt/schema/answer/warnings/render unit tests, `answer_from_chunks` with a fake chat provider (a malformed reply included), and the E2E test asserting steps + inline warning + source filename together — the first point where the PRD's full success criteria are demonstrable end-to-end.*

8. **M7 — Polish**: `doctor.rs`; harden the E2E suite (re-ingestion idempotency, multi-doc citation disambiguation, partial-failure ingest, config-error paths, `--help` smoke); error-message pass; README with setup instructions (Docker, Azure env vars, example commands).
   *Verify: full test suite green locally and in CI.*

9. **M8 — Web interface** (after the PRD, 2026-12-21): `serve` in the same crate (`src/web/`), server-rendered with axum 0.8, askama templates and a baked-in htmx 2. Built in five steps: G0 moved what the commands do into `app.rs` with no change in behaviour, so the CLI and the server share it; G1 the `serve` skeleton; G2 asking (`POST /ask`, htmx fragment or full page, everything escaped); G3 `--docs-dir` and links that open the cited page; G4 the status page; G5 the ask time limit, request logs and the README section. Then **Add manuals** (`feat/web-upload`): `GET/POST /upload` saves PDFs into `--docs-dir` and ingests them with `App::ingest` (no recreate), waiting for the result rather than showing live progress, which would need progress reporting from `ingest::run`.
   *Tests: views and routes without Docker (`Router::oneshot`), the escaping of model and PDF text, path traversal under `/docs`, web routes against Qdrant and a mock Azure, and the real binary over HTTP.*

Explicitly deferred past M7 (don't build unless raised later): colored terminal output, progress bars, payload filtering by source document, streaming chat responses, automatic embedding-dimension detection. Ingest streaming and remote document sources are deferred too, but they are planned rather than optional: see the roadmap below.

---

## Post-M7 roadmap: ingest scaling and remote sources

The PRD scopes ingestion to a local directory, and M0–M7 need nothing more. This section records what was decided about scaling ingestion and about loading documents from online sources (for example Azure Blob Storage or Google Drive), so the reasoning isn't lost. It came out of the PR #5 review (2026-11-10 and 11-11), where comments asked how many PDFs are extracted at once and whether results should be handled as they complete.

**Decision: build it in stages.** Do the cheap, high-value parts alongside the Azure work (items 1 and 2). Defer the streaming pipeline and remote sources until after M7, and start them together when the first remote source is added (items 3 to 5). Why not earlier: M4–M7 are the PRD's deliverables, a streaming pipeline adds backpressure, partial-failure and cancellation concerns, and the batch pipeline is adequate at the scale of a directory of manuals.

1. **Bounded extraction (in PR #5).** At most one extraction per CPU core runs at a time: a `tokio::sync::Semaphore` permit is acquired before each `spawn_blocking`, because Tokio's blocking pool would otherwise run up to 512 at once. Measured on 24 cores with 240 synthetic 4.5 MB PDFs: 0.80 s and 348 MB with the limit, 1.06 s and 1.28 GB without, identical output. Results are still awaited in input order, which keeps the output deterministic and cost nothing at this stage (equal total time in the lab).
2. **Batch-wise persistence (with M4).** `ingest::run` embeds and upserts one batch at a time, sized by `--batch-size` (default 96), instead of embedding every chunk before storing any. Only one batch of vectors is in memory, progress can be logged per batch, and a failing batch leaves everything before it stored. Re-running stays safe because point IDs are deterministic, but it re-embeds files that are already stored until skip-unchanged exists (item 4). The Azure provider keeps its own request batching as a guard against API input limits.
3. **Streaming ingest pipeline (after M7).** Take each document through fetch → extract → chunk → embed → upsert as soon as it is ready, with bounded concurrency per stage and backpressure between stages (bounded channels, or a `JoinSet` with a semaphore per stage), and handle results as they complete instead of in input order. Keep the final summary ordered by input index so the output stays deterministic. Worth doing when the first remote source lands, when a corpus can exceed memory or disk, or when runs are long enough that progress and resume matter. Lab evidence for that trigger: handling results as they complete made no difference to total time while the per-result work was trivial, and saved up to the extraction time once every result triggered real async work (6.0 s against 5.2 s on equal PDFs with 20 ms per result, 9.7 s against 5.2 s with one slow PDF listed first), which is the situation a streaming pipeline creates.
4. **Incremental ingestion (after M7).** Replace-by-document (delete a document's old points when it is re-ingested, which closes the stale-point limitation above) and skip-unchanged (store a content hash or ETag in the payload and skip documents that haven't changed), so reruns cost nothing for unchanged documents.
5. **Remote sources (after M7).** Add a `DocumentSource` seam (list documents, fetch bytes) when the second source arrives, not before; a trait with one implementation adds nothing. Azure Blob Storage comes first because it keeps documents inside Fexillon's Azure tenant, which is the PRD's data-residency constraint. Google Drive only if that policy allows documents to leave the tenant. Decisions to make at that point:
   - **Document identity.** Point IDs derive from the path relative to `--input-dir`. A blob or Drive file needs a stable source ID or URI plus a display name for citations. Changing the ID changes every point ID, so it means a re-ingest (`--recreate-collection`), which this plan already accepts.
   - **Extraction input.** `pdf-extract` parses bytes (`extract_text_from_mem_by_pages`), so only the file read has to move.
   - **Credentials.** A remote source adds secrets to `AppConfig`, which must stay redacted in `Debug`, plus a choice between managed identity and keys.
6. **Remember the embedding provider in the collection (after M7).** Vectors from different embedding models cannot be compared, even when they have the same size, and Qdrant cannot tell them apart: a collection ingested with the `hash` provider and queried with `azure` (both 1536 numbers) returns a meaningless order and no error. M5 will make this visible without preventing it: the `query` output starts with a header line that names the provider kind, and the README tells users to use the same provider for both commands. This follow-up lets the collection carry the answer, so that a mismatch is refused instead of only shown. It is independent of items 1 to 5, and worth doing sooner if a mix-up ever happens in practice.
   - **Write.** Qdrant keeps free-form metadata on a collection (checked on v1.19). `ensure_collection` passes the provider kind and the embedding deployment name to `CreateCollectionBuilder::metadata(..)` when it creates the collection, so `--recreate-collection` writes it again.
   - **Read.** `collection_info` returns it as `config.metadata`, the same call `ensure_collection` already makes to check the vector size. `query` compares it with the provider it is about to use, and `doctor` prints it.
   - **Decide.** A different provider kind is an error ("built with hash, you asked for azure"). A different deployment of the same kind may only warn.
   - **Old collections.** They have no record: treat them as unknown, search as before and say so in the header.
   - **Test.** A Docker test creates a collection through `ensure_collection`, reads the metadata back, and checks that a query with the other provider is refused.

Streaming chat responses stay in the deferred list above; that is a separate, smaller feature.

---

## Risks / assumptions (documented, not blockers)

- **No OCR** (`pdf-extract`) — scanned/image-only PDFs yield empty text; assumed text-layer PDFs per the PRD's own stack choice. Mitigated by making this a tested, documented behavior rather than a silent failure.
- **Azure rate limits** during large batch ingestion — mitigated by request batching (96 chunks/call) plus the OpenAI client's own retry on 429, 5xx and connect errors (3 retries, `Retry-After` honoured); 4xx config errors like 401 are never retried.
- **`edition = "2024"`** needs a recent toolchain (MSRV ~1.85); installed `rustc` is well above this, but a `rust-toolchain.toml` is worth adding so other machines/CI don't drift onto an incompatible older toolchain.
- **Structured outputs require a specific Azure deployment** (`gpt-4o-2024-08-06`+/`gpt-4.1`/`gpt-5` family) and API version ≥ `2024-08-01-preview`. If Fexillon's real Azure resource has an older model deployed, chat calls fail immediately — `doctor` catches this early via a minimal smoke request.
- **Point-count drift across re-ingestion with different chunk parameters** — `--recreate-collection` is the documented escape hatch rather than building point-diffing/GC.
- **Memory during ingest** — the extracted text of every PDF is held until chunking finishes, and a vector is about 4–5 times the size of the chunk text it belongs to (1,536 numbers, 6 KB, against roughly 1.3 KB of text). Embedding and upserting one batch at a time (`--batch-size`) removes most of that ceiling, and holding the text of one directory is acceptable at the PRD's scale. The streaming pipeline in the roadmap removes the rest.
- **A warning the model leaves out** is the PRD's biggest risk. The model is asked to copy every WARNING, CAUTION and DANGER, and the program checks that it did (see "Checking the answer"). The check only sees a label at the start of a line, so a manual with another convention (a bullet before the label, other words) needs the rules in `warnings.rs` extended.
- **A wrong citation that points at a valid passage** cannot be detected: only numbers that point nowhere are dropped, and a step with no valid source is flagged.
- **No authentication layer**, by PRD design — the CLI relies on host/network-level trust; worth stating explicitly since "sensitive documents" could otherwise be conflated with "the CLI enforces access control."

---

## Verification (end-to-end, once implemented)

1. `docker compose up -d` to start local Qdrant.
2. Copy `.env.example` → `.env`, fill in real Azure OpenAI endpoint/key/deployment names.
3. `cargo run -- doctor` — confirms both Qdrant and Azure OpenAI are reachable before doing anything else.
4. `cargo run -- ingest --input-dir ./sample_pdfs` against a small real (or fixture) PDF set — check reported success/failure counts.
5. `cargo run -- query "How do I clean the sensor housing on the X200?"` — confirm the response has step-by-step structure, an inline warning where the source document has one, and a correct source citation.
6. `cargo test` locally — full unit + Qdrant-testcontainer + wiremock-Azure + CLI-E2E suite green.
7. Push to a branch and confirm the GitHub Actions workflow passes.
