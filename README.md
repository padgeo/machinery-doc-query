# machinery-doc-query

Search machinery manuals in plain language. `ingest` reads a folder of PDFs into a local Qdrant database, and `query` answers a question with the steps of the procedure, the warnings that belong to each step and the pages they come from. `serve` does the same in a web page. The models run in Azure OpenAI, or [for free on your own machine](#running-it-with-a-free-local-model).

## Asking a question

Settings come from the environment or a `.env` file (see `.env.example`), or from the command line. Ingest the manuals once, then ask:

```bash
machinery-doc-query ingest --input-dir ./manuals
machinery-doc-query query "How do I drain the boiler?"
```

The answer looks like this:

```text
Drain the boiler.

1. Open the drain valve. [1]
   WARNING: Scalding water may discharge.
2. Close the drain valve again. [1, 2]
3. Check the seal. [no source]

Sources:
[1] boiler_x200_manual.pdf, page 3
[2] pump_y50_manual.pdf, page 1
```

- **Steps and sources.** The numbers in brackets point at the `Sources:` list, which holds only the pages the answer cites, in the order they are first cited. `[no source]` marks a step the model could not back with a passage: check it against the manual before you follow it.
- **Warnings stay with their step.** The model is asked to copy every WARNING, CAUTION and DANGER that applies to a step into that step, word for word. The program checks that it did: a warning that stands in a passage a step cites, and that no step citing that passage carries, is added to the first step that cites it, in the manual's own words.
- **`[check the manual]`** comes after a text that you should compare with the cited page. It marks a warning whose sentences do not stand in the passages that were found, because the model may have reworded it or made it up. It also marks a step or a warning that names a step by its number, such as "Repeat steps 4-6": the number comes from the manual, and the steps of the answer have numbers of their own.
- **Only the manuals are used.** The model sees the passages that were found (`--top-k`, 5 by default) and is told not to answer from anything else. When they do not cover the question, the answer is `Unable to answer: ...` with the reason, and the exit code is 0. When nothing was found at all, the model is not asked.
- **Exit codes.** 0 for an answer or an `Unable to answer`. 1 for an error: Qdrant not reachable, a model that refuses, a request that fails, a reply that does not follow the schema. 2 for a usage error such as `--top-k 0`.

### Options

| Option | What it does |
|---|---|
| `--top-k N` | How many passages are retrieved and sent to the model (default 5). |
| `--retrieval-only` | Prints the ranked passages instead of an answer, and makes no chat request. For debugging, and to see what was retrieved. |
| `--provider-kind local` | Your own model server instead of Azure: see [Running it with a free local model](#running-it-with-a-free-local-model). |
| `--provider-kind hash` | The offline test provider. It has no chat model, so `query` prints the ranked passages and adds a one-line note on stderr. Use the same provider for `ingest` and `query`. |

With Azure, the chat deployment is set with `--chat-deployment` (`AZURE_OPENAI_CHAT_DEPLOYMENT`). It has to support structured outputs (`gpt-4o` 2024-08-06 or newer, `gpt-4.1` or the `gpt-5` family) and the API version has to be `2024-08-01-preview` or newer, which is the default. The request timeout and the number of attempts (`--request-timeout-secs`, `--max-attempts`) apply to chat requests as well as to embeddings. `--help` and `doctor` never show the keys, even when they are set in the environment.

### Limits of the answers

- The warning check finds a warning by its label at the start of a line: WARNING, CAUTION or DANGER, in capitals or followed by a colon. A label after a bullet or a number (`• WARNING:`), or in the middle of a line, is not seen, and neither are other labels such as NOTE.
- A warning the model paraphrased counts as left out, so the manual's wording is added after it, and the paraphrase is marked `[check the manual]`.
- `[check the manual]` does not mean that a text is wrong. A correct step number is marked too, and so is a real warning that was found only in part. A step number written as a word ("steps four to six") is not seen.
- A passage can end in the middle of a warning. The rest is taken from the passage that follows it, but only if that one was retrieved too; otherwise the warning is shown cut off. It can also stay cut off with a very small `--chunk-size`, or a `--chunk-overlap` of 1 to 15.
- A model can cite the wrong passage. The program drops numbers that point at no passage (a step left with none is marked `[no source]`), but it cannot tell whether a number that points at a passage is the right one.

## Running it with a free local model

You can run the whole program without Azure: a model server on your own machine makes the embeddings and writes the answers. It costs nothing per question, and your manuals and questions stay on your machine. The price is speed and memory, and answers that need more checking.

Any server with an OpenAI-compatible API works, as long as its chat model can follow a JSON schema. This setup was tested on Linux, on a laptop with 60 GB of memory and integrated AMD graphics:

| Part | What it does | Size |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) (build b13368) | Runs a model. Take the build for your graphics card; the Vulkan one works with most. | |
| [llama-swap](https://github.com/mostlygeek/llama-swap/releases) (v286) | One address for both models. It starts a model when a request names it. | |
| [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF), `UD-Q4_K_M` | Writes the answers. | 22 GB, and about 23 GB of memory |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF), `Q8_0` | Makes the embeddings. | 0.6 GB |

With less memory, use a smaller chat model and expect weaker answers. For embeddings, stay with the Qwen3-Embedding family: the program puts the instruction those models expect in front of every question.

### Setting up the server

1. Unpack llama.cpp into `~/local-ai/llama.cpp` and llama-swap into `~/local-ai/llama-swap`, so that `~/local-ai/llama.cpp/llama-server` and `~/local-ai/llama-swap/llama-swap` exist.

2. Download the two models. If a download stops, run the same command again and it goes on where it was:

   ```bash
   mkdir -p ~/local-ai/models && cd ~/local-ai/models
   curl -fL -C - -O https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
   curl -fL -C - -O https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
   ```

3. Save this as `~/local-ai/config.yaml`:

   ```yaml
   healthCheckTimeout: 300
   macros:
     server: ${env.HOME}/local-ai/llama.cpp/llama-server --host 127.0.0.1 --port ${PORT}
     models: ${env.HOME}/local-ai/models
   models:
     qwen-general:
       # Thinking is off: with it on, an answer takes far longer.
       cmd: >
         ${server} -m ${models}/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
         -ngl 99 -c 16384 -np 1 --jinja --reasoning-budget 0
       # Gives its memory back after 10 idle minutes.
       ttl: 600
     qwen3-embedding-0.6b:
       cmd: >
         ${server} -m ${models}/Qwen3-Embedding-0.6B-Q8_0.gguf
         --embedding --pooling last -ngl 99 -c 8192 -b 4096 -ub 4096
       ttl: 600
   groups:
     # Both may be loaded together: a question needs one after the other.
     machinery:
       swap: false
       members: [qwen-general, qwen3-embedding-0.6b]
   ```

4. Start it, and leave it running:

   ```bash
   ~/local-ai/llama-swap/llama-swap -config ~/local-ai/config.yaml -listen 127.0.0.1:8080
   ```

   Keep it on `127.0.0.1`: this server asks for no key.

### Using it

Change these lines in your `.env`. Change them where they stand and do not add them a second time, because the first line with a name counts:

```bash
EMBEDDING_PROVIDER=local
EMBEDDING_DIMENSIONS=1024
QDRANT_COLLECTION=machinery_docs_local
LOCAL_AI_URL=http://127.0.0.1:8080/v1
LOCAL_EMBEDDING_MODEL=qwen3-embedding-0.6b
LOCAL_CHAT_MODEL=qwen-general
```

Then check the setup, and ingest and ask as usual:

```bash
machinery-doc-query doctor
machinery-doc-query ingest --input-dir ./manuals
machinery-doc-query query "How do I drain the boiler?"
```

- **Ingest again after switching.** Vectors from different embedding models cannot be compared, so give each model a collection of its own, as above. To go back to Azure, set the first three lines back; its collection is still there.
- **`doctor` warns about the collection the first time**, because nothing has been ingested into it yet.
- **The first question is slow.** On the laptop above it took about 50 seconds, because the chat model has to load, and later ones 6 to 45. The web page gives up after 90 seconds: raise that with `serve --web-timeout-secs` on a slower machine. For the command line, `EMBEDDING_REQUEST_TIMEOUT_SECS` is the limit of one request (120).
- **Check the answers more closely.** In our tests this model often copied step numbers from the manual that did not fit its own steps, and once added words of its own to a warning. Both are marked `[check the manual]`, but a mark cannot catch every mistake.
- **If something does not work,** run `doctor` first. It tells you which setting to look at. `curl http://127.0.0.1:8080/v1/models` lists the model names the server knows; they have to be the ones in `.env`.

## Web interface

`serve` starts a small web server with the same settings as `query`, and you ask in the browser:

```bash
machinery-doc-query serve --docs-dir ./manuals
```

Then open <http://127.0.0.1:3000>. The answer shows the steps with each warning in a box under its step, and the sources. With `--docs-dir` (the folder you ingested), every source is a link that opens the PDF at the cited page in a new tab, and a step is shown with its figure from the manual when the app can tell which one it is: the figure right below the same numbered step. Otherwise a cited page with a drawing is shown as a small image under the first step that cites it. Click either for the whole page. Tick **Passages only** to see what was retrieved instead of an answer. **Add manuals** takes PDFs from your computer and ingests them into the same collection, so you can ask about them straight away (see below). The **Status** page runs the `doctor` checks when you press **Run checks**; it never runs them on its own, because they send real requests to the models. Stop the server with Ctrl-C.

![The ask page with an answer: two steps, the warning of each step in a box under it, and the cited pages as links](docs/images/web-answer.png)

*An example answer about the two test manuals in `tests/fixtures/pdfs`. A local stand-in for Azure wrote it, as in the tests, so you can see the layout; your answers come from your own chat deployment.*

<details>
<summary>Adding manuals, the passages only, and the status page</summary>

![The Add manuals page after an upload: "Added 2 manuals" with their names, and a warning that a scanned PDF had no text and was not added](docs/images/web-upload.png)

![The ask page with Passages only ticked: the three passages found, best first, each with its file, page and score as a link](docs/images/web-passages.png)

![The status page after Run checks: Settings, Qdrant, Embeddings and Chat all OK, then "All checks passed."](docs/images/web-status.png)

</details>

| Option | What it does |
|---|---|
| `--bind ADDR:PORT` | Where to listen (default `127.0.0.1:3000`, this machine only). `127.0.0.1:0` picks a free port; the line `Listening on http://...` says which. |
| `--docs-dir DIR` | The ingested folder. Its PDFs are served under `/docs/`, and images of their pages under `/page-images/`. Nothing but PDFs is read: a `.env` or other file in it stays private. Manuals added from the page are saved here too; without `--docs-dir` the **Add manuals** page only says how to turn it on. A folder that does not exist stops `serve` at startup. |
| `--web-timeout-secs N` | How long a question may take before the page stops it and says so (default 90). A slow model would otherwise keep the page waiting through every retry. |

- **There is no login.** Anyone who can open the page can ask questions, and with Azure every question costs tokens. Keep the default address, or put the server behind a reverse proxy with a login. `serve` prints a warning when `--bind` lets other machines in, such as `0.0.0.0:3000`.
- **Adding manuals.** Choose one or more PDFs and press **Upload and add**; the page waits while they are read and embedded (a few seconds per manual, longer with Azure), then lists what was added. Each manual is ingested the way `ingest` does with its default chunking, added to the collection rather than rebuilding it. Only files that were ingested are saved in `--docs-dir`: a scan without text is named in a warning and not kept. If ingesting fails, nothing is kept and the page shows why.
  - Only PDFs are taken, checked by name and by their first bytes, and a wrong file refuses the whole upload. Files are saved under their bare name, so a name like `../x.pdf` cannot land outside the folder.
  - One upload holds at most 100 MB, and one runs at a time.
  - A file with the name of one already there replaces it and is ingested again in place. If the new version has fewer passages than the old one, the old extra passages stay in Qdrant, as with `ingest`; run `ingest --recreate-collection` to clear them.
  - With no login, anyone who can open the page can add manuals, and with Azure every upload costs tokens: one more reason to keep the default address.
- **Settings are checked at startup.** A missing setting or a stopped Qdrant fails the same way it does for `query`, before anything listens. The server needs the chat deployment (or the local chat model) even if you only use **Passages only**.
- **Logs.** `RUST_LOG=info` adds a line on stderr for every request, with its method, path, status and time. The questions themselves are not logged. A question that fails is logged at error level with its causes, and is shown in the page as well.
- **No internet needed.** htmx 2.0.11 is built into the binary (`assets/htmx.min.js`), so the page makes no requests to anyone else. It also works without JavaScript: the whole page reloads with the answer instead.

## Scaling and roadmap

### How ingestion scales today

- **Extraction is bounded.** At most one PDF per CPU core is parsed at a time, so memory and thread count stay flat however many PDFs a directory holds. On a 24-core machine, 240 synthetic 4.5 MB PDFs took 0.8 s and 348 MB with the limit, against 1.1 s and 1.3 GB without it, and the extracted text was identical.
- **Embedding and storing are batched.** Chunks are embedded and upserted `--batch-size` at a time (default 96), so only one batch of vectors is in memory and a failure keeps everything stored before it. Re-running `ingest` is safe: point IDs are derived from the file and chunk index, so existing points are updated in place.
- **Embedding requests are bounded and retried.** Each request to a model has a 2 minute timeout (`--request-timeout-secs`, `EMBEDDING_REQUEST_TIMEOUT_SECS`). The OpenAI client already retries 429, 5xx and connection errors (3 retries with backoff, honouring `Retry-After`). The provider adds up to 5 attempts (`--max-attempts`, `EMBEDDING_MAX_ATTEMPTS`) for what the client leaves alone: timeouts and other transport errors, such as a connection dropped mid-response. Errors that a retry cannot fix (400, 401, ...) fail straight away.
- **`--recreate-collection` survives a failing provider.** The first batch is embedded before the old collection is deleted, so a bad key or an outage leaves the old collection intact.
- **A bad file doesn't stop the run.** Every PDF ends up as succeeded, skipped (no extractable text) or failed. The exit code is 1 only when nothing was ingested.

### Known limits

- The extracted text of the whole directory is held in memory until it has been chunked.
- Re-running `ingest` embeds already-ingested files again (embeddings cost money). There is no skip-unchanged logic yet.
- If a document gets shorter, or the chunk settings change, points from the previous run can stay in the collection. `ingest --recreate-collection` rebuilds it.
- No OCR: PDFs without a text layer (scans) are skipped and reported.
- `--provider-kind hash` (`EMBEDDING_PROVIDER=hash`) runs the pipeline without an Azure key, but its vectors carry no meaning, so searching a collection built with it gives meaningless results, and `query` has no chat model to ask.

### Roadmap

Planned after the core `ingest` and `query` commands are complete:

1. **Streaming ingest.** Take each document through fetch, extract, chunk, embed and store as soon as it is ready, with bounded concurrency per stage, instead of finishing each stage for every file first.
2. **Incremental ingest.** Replace a document's old points when it changes, and skip documents that haven't.
3. **Remote sources.** Start with Azure Blob Storage, because it keeps documents inside the Azure tenant as the project brief requires. Other sources such as Google Drive need a data-residency check first.

```text
today    all PDFs -> extract (bounded) -> chunk everything -> embed + store, batch by batch
planned  each document -> fetch -> extract -> chunk -> embed + store -> next document
```

Streaming isn't built yet on purpose. The project scope is a local directory, the batch pipeline handles that scale comfortably (numbers above), and a streaming design adds concurrency complexity that is best added together with the first remote source. The detailed reasoning is in [plan.md](plan.md#post-m7-roadmap-ingest-scaling-and-remote-sources).
