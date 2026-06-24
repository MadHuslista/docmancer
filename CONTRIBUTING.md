# Contributing to docmancer

Thank you for contributing! This guide covers project layout and common extension points.

## Project structure

```text
docmancer/
  agent.py              # DocmancerAgent; parser registry (_PARSERS); component wiring
  core/
    config.py           # DocmancerConfig + typed sub-models (pydantic / pydantic-settings)
    models.py           # Document, Chunk, RetrievedChunk
    chunking.py         # Text/markdown chunking
    sqlite_store.py     # SQLite FTS5 store + embedding bookkeeping
  connectors/
    fetchers/           # doc sources (gitbook, github, web, mintlify, llms_txt, ...)
    parsers/            # document loaders (text, markdown, pdf, docx, html, rtf)
  embeddings/           # embedding providers (fastembed + cloud) + base + pipeline
  stores/               # vector stores (qdrant, sqlite-vec) + base/factory
  retrieval/            # dense / sparse / lexical / fusion retrieval
  runtime/              # managed Qdrant runtimes (docker + binary) + shared util + resolver
  mcp/                  # MCP server + context-pack management
  cli/
    commands.py         # Click commands (ingest, query, doctor, clear, ...)
    qdrant_commands.py  # `docmancer qdrant` runtime control
    runtime_commands.py # `docmancer runtime` diagnostics/control
    __main__.py         # CLI entry point
tests/                  # pytest tests (mirror docmancer/ where useful)
```

## Adding a new document parser

1. Implement a loader subclassing the base in `docmancer/connectors/parsers/base.py`.
2. Register the file extension in `_PARSERS` in `docmancer/agent.py` (dotted import path to the class).

## Adding a new embedding provider

1. Implement the dense (and if needed sparse) API following `docmancer/embeddings/base.py`.
2. Extend the provider branch in `get_embeddings_provider()` in `docmancer/embeddings/__init__.py`.
3. Extend `EmbeddingsConfig` / YAML schema in `docmancer/core/config.py` if new settings are required.
4. Add **optional** dependencies in `pyproject.toml` if the provider needs extra packages — never
   make heavy/platform-specific wheels (e.g. CUDA) mandatory in core. See the `gpu` extra for the pattern.

## Adding a new vector store

1. Implement the `VectorStore` API in `docmancer/stores/base.py` under `docmancer/stores/`.
2. Extend the provider branch in `get_vector_store()` in `docmancer/stores/base.py` and add config
   fields to `VectorStoreConfig` in `docmancer/core/config.py` as needed.

## Adding a new doc source (fetcher)

1. Subclass the base in `docmancer/connectors/fetchers/base.py`.
2. Wire the new source into the CLI `fetch` / `ingest` paths in `docmancer/cli/commands.py` (and any
   agent helpers) following the GitBook pattern.

## Managed runtimes (Qdrant + GPU)

The `docmancer/runtime/` package owns the local Qdrant lifecycle behind a single seam:

- `runtime/_util.py` — shared primitives (`docmancer_home`, `coerce_bool`, `port_in_use`,
  `url_healthy`, `wait_for_health`). Use these instead of re-implementing per module.
- `runtime/qdrant_docker.py` — `DockerBackend`: a config-gated, label-owned managed Qdrant **Docker**
  container (never deletes containers/volumes; fails loudly on Docker/port/health problems).
- `runtime/qdrant_manager.py` — `BinaryBackend`: the legacy docmancer-owned managed **binary**.
- `runtime/backends.py` — `resolve_vector_runtime(config)` is the **single** resolver. It is the only
  place that decides the ladder: **external URL → managed Docker → managed binary → sqlite-vec
  fallback**. All call sites (agent ingest, CLI query, `doctor`, `qdrant`/`runtime` commands) go
  through it; do not re-implement the ladder.

CLI:

- `docmancer runtime status|start|stop|logs` — inspect/control config-gated managed runtimes.
- `docmancer qdrant up|down|status|logs|upgrade` — mode-aware (external / managed-docker /
  managed-binary); `--docker` prints a compose snippet.

Config rules (typed in `docmancer/core/config.py`):

- `runtime.gpu.enabled` is the single high-level GPU switch (CPU-safe default).
- `vector_store.options.managed_docker` (typed `ManagedDockerConfig`) controls the Docker runtime.
  **Coupling:** a GPU-backed managed Docker container (`managed_docker.gpu: true`) is only active when
  `runtime.gpu.enabled` is also true; otherwise it is reported inactive with a reason in
  `doctor` / `runtime status`. Set `managed_docker.gpu: false` to run a CPU container without the GPU gate.

### GPU acceleration (optional)

FastEmbed CUDA and the GPU Qdrant image are **opt-in**. The CPU path is always installable.

```bash
pip install "docmancer[gpu]"      # onnxruntime-gpu[cuda,cudnn] + fastembed-gpu + nvidia-cudnn-cu12
```

When CUDA is requested but unavailable, `FastEmbedProvider` warns once and falls back to CPU rather
than crashing. A manual end-to-end GPU smoke lives at `scripts/manual/validate_gpu.sh` (skips cleanly
when no GPU is present).

## Running tests

**On macOS (to avoid arm64/x86_64 Rosetta issues):**

```bash
arch -arm64 .venv/bin/python -m pytest tests/ -v
```

**On Linux / CI:**

```bash
pytest tests/ -v
```

## Submitting a PR

- Branch name: `feat/<topic>` or `fix/<description>`
- Run the full test suite before opening the PR
- New connectors, fetchers, vector stores, or runtime backends should include tests where practical
