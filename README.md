# ProvenanceFS

Host-side POSIX workspace provenance store, C11 zero-dependency static container toolchain, pluggable ecosystem/benchmark adapters, and symmetric multi-agent experiment runner.

## Layered Architecture

- `pf_core/` — Language- and benchmark-agnostic provenance core: FUSE session views, 3-tier storage + Btrfs reflink CAS, CPR command-level path folding, `pf.toml` policy, objective artifact & test lineage (`STALE ARTIFACTS` / `STALE TESTS`), `publish` / `sync` / `discard` / `note`, read-only in-flight awareness, and UDS RPC server.
- `native/` — Pure C11 static ELF toolchain (`gcc -O2 -Wall -Wextra -Werror -static`, zero dynamic deps): `pf`, `board`, `pf-fsop`, and `pf-trace`, mounted read-only into arbitrary Linux containers regardless of whether Python is installed.
- `pf_plugins/` — Pluggable ecosystem & benchmark adapters:
  - `pf_plugins/harbor/` — Self-contained Harbor benchmark adapter (native support for Terminal-Bench 4.0 and `schema_version = "1.4"` compatibility for Multi-step-SWE).
  - `pf_plugins/test_parsers/` — Optional test framework parsers (`pytest`/`unittest`, `jest`/`vitest`, `cargo test`, `go test`) that refine command lineage to case-level checks.
  - `pf_plugins/semantics/` — Multi-language AST/symbol delta extractors (Python, C/C++, Rust, TS/JS).
- `pf_runner/` — Symmetric multi-agent execution & collaboration layer: host tool loop, provider adapters, Codex-style two-tier context compaction, decentralized attachment-free task board (`board.sqlite3`), Track B silent-prefix/fork protocol, Git `worktree` vs PF runners, fault-tolerant resume, and 5-group metrics ledger.
- `scripts/` — Operational and host environment checks (starting with `scripts/check_host_env.py`).

## Governance & Principles

- Core vision and boundaries: [VISION.md](./VISION.md)
- Agent workflow, Git policy, and cross-repo monitoring contracts: [AGENTS.md](./AGENTS.md)
- Agent CLI design standards: [.agents/skills/axi/SKILL.md](./.agents/skills/axi/SKILL.md)

## Quickstart

```bash
uv sync
uv run python scripts/check_host_env.py
uv run pytest
uv run ruff check .
```
