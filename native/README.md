# native/ — Pure C11 Zero-Dependency Static Container Toolchain

All container-side helpers are built as standalone static Linux ELF binaries using `gcc -std=c11 -O2 -Wall -Wextra -Werror -D_GNU_SOURCE -static` with zero external libraries, then bind-mounted read-only at `/e2e_workspace/bin/` inside arbitrary Docker images (including Python-less BusyBox/Node/Java/Alpine images).

## Targets

| Binary | Card | Role |
| :--- | :--- | :--- |
| `native/build/pf` | `TB4-R1-1.2` | AF_UNIX RPC client for `/e2e_workspace/pf-rpc/pf.sock` (`PF_ATTEMPT_ID`, `PF_SESSION_ID`, `PF_WORKER_ID`, bounded 512 KiB stdin for `pf run --at-base`, signal-safe `SIGTERM`/`SIGINT` cancel frame + `POLLHUP`) |
| `native/build/board` | `TB4-R1-1.2` | AF_UNIX RPC client for `/e2e_workspace/board-rpc/board.sock` (`list`, `post`, `claim`, `done`, `note`, `release`, `finalize`, `--json` & AXI error/help formatting) |
| `native/build/pf-fsop` | `TB4-R1-1.2` | Standalone container-side file tool executor (`read_file`, `edit_file`, `write_file`, `search_files`, `glob_files`, plus `--json` and `--json-stdin` modes) honoring native container `USER` |
| `native/build/pf-trace` | `TB4-R1-1.3` | Linux x86-64 `ptrace` multi-process syscall observer emitting JSONL event frames per `pf_core/contracts.py` |

## Build & Verification

```bash
make -C native clean all
make -C native verify-static
```

## Wire Contract Alignment

All JSONL framing (`pf.rpc.v2`), environment variables (`PF_RPC_SOCK`, `PF_BOARD_SOCK`, `PF_ATTEMPT_ID`, `PF_SESSION_ID`, `PF_WORKER_ID`), socket paths, and payload limits (`512 KiB` stdin, `1 MiB` max RPC line, `2.0s` cancel grace) are single-sourced in `pf_core/contracts.py` and `pf_runner/contracts.py`.
