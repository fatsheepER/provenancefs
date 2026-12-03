# native/ — Pure C11 Zero-Dependency Static Container Toolchain

All container-side helpers are built as standalone static Linux ELF binaries using `gcc -O2 -Wall -Wextra -Werror -static` with zero external libraries, then bind-mounted read-only at `/e2e_workspace/bin/` inside arbitrary Docker images (including Python-less Node/Java/Alpine images).

## Planned Targets

| Binary | Card | Role |
| :--- | :--- | :--- |
| `native/build/pf` | `TB4-R1-1.2` | AF_UNIX RPC client for `/e2e_workspace/pf-rpc/pf.sock` (`PF_ATTEMPT_ID`, bounded stdin for `pf run --at-base`, `SIGTERM`/`SIGINT` cancel frame + `POLLHUP`) |
| `native/build/board` | `TB4-R1-1.2` | AF_UNIX RPC client for `/e2e_workspace/board-rpc/board.sock` (`list`, `post`, `claim`, `done`, `note`, `finalize`) |
| `native/build/pf-fsop` | `TB4-R1-1.2` | Container-side file tool executor (`read_file`, `edit_file`, `write_file`, `search_files`, `glob_files`) honoring native container `USER` |
| `native/build/pf-trace` | `TB4-R1-1.3` | Linux x86-64 `ptrace` multi-process syscall observer emitting JSONL event frames per `pf_core/contracts.py` |

## Wire Contract Alignment

All JSONL framing, environment variables, socket paths, and exit conventions are single-sourced in `pf_core/contracts.py` and `pf_runner/contracts.py`.
