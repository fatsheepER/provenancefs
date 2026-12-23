# AGENTS.md

本仓库是 ProvenanceFS v2 的独立主仓库，承接 “PF 通用底座 + C11 静态工具链 + 生态与基准插件层 + 对称多 Agent 实验执行器”。动手前请先阅读根目录 [VISION.md](./VISION.md)。

## 仓库分层与只读边界

- `pf_core/`：100% 语言与基准无关的核心存储、FUSE 视图、三层 Tier / Btrfs CAS / CPR、通用命令血缘、`publish`/`discard`、被动提醒门控与 UDS RPC 服务端；核心跨模块契约定义在 `pf_core/contracts.py`。
- `native/`：纯 C11 零依赖静态 ELF 容器工具链（`pf`、`board`、`pf-fsop`、`pf-trace`），统一使用 `gcc -O2 -Wall -Wextra -Werror -static` 构建，不依赖容器内 Python 运行时。
- `pf_plugins/`：可插拔适配器层，包括自包含 Harbor 适配器（`pf_plugins/harbor/`）、测试框架解析器（`pf_plugins/test_parsers/`）与多语言 AST 语义插件（`pf_plugins/semantics/`）。
- `pf_runner/`：双臂共用的宿主机执行循环、Provider 适配、Codex 两级上下文压缩、协作生命周期（`board.sqlite3`）、旧版抢单与分叉恢复接口、Git `worktree` vs PF 运行器与指标账本；运行态与监控契约定义在 `pf_runner/contracts.py`。
- **外部只读基准仓库（严禁修改）**：`~/codes/terminal-bench`（Terminal-Bench 4.0 锁定提交 `def9e92`）与 `~/codes/Multi-step-SWE`（Harbor `schema_version = "1.4"` 多阶段任务）均为只读数据源，只由 `pf_plugins/harbor/` 消费。
- 检查外部基准的 SQLite 文件时，先复制到临时目录再打开。直接对原件使用 `mode=ro` 也会生成 `-wal`、`-shm` 并改变镜像构建输入。核对日志模式时在副本上执行 `PRAGMA journal_mode`，`immutable=1` 会改变该查询的结果。
- **历史归档仓库**：`~/codes/SWE-Milestone` 冻结在已验收基线，仅作历史设计参照，不反向耦合。

## 自由协作实验的实现与评审约束

以下是新协议的目标。当前冻结版仍使用抢单板，验收前不得把旧模式的结果记入新版样本。

- N=3 固定三名平权 Agent，允许自主分工、重叠探索和待命。仅提供团队消息、状态、等待、就绪、唤醒及最终交卷。移除新模式中的领单、固定拆单数和禁止重叠等约束，覆盖开场、空闲唤醒、工具提示与恢复路径。白板与终止判断归执行器，PF 核心不承担调度。保留旧现场的恢复能力。
- 就绪由成员显式声明。空回、等待、工作区干净或故障退出都不能代替就绪。验收要处理互等、在途操作、成员重返工作、主干变化、故障隔离与续跑。只导出最终确认的共享版本。协议内防止提前交卷的条件与操作者启动、续跑的告警规则分别处理。
- 同一人数的两臂共享条件，允许采取不同策略。给 Git 和 PF 同等层次的 Level 1 英文工具说明，讲清能力、语法和边界。保留正常通信与自主核查，不强制查询、同步频率、少读文件或节省 token。检查实际模型输入和 CLI 回执，避免将历史题目中的成功步骤写成提示。
- N=1 保留直接交付，不加多人仪式。多阶段只揭示当前及已公开需求，继承工作区、历史与各会话，正常压缩，不同时重置。阶段评分与全链成功分别报告。按预登记样本比较官方结果和团队总成本，缺失用量或费用留空。分析区分自动提醒、引导查询、自主查询、实际采用与结果。

## 实验文档与实施进度拆分

实验规划、进度与复盘文档统一维护在 Notion “ProvenanceFS 研究” 项目下：
- 开工前核对当前轮次的计划和实施进度。当前任务为[实施 Terminal-Bench 4.0 第四轮实验](https://app.notion.com/p/43e2b646455381dba7f2c6890f0f1a9b)（`TB4-R4`）。阅读[实验计划（NOTE-613）](https://app.notion.com/p/43e2b64645538164bfc1d9b758de15c8)，按[实施进度（NOTE-614）](https://app.notion.com/p/43e2b6464553812d8b4cca8d58d39b66) 的直接前置派工。第三轮现场、续跑与历史复盘仍按[原计划](https://app.notion.com/p/4382b64645538188afcfc82f0ff905b8)和[原进度](https://app.notion.com/p/4382b646455381a1ba14ec4bb7c65323)定位。

维护与推进实施进度时，除极短的单元测试或局部冒烟外，**长时运行实验必须与事后轨迹分析、工程演练及代码修改拆分为独立条目**：
- **纯实验运行条目**：交由 `swe-watch` + Hermes Agent 负责启动、低 Token 监控、异常止血 / 续跑与完结汇报，不占用 coding agent 挂机盯跑；
- **分析与验收条目**：以对应运行条目为前置，待实验完结（或止血停稳）并通知后，再派给 coding agent 只读审计冻结现场、判断是否需要改代码并撰写报告。

领取任务卡开工时更新卡片的「执行状态」「开始日期」；验收通过后将合入短哈希（7 位）、完整验证命令、关键实测指标与本地证据目录回填卡片正文「验收回填」小节、更新「完成日期」「相关产物」并勾选完成，随后检查所有以该卡为前置的后续任务卡，若其全部前置均已完成且仍处于「待前置」，将「执行状态」更新为「未开始」。原始轨迹留宿主机，凭据绝不写入轨迹或 Notion。

## Git 工作流

- `dev` 用于日常集成；`main` 保持为最近通过阶段验收的可运行冻结版本。
- 按实施进度中的直接依赖派工。用户要求并行任务时，各 agent 在独立 worktree 工作，创建分支须另获用户明确授权，完成后合入 `dev`；依赖任务从已合入并验收前置改动的 `dev` 开工。
- 任务串行合入 `dev`。合入者在合并结果上执行任务验收与受影响回归（涉及 FUSE / C11 / `ptrace` / Docker 权限等真实组件时必须跑对应真实专项），通过后更新 `dev`；若 `dev` 前进，重新合并并复验。
- 阶段验收时固定一个 `dev` 提交，跑端到端联调通过后合入 `main`。同一任务、模型与重复次序下正式比较的 N=1、N=3 与 Git、PF 四组必须使用同一个已验收 `main` 提交。
- 所有 commit 如无明确要求只要单行 title（如 `feat:`、`fix:`、`docs:`、`chore:` 前缀），不要冗长 body。

## 开发、验收与 AXI 规范

- **功能验收**。设计、新增、修改或修复 PF 功能时，必须先按 [pf-acceptance](.agents/skills/pf-acceptance/SKILL.md) 明确正反例和验收依据。每次正式提交功能改动前，必须对实际候选差异再次执行该技能，报告证据和结论。阻断问题或必需证据缺失解决后再提交。手动调用 `$pf-acceptance` 默认只审查。此规则只约束开发交付，不限制操作者启动或续跑。
- **Python 环境与分层测试门禁**：使用 `uv` 管理虚拟环境（Python >= 3.11）。按从快到慢的顺序执行验证：先跑 `uv run ruff check . && git diff --check`，再跑本单元专项测试与 `uv run pytest -m "not real_stack" -x`（全仓纯单测，失败即停），最后合入前跑一次完整 `uv run pytest --ff` 零报错。计划跑全量 `uv run pytest` 时，直接由该次全量覆盖真实栈测试，跳过前序重复的慢速真实栈子集。
- **真实栈测试标记与短路径 Socket**：依赖 Docker / FUSE / Btrfs / 宿主机检查或已编译 C11 二进制的测试文件在模块顶层标注 `pytestmark = pytest.mark.real_stack`；需要 `control_sock` / `rpc_sock` 等 `AF_UNIX` socket 的测试使用 [tests/conftest.py](tests/conftest.py) 提供的 `short_sock_dir` fixture。
- **性能基准预检顺序**：运行多轮交替基准脚本（如 `scripts/bench_dynamic_scratch.py`）时按三步推进：修改脚本后先跑 `--pairs 1 --scale smoke` 校验端到端路径，修改优化代码后先跑 `--pairs 1 --scale full` 核验各子阶段无明显回退，全部过线后再跑 `--pairs 5 --scale full` 产出最终对比数据。
- **C11 静态工具链门禁**：修改 `native/` 后须确保 `gcc -O2 -Wall -Wextra -Werror -static` 零警告编过，`file` 确认为 `statically linked` ELF，`ldd` 无动态库依赖，并在真实无 Python 容器中验证关键路径。
- **宿主机环境校验**：宿主机依赖状态由 `scripts/check_host_env.py` 统一只读核验（Btrfs `FICLONE`、`gcc -static`、Docker、`fusermount3` 与 `/etc/fuse.conf` 的 `user_allow_other`），脚本绝不擅自改写系统文件。
- **操作者最高控制权红线**：任何 checkpoint、代码短哈希变更、配置差异或账本完整性校验只能输出清晰 `Warning` 日志与元数据标记，**绝不得硬性阻断实验启动或 `--resume` 续跑**。墙钟触顶或 `HOLD` 退出前必须确保 SQLite / CAS / 工作区现场完整落盘。
- **PF / Board CLI 设计准则**：工具输出与交互遵循仓库内 [.agents/skills/axi/SKILL.md](.agents/skills/axi/SKILL.md) 给出的 AXI 标准（短句柄、正交命令、紧凑机读/人读输出、低噪音）。

## 实验监控套件与跨仓契约联动

- **权威监控方案文档**：当前 `Hermes Agent + swe-watch` 实验监控与值守体系的完整架构、本机路径、告警分级处置与运维约定，统一维护在 Notion 文档 SWE-Milestone 实验监控方案（NOTE-385）。
- **独立监控仓库**：监控代码保持独立在 `~/codes/swe-milestone-watch`（零第三方依赖，运行于系统 `/usr/bin/python3`，只读巡检落盘状态并按需唤醒 Hermes，故障域与本仓库完全隔离）。
- **跨仓契约联动义务**：凡修改 `pf_core/contracts.py`、`pf_runner/contracts.py` 中的持久化 SQLite 表结构、运行目录布局、`run_state.json` / 暂停原因枚举、核心进程名、Docker 容器标签、FUSE 挂点约定或 `tb4-r<轮次>-*` systemd unit 命名，合并前必须同步核验 `~/codes/swe-milestone-watch/contracts.py` 是否需要更新。

### 实验命名与简称约定

- **任务卡编号**：统一采用 `TB4-R<轮次>-x.y`（如 `TB4-R4-1.1`、`TB4-R4-5.1`）。本轮从 1.1 重新编号。按卡号搜索时，核对轮次、所属任务以及对应进度页中的实际卡片，本轮为 NOTE-614。
- **标准实验运行名**：沿用 `TB4-R<轮次>-<卡号>-<题目标识>-{Git,PF}-<3位序号>`，自由协作版在小写题目标识中注明人数，如 `TB4-R3-3.6-bep-n1-Git-001`、`TB4-R3-3.6-bep-n3-PF-001`。多阶段使用链标识，逐步记录阶段号。历史运行名及路径保持原样。user systemd unit 统一使用小写 `tb4-r<轮次>-*`，如 `tb4-r3-3.6-bep-n3-pf-001.service`。
- **对话简称解析**：先定位卡号、题目或链、人数与 attempt。仅当唯一匹配时才解析 `Git-001` / `PF-001`。执行分析或运维前须对照运行目录与 `~/.local/state/swe-milestone/watch/targets.json` 复述完整实验名及路径确认。

## 实验相关提问

- 当用户询问实验原理、机制取舍或实验结果分析等问题时，默认采用 ELI5（通俗直白）方式解释，待用户追问时再深入底层细节。
