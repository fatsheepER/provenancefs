---
name: root-cause-plan
description: >-
  Investigate ProvenanceFS defects thoroughly and produce a root-cause remediation plan without editing code.
  Use when diagnosing experiment anomalies or codebase bugs, sweeping for sibling issues, and designing a VISION-aligned fix plan for a later execution thread.
---

**只做深度调查与修改计划**，不修改仓库代码。交付一份自包含的实施计划，使后续修复线程无需重新调研即可直接落地。

## 原则

- **根因优先，不压体量**：不为了尽快推进实验而压缩改动面、留债或做临时止血；问题出在哪一层（`pf_core/`、`native/`、`pf_plugins/`、`pf_runner/`），就在正确层级一次性修到最好。
- **严守 VISION，拒绝启发式补丁**：制定方案前对照 [VISION.md](../../../VISION.md) 核对分层与边界；从底层捕获、解析、存储或协议契约根治结构性缺陷，拒绝用启发式规则、脆弱正则、特判豁免、合成占位或表层过滤掩盖问题，也不引入破坏双臂公平性或硬阻断操作者启动/续跑的门禁。
- **顺藤摸瓜，全仓扫雷**：将实验轨迹或运行现象中的每个表象追到代码与契约根因，主动排查全仓同类模式、相邻路径、双臂对称实现及跨仓契约（含 `~/codes/swe-milestone-watch/contracts.py`），把同源隐患一并纳入统一方案，避免修一个冒一个、反复返工。

## 交付标准

计划结构按具体问题自行组织，保证以下内容清晰、可核验即可：

- 每个已确认根因及顺带查出的全仓同类问题（附对应代码、契约或轨迹证据）。
- 推荐的根本修复方案、涉及的模块与契约边界，以及关键取舍理由。
- 足以证明根因已消除而非被掩盖的验证方式（涉及 FUSE、C11、`ptrace`、Btrfs、Docker 或双臂对称性时，覆盖真实运行时行为而非仅靠 mock）。

完整计划默认按项目规范写入 Notion（除非用户另有指定），并在对话中用通俗直白的大白话说明核心修复思路。
