# 接口与契约规格说明书 (`SPEC.md`)

## 1. 数据契约

### 1.1 采样输入 (`ReelSample`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_id` | `str` | 采样全局唯一标识 |
| `basin_id` | `str` | 煮茧槽编号（如 `basin-01`） |
| `position_id` | `str` | 缫丝车位编号（如 `pos-04`） |
| `event_ts_ms` | `int` | 传感器事件时间戳（毫秒） |
| `sample_seq` | `int` | 同时间戳下的单调序号 |
| `tension_cn` | `float \| None` | 解舒张力读数（厘牛，允许大基准偏置或哨兵值） |
| `sericin_ratio` | `float \| None` | 丝胶溶失率（允许哨兵值） |
| `denier_error` | `float \| None` | 目标纤度偏差监督残差（丹尼尔） |
| `slub_score` | `float` | 颣节/断丝原始脉冲置信分 |
| `filament_broken` | `bool` | 是否处于断绪状态（默认 `False`） |
| `is_padding` | `bool` | 是否为空槽填充位（默认 `False`） |

### 1.2 规则代际配置 (`EpochSpec`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `epoch_version` | `int` | 单调递增规则代际号 |
| `revision` | `int` | 乐观锁修订号 |
| `watermark_ts_ms` | `int` | 因果时间窗上限水位 |
| `learning_rate` | `float` | 纤度微批步进学习率 |
| `weight_decay` | `float` | L2 衰减系数 |
| `grad_clip_norm` | `float` | 梯度 L2 范数裁剪阈值 |
| `slub_threshold` | `float` | 颣节离群隔离阈值 |
| `temp_scale` | `float` | 置信分归一温度系数 |
| `sentinel_floor` | `float` | 缺失哨兵下界（默认 `-9000.0`） |
| `shadow_epoch_version` | `int \| None` | 二期预留影子灰度代际号 |

## 2. 数值不变量要求

1. **五态提交等价性**：同一有效样本集分别按逐条（batch=1）、微批（batch=4）、合批（全量）、随机乱序以及按车位分片提交，最终归约均值、方差、加权梯度向量与步进权重的最大绝对差值均必须 `< 1e-12`。
2. **掩码与哨兵零贡献**：向任意有效批次中插入任意数量的空槽填充位（`is_padding=True`）、断绪样本（`filament_broken=True`）或哨兵样本（`None`、`NaN`、`-9999.0`），有效统计量与归约梯度必须完全不变（差值 `== 0.0` 或 `< 1e-12`）。
3. **大基准偏置精度保持**：对张力读数施加 `1e6` 至 `1e8` 级恒定基准偏置，标准化结果与无偏置参考值的误差必须 `< 1e-10`。
4. **因果水位封闭性**：`event_ts_ms > watermark_ts_ms` 的样本不得进入归一化统计或梯度累加，必须计入未来隔离列表。
5. **幂等提交与精确撤回**：重复提交相同 `(epoch_version, commit_key)` 返回幂等命中结果且不重复累加；对已提交分片执行撤回后，剩余累加和必须与从未提交该分片的参考结果一致（差值 `< 1e-12`）；重复撤回同一分片必须被幂等拦截。
6. **代次隔离撤回**：撤回记录与有效提交均以 `(epoch_version, commit_key)` 为作用域。旧代次撤回同名分片不得屏蔽新代次的同名分片；重启后新代次同名分片必须仍然有效，撤回只扣减所属代次及其权重，不得跨代串扰。
7. **任意代次真实核账**：对任意代次（含非活跃历史代次）重放的结果必须与其精确聚合值逐项比对，真实偏离必须返回 `reconciled: false` 且 `max_abs_delta` 反映实际误差；不得对非活跃代次直接报告零误差。
8. **线性流式内存**：流式持续处理 `N` 条采样时，归约状态仅保留有界窗口摘要，峰值增量内存随窗口大小保持有界，不随历史总批次数呈平方增长。

## 2.1 归档裁决与凭据

- 系统以 `RetentionPolicy`（`archive_trigger_commits`、`retain_last_commits`）裁决“频繁归档提速核账”与“保留更长远期撤回窗口”之间的权衡；归档仅在保留明细数超过阈值时触发。
- 归档将旧明细压入精确 `Decimal` 检查点（`archive_checkpoints`），并写入 `archive_audit` 凭据：被归档条数、保留条数、`archived_sha256`（逐级哈希链）、检查点提交号、`archive_seq`、所用策略、撤回窗口起点与实际修订号。
- 核账代价为 `O(保留窗口)` 而非 `O(生命周期提交数)`；归档后长班次核账时延不随历史增长。
- 已归档且位于撤回窗口之外的分片拒绝撤回，抛出 `RetentionWindowError`；退回窗口内的分片仍可精确撤回并保持核账一致。

## 3. CLI 契约

- `python3 -m cocoon_reel_accum.cli demo [--seed 42] [--db :memory:]`
  输出结构化 JSON，包含 `active_epoch`、`five_mode_max_delta`、`isolated_future_count`、`isolated_slub_count`、`retracted_shards`、`checkpoint_digest` 与 `weights`。
- `python3 -m cocoon_reel_accum.cli bench [--items 600] [--batches 12]`
  输出吞吐（`samples_per_sec`）、`p95_latency_ms`、`peak_mem_kib` 与 `memory_ratio_2x_vs_1x`。
- `python3 -m cocoon_reel_accum.cli fault-replay [--seed 7]`
  执行五态等价校验、大偏置+填充隔离校验、代际并发乐观锁冲突校验、回滚陈旧隔离校验、迟到车位撤回对账、**跨代同名分片隔离校验、非活跃代次真实偏离检出校验**与**归档裁决+凭据校验**，返回 `all_passed: true` 及各场景明细（`cross_epoch_same_name`、`historical_epoch_reconciliation`、`archive_adjudication`）。
- `python3 -m cocoon_reel_accum.cli serve [--host 0.0.0.0] [--port 8000] [--db /tmp/cocoon_reel_ledger.db]`
  启动多线程 HTTP 服务。

## 4. HTTP 契约

所有 JSON 响应均返回 `Content-Type: application/json; charset=utf-8`。

- `GET /healthz` -> `200 OK`: `{"status": "ok", "active_epoch": 1, "revision": 1, "db_mode": "wal"}`
- `GET /routes` -> `200 OK`: `{"routes": [...]}`
- `POST /api/v1/reeling/ingest` -> `200 OK` / `400 Bad Request` / `409 Conflict`
  请求体包含 `commit_key`、`epoch_version`（可选，默认当前生效代际）、`samples` 列表；返回批次归约摘要、隔离统计、更新后权重及幂等标识 `deduplicated`。
- `GET /api/v1/reeling/ledger` -> `200 OK`: 返回当前生效 `EpochSpec`、累计已提交分片数、已撤回分片数与当前权重向量。
- `GET /api/v1/reeling/reconcile?epoch_version=<int>` -> `200 OK`: 对任意代次（活跃或历史）以“检查点 + 保留窗口”独立重放，并与持久化精确聚合值逐项比对，返回 `reconciled`、`max_abs_delta`、`effective_commits`、`retained_commits`、`archived_commits` 与 `is_active_epoch`。非活跃代次的真实偏离同样返回 `reconciled: false`。
- `GET /api/v1/reeling/archive?epoch_version=<int>` -> `200 OK`: 返回 `retention_policy`、当前检查点（含 `archived_sha256`、`checkpoint_digest`、撤回窗口起点）与全部 `archive_receipts` 凭据。
- `POST /api/v1/reeling/epoch-rollback` -> `200 OK` / `400 Bad Request` / `409 Conflict`
  支持 `action="rollback"`（回滚至指定 `target_epoch` 并校验 `expected_revision`）或 `action="retract"`（撤回指定 `commit_key` 的迟到故障分片，可带 `epoch_version` 指定所属代次；无名冲突时须显式指定）。
- 未知路径 -> `404 Not Found`: `{"error": "not_found", "path": "..."}`。
