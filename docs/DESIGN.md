# 架构设计文档 (`DESIGN.md`)

## 1. 背景与工程目标

自动缫丝产线由多组煮茧槽（Basin）和并行运行的缫丝车位（Filature Position）组成。高频张力传感器持续上报每根茧丝的解舒张力、丝胶溶失率、车速与纤度偏差信号，用于在线估计纤度控制模型的微批梯度更新。实际生产中存在四类工程难题：

1. **分片到达乱序与切批差异**：同一时间窗内的数据可能按单条、微批、整批或分车位分片到达，浮点累加顺序差异会导致模型梯度漂移。
2. **传感大偏置与断绪空槽噪声**：张力零点漂移带来 `10^6` 级恒定偏置；断绪、添绪与空槽填充引入哨兵值与零方差退化分桶。
3. **颣节脉冲与未来时间戳错乱**：局部颣节造成置信分大幅尖峰，若直接指数化易引发浮点上溢；跨车位时钟偏移则可能把未来采样提前混入当前微批。
4. **规则热切换与迟到车位撤回**：工艺参数（张力缩放阈值、离群裁剪温度、学习率）跨代际切换时，陈旧车位批次若未隔离会污染新代际权重；已提交车位发现故障后需要可追溯地精确撤回。

## 2. 模块依赖 DAG

七个子包之间维持严格有向无环依赖，且跨模块调用仅通过公共门面 `models.py`、`service.py` 与 `__init__.py` 进行：

```text
basin_batch_feed (L0) -------------------+
                                         v
                                 sericin_mask_norm (L1)
                                         |
                                         v
                                 slub_outlier_guard (L2)
                                         |
                                         v
                                 filature_shard_sum (L3)
                                         |
reel_epoch_ledger (L0) ------------------+---> denier_weight_step (L4)
                                         |
                                         v
                                 reel_equiv_bench (L5)
```

顶层 `pipeline.py` 串联上述子包，并将 `reel_epoch_ledger` 维护的生效代际 `EpochSpec` 统一下发给 `sericin_mask_norm`、`slub_outlier_guard`、`filature_shard_sum` 与 `denier_weight_step` 四个下游模块。

## 3. 核心算法与状态设计

### 3.1 规范排序与因果水位截断 (`basin_batch_feed`)
- 每条采样附带 `(basin_id, position_id, event_ts_ms, sample_seq)` 复合规范键。
- 接入时校验 `event_ts_ms <= watermark_ts_ms`；超出水位的未来样本被记录至 `future_quarantined` 列表，绝不进入有效掩码集合。
- 断绪标记 `filament_broken=True`、显式填充标记 `is_padding=True` 或缺失哨兵值均置 `active_mask=False`。

### 3.2 大偏置中心化与零方差保护 (`sericin_mask_norm`)
- 针对每个有效特征维度，选取首个有效样本作为移位锚点 `anchor`，在移位坐标系 `d_i = x_i - anchor` 下采用高精度十进制累计一阶和与二阶平方和，避免直接计算 `sum(x^2) - n * mean^2` 带来的有效数字抵消。
- 当有效样本数小于 2 或方差低于 `min_variance_eps` 时，输出零中心化安全值并标记 `zero_variance_guarded=True`，杜绝除零或 `NaN` 传播。
- 掩码关闭样本与缺失哨兵（`None`、`NaN`、`Inf` 或 `<= -9000.0`）的输出强制置 `0.0` 且不计入有效计数。

### 3.3 极端置信分防上下溢加权 (`slub_outlier_guard`)
- 依据标准化张力残差与丝胶异常度计算原始异常置信分 `raw_logit`。
- 通过平移最大值 `shifted_i = (raw_logit_i - max_logit) / temperature` 进行指数归一，配合下界平滑地板避免极小值下溢全零或极大值 `OverflowError`。
- 超过代际离群阈值的记录或整片故障车位进入隔离列表，对应权重强制置零。

### 3.4 定点高精度五态等价归约 (`filature_shard_sum`)
- 所有梯度分量与统计矩在量化固定精度 `Decimal`（28 位有效数字，18 位小数截断）上下文中累积。
- 单条、微批、合批、任意乱序与多车位分片归约均满足加法交换律与结合律；合并任意两个 `ShardAccumulator` 仅执行量化定点向量相加，五态输出误差严格低于 `1e-12`。
- 维护有界滑动窗口（默认保留最近 `max_history_shards` 条分片摘要用于核对与撤回），防止流式长跑内存呈平方级膨胀。
- 支持按 `shard_key` 执行精确撤回，从对应代际累计器中扣减精确的量化梯度向量。

### 3.5 SQLite WAL 事件账本与代际隔离 (`reel_epoch_ledger` + `denier_weight_step`)
- 账本启用 `PRAGMA journal_mode=WAL` 与 `PRAGMA synchronous=NORMAL`，包含核心表：
  - `reel_epochs`：记录各规则代际号、工艺参数快照、初始/当前权重快照、生效状态与乐观锁修订号。
  - `basin_commits`：以 `(epoch_version, commit_key)` 唯一约束保证批次重放幂等，并保存每个车位分片的量化梯度摘要与校验指纹。
  - `retraction_log`：以 `(epoch_version, commit_key)` 唯一约束保证同一代次的同一分片不会被重复撤回；撤回记录与有效提交查询均按代次联表，**旧代次撤回绝不屏蔽同名的新代次分片**。
  - `epoch_aggregates`：每代次的有效提交精确 `Decimal` 聚合（条数、样本计数、权重质量、三向梯度、加权损失），支持 `O(1)` 状态重建。
  - `archive_checkpoints`／`archive_audit`：归档检查点与审计凭据（见 §3.6）。
- 所有写入事务显式开启 `BEGIN IMMEDIATE`，验证 `expected_revision` 匹配后提交，冲突时抛出并发修订异常。
- 当执行代际切换或回滚时，`denier_weight_step` 校验输入分片的 `epoch_version == active_epoch.version`，拒绝陈旧代际梯度污染，并在回滚时从账本快照恢复锚定权重与清空暂存微批缓冲。

### 3.6 代次隔离撤回、任意代次核账与系统归档裁决
- **撤回作用域**：`retract_shard`/`retract_commit` 先解析分片所属代次（当前代次优先，再唯一匹配，同名跨代歧义时强制显式 `epoch_version`），仅扣减该代次聚合与权重。活跃代次同步更新实时累加器；非活跃代次由持久化聚合重算并回写权重。
- **任意代次真实核账**：`reconcile_ledger` 对目标代次以“归档检查点 + 保留明细窗口”独立重放（不依赖 `epoch_aggregates`），再与持久化精确聚合及历史权重逐项比对。因此非活跃代次的真实偏离（明细篡改、聚合被改、权重漂移）都会被检出并报告实际 `max_abs_delta`，而不再对历史代次硬编码零误差。
- **系统裁决归档**：`RetentionPolicy` 决定何时将旧明细压入检查点（保留明细数超阈值才触发），以精确 `Decimal` 聚合落盘并生成 `archive_audit` 哈希链凭据；核账代价降为 `O(保留窗口)`，归档仍保留归档指纹与窗口起点以维持审计与撤回边界。已归档且超出撤回窗口的分片以 `RetentionWindowError` 拒绝撤回（明确留痕，而非静默丢数）。

## 4. 二期演进预留钩子

为便于后续产线扩展，系统在接口与数据模型中预留了三处低侵入扩展点（当前 v1 保持简洁稳定）：

1. **动态混长微批打包对齐钩子**：`NormalizedBatch` 与 `ShardAccumulator` 已携带 `slot_offsets` 元数据占位字段，二期可直接接入变长煮茧周期序列的动态打包（Packed Micro-Batch），确保不同打包切分方式与单条执行保持等价。
2. **双代际影子灰度回滚隔离钩子**：`EpochSpec` 已预留 `shadow_epoch_version` 可选字段，二期可在同一输入流上并行挂载影子代际累加器，在不干扰主代际权重的前提下完成新工艺参数灰度对比与一键切换。
3. **自适应离群车位降权与增量核对快照钩子**：`ReconciliationReport` 与 `SlubGuardPolicy` 已预留 `adaptive_decay_factor` 与 `snapshot_seq` 扩展字段，二期可基于连续窗口颣节率自动衰减不稳定车位权重，并按增量检查点加速大批量账本对账。
