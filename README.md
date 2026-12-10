> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 丝绸缫丝煮茧解舒张力微批梯度累积与重排等价引擎 (`cocoon_reel_accum`)

面向自动缫丝车间煮茧槽与多绪丝车位在线监测的纯 Python 3.11 标准库后端服务。系统针对绪丝解舒张力、丝胶溶失率与纤度偏差采样流，提供逐条、微批、合批、乱序与多车位分片五种提交形态下精确等价的梯度累积与异常隔离能力。

## 快速运行与测试

本项目零第三方依赖，仅使用 Python 3.11 标准库（`sqlite3`、`decimal`、`http.server`、`tracemalloc`、`unittest` 等），在本地环境可直接执行：

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地已安装 pytest，也可直接运行
pytest -q

# 运行端到端缫丝张力微批演示
PYTHONPATH=src python3 -m cocoon_reel_accum.cli demo

# 运行吞吐、P95 延迟与线性内存基准测试
PYTHONPATH=src python3 -m cocoon_reel_accum.cli bench --items 600 --batches 12

# 运行五态等价校验、规则切版回滚与迟到车位撤回重放
PYTHONPATH=src python3 -m cocoon_reel_accum.cli fault-replay

# 启动本地 HTTP 服务（默认监听 127.0.0.1:8000）
PYTHONPATH=src python3 -m cocoon_reel_accum.cli serve --host 127.0.0.1 --port 8000
```

## 架构与模块划分

代码位于 `src/cocoon_reel_accum/`，由 7 个物理独立、严格单向无环（DAG）的领域子包以及顶层编排层构成，每个子包均通过 `models.py` 与 `service.py` 暴露稳定公共接口：

1. `basin_batch_feed`：煮茧槽绪丝张力分片接入、因果时间窗水位截断、断绪/空槽填充掩码与规范排序键生成。
2. `sericin_mask_norm`：丝胶溶失率与解舒张力大基准偏置中心化缩放、零方差/空桶保护以及缺失哨兵零贡献隔离。
3. `slub_outlier_guard`：颣节与断丝脉冲离群检测、极端置信分防上下溢归一权重计算以及离群分片隔离。
4. `filature_shard_sum`：基于定点数高精度上下文（`decimal.Decimal`）的多车位分片归约、五态提交精确数值等价与迟到分片精确撤回。
5. `denier_weight_step`：纤度偏差微批梯度累积、梯度范数裁剪、权重衰减更新以及规则代际切换隔离。
6. `reel_epoch_ledger`：基于 SQLite WAL 模式的规则代际事件账本（`reel_epochs`、`basin_commits`、`retraction_log`、`epoch_aggregates`、`archive_checkpoints`、`archive_audit`），通过 `BEGIN IMMEDIATE` 乐观锁实现幂等提交、**按代次隔离的迟到分片撤回**、代际回滚与**系统裁决归档 + 审计凭据**。
7. `reel_equiv_bench`：五态等价对拍校验器与 `tracemalloc` 流式线性内存/P95 延迟探针。

顶层编排文件包括 `pipeline.py`（端到端流水线与代际下发）、`http_api.py`（标准库多线程 HTTP 接口）、`cli.py`（命令行入口）与 `__main__.py`。

## 数值对齐与状态治理机制

- **五态提交精确等价**：车位采样记录先生成规范确定性排序键，在 `filature_shard_sum` 内采用量化固定精度十进制累加器合并一阶与二阶中心矩，确保单条、微批、合批、乱序与多车位分片归约结果差值低于 `1e-12`。
- **大基准偏置与掩码零污染**：煮茧张力与水温读数常带有 `1e6` 级传感偏置；归一化阶段以锚点移位差值计算方差并对零方差与空桶进行保护，所有空槽填充位、断绪记录及哨兵值均被严格掩码置零，不改变有效样本统计量。
- **极端脉冲稳健加权**：颣节与落绪冲击产生的大幅置信得分采用平移最大值指数归一并施加下界保护，避免指数上溢或全零下溢。
- **因果水位与代际账本**：超出当前水位线的未来时间戳样本在接入阶段即被拦截隔离；规则版本在 SQLite WAL 账本内经 `BEGIN IMMEDIATE` 事务受控推进，并向下游 4 个模块同步生效代际，代际回滚时自动清除陈旧累加状态并恢复锚定权重。
- **代次隔离撤回与任意代次核账**：撤回记录以 `(epoch_version, commit_key)` 为作用域，旧代次撤回同名分片不会屏蔽（重启后也不会丢失）新代次同名分片；核账对任意代次（含历史代次）以“检查点 + 保留窗口”独立重放并与精确聚合逐项比对，真实偏离如实报告。
- **系统归档裁决与凭据**：`RetentionPolicy` 在“频繁归档提速核账”与“保留更长远期撤回窗口”之间裁决；归档压入精确 `Decimal` 检查点并写入哈希链审计凭据，长班次核账时延保持 `O(保留窗口)`，超出撤回窗口的归档分片以显式异常拒绝撤回。

## HTTP 服务接口与二期演进预留

服务统一挂载在 `/api/v1/reeling/` 前缀下，同时提供探活与路由清单：

- `GET /healthz`：服务健康状态、当前生效规则代际与数据库就绪探活。
- `GET /routes`：返回全部已注册 HTTP 路由与方法说明。
- `POST /api/v1/reeling/ingest`：提交一批煮茧槽绪丝张力采样记录，执行掩码清洗、归一化、离群隔离、分片归约与梯度步进，并返回批次摘要与账本提交凭证。
- `GET /api/v1/reeling/ledger`：查询当前规则代际、已提交分片数量、撤回记录数与最近批次摘要。
- `GET /api/v1/reeling/reconcile`：按指定代际或默认当前代际执行分片累加和与账本事件重放核对，输出核对误差与一致性状态；非活跃历史代次的真实偏离同样会被检出。
- `GET /api/v1/reeling/archive`：查看归档裁决策略、当前检查点（`archived_sha256`、撤回窗口起点）与归档审计凭据。
- `POST /api/v1/reeling/epoch-rollback`：基于乐观锁校验执行规则代际回滚或按代次归属的迟到分片撤回，隔离陈旧累加器并返回回滚后的生效代际快照。

二期演进预留详见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)，涵盖动态混长微批打包对齐、双代际影子灰度回滚隔离以及自适应离群车位降权增量快照。

## 容器化运行（可选）

如需在独立容器中启动 HTTP 服务（宿主机端口 `18451` 映射至容器 `8000`），可执行：

```bash
docker compose up -d --build
curl http://127.0.0.1:18451/healthz
```
