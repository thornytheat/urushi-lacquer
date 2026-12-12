# 漆酚生漆精制晒漆成膜光泽硬度建模规范 (`urushi_lacquer`)

## 1. 领域数据契约

### 1.1 生漆晒漆观测样本 (`SapSample`)

| 字段名 | 类型 | 物理含义与约束 |
| :--- | :--- | :--- |
| `sample_id` | `str` | 全局唯一规范样本键，用于去重与确定性归约排序 |
| `sap_lot` | `str` | 生漆原料批次编号（如 `LOT-SX-202604`） |
| `vat_id` | `str` | 晒漆槽编号（如 `VAT-01`） |
| `stir_hour` | `float` | 搅拌精制小时时间戳，用于 `[window_start, window_end)` 窗口归属 |
| `urushiol_pct` | `float` | 漆酚质量百分比，合法有效区间 `(0.0, 100.0]` |
| `laccase_unit` | `float` | 漆酶活性（U/mL），合法有效区间 `[0.0, 500.0]` |
| `vat_temp_c` | `float` | 晒漆槽温度（°C），合法有效区间 `[-20.0, 90.0]` |
| `cure_rh_pct` | `float` | 阴干室相对湿度（%），合法有效区间 `[0.0, 100.0]`；`-999.0` 为典型失效湿度计哨兵 |
| `gloss_60deg` | `float` | 60° 成膜光泽度实测值（GU，回归目标 0） |
| `film_hardness` | `float` | 铅笔硬度映射分值（回归目标 1） |
| `sample_weight` | `float` | 样本基础权重，须大于 `0.0` |
| `is_padding` | `bool` | 空槽位填充标志；为 `True` 时强制零贡献 |
| `is_retracted` | `bool` | 迟到阴干检测撤回标志；为 `True` 时强制零贡献 |

### 1.2 双头成膜参数 (`FilmModelWeights`)

模型包含 10 个有序浮点参数：
- 光泽度回归头：`gloss_weights`（4 维对应 4 个归一化工艺特征）与 `gloss_bias`（1 维标量）。
- 铅笔硬度回归头：`hardness_weights`（4 维）与 `hardness_bias`（1 维）。

所有参数快照均通过固定 12 位小数序列化后计算 SHA-256 校验和，确保跨平台复现。

## 2. 数值与一致性不变量

1. **五态执行等价**：给定相同有效样本集合与初始权重，逐条执行（`batch_size=1`）、微批执行（`batch_size=k`）、合批执行（`batch_size=N`）、任意乱序执行、带极值空槽位填充的多分片执行，最终归约梯度与更新后参数最大绝对误差 `<= 1e-11`。
2. **哨兵与填充零泄露**：任何标记 `is_padding=True`、`is_retracted=True`、处于时间窗外或包含失效传感器哨兵/非有限值（`NaN`/`Inf`）的样本，其 `effective_mask` 恒为 `0.0`，不改变特征统计量、损失值与模型权重。
3. **版本隔离**：当激活规则版本从 `vA` 切换或回滚至 `vB` 后，携带 `vA` 标记的延迟微批梯度无法合入当前累积器，必须触发版本不匹配保护并隔离脏状态。
4. **账本幂等与乐观锁**：同一 `batch_id` 携带一致 `payload_digest` 重复提交时返回原提交结果且不重复更新权重；并发更新同一检查点携带过期 `revision` 时必须拒绝写入。
5. **线性时间与稳定内存**：样本量扩增时，全链路处理耗时与 `tracemalloc` 峰值内存随样本数 `N` 呈线性 `O(N)` 增长，跨分片累加状态保持 `O(1)` 常量空间。

## 3. CLI 命令契约

| 子命令 | 说明 | 输出格式 |
| :--- | :--- | :--- |
| `python3 -m urushi_lacquer.cli demo` | 在仿真晒漆数据集上执行全链路微批训练、起皱隔离与对账 | 结构化 JSON（含 `active_version`, `max_five_mode_drift`, `quarantined_count`, `reconcile_digest`） |
| `python3 -m urushi_lacquer.cli bench --items 1000 --batch-size 32` | 测量吞吐（`items_per_sec`）、P95 微批时延（`p95_latency_ms`）与 `tracemalloc` 峰值（`peak_kb`） | 结构化 JSON |
| `python3 -m urushi_lacquer.cli fault-replay` | 重放五态等价对拍、哨兵/填充隔离与规则版本回滚脏批拦截 | 结构化 JSON（`all_passed: true`） |
| `python3 -m urushi_lacquer.cli serve --host 0.0.0.0 --port 18611` | 启动多线程标准库 HTTP API 服务 | 长驻 HTTP 服务 |

## 4. HTTP 接口契约

- `GET /healthz` -> `200 OK`，返回 `status`, `service`, `active_version`, `checkpoint_count`。
- `GET /routes` -> `200 OK`，返回所有已注册方法与路径。
- `POST /api/lacquer/batches` -> `200 OK`（新建或幂等命中）/ `409 Conflict`（载荷摘要冲突或版本不匹配）/ `400 Bad Request`（非法 JSON 或字段缺失）。
- `GET /api/lacquer/checkpoints` -> `200 OK`，返回持久化检查点列表，支持 `?rule_version=<id>` 过滤。
- `POST /api/lacquer/versions/rollback` -> `200 OK`，请求体 `{"target_version": "..."}`，回滚激活版本并返回失效缓冲统计；目标不存在返回 `404 Not Found`。
- `POST /api/lacquer/reconcile` -> `200 OK`，对指定样本或默认晒漆批次执行批前后对账与五态等价校验，返回对账摘要。

## 5. 验收与回归基线

- 全量 `unittest` 覆盖七个业务子包及 CLI/HTTP 端到端链路，零失败且总耗时控制在 `1.0s` 以内。
- 所有模块保持纯 Python 3.11 标准库实现，零外部运行时依赖。
