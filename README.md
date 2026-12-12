> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 漆酚生漆精制晒漆成膜光泽硬度微批梯度累积引擎 (`urushi_lacquer`)

面向传统生漆精制晒漆工艺的成膜品质建模与批处理数值对齐服务。系统对多晒漆槽采集的漆酚含量（`urushiol_pct`）、漆酶活性（`laccase_unit`）、槽温（`vat_temp_c`）与阴干湿度（`cure_rh_pct`）执行窗口切片、失效湿度计哨兵隔离、跨分片确定性梯度归约与微批累积更新，输出 60° 成膜光泽度（`gloss_60deg`）与铅笔硬度（`film_hardness`）的双头回归参数，并保障逐条、微批、合批、乱序与填充多分片五种执行路径的数值等价。

## 本地运行与验收

项目仅依赖 Python 3.11 标准库，无需安装外部依赖包，可直接在本地执行全量单元测试与命令行诊断：

```bash
# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若本地已安装 pytest，可直接执行
pytest -q

# 运行完整晒漆精制微批训练与对账演示
PYTHONPATH=src python3 -m urushi_lacquer.cli demo

# 运行吞吐、P95 时延与 tracemalloc 内存扩展基准
PYTHONPATH=src python3 -m urushi_lacquer.cli bench --items 1000 --batch-size 32

# 运行五态等价对拍与版本切换脏批隔离验证
PYTHONPATH=src python3 -m urushi_lacquer.cli fault-replay

# 启动本地 HTTP API 服务（监听 18611 端口）
PYTHONPATH=src python3 -m urushi_lacquer.cli serve --host 127.0.0.1 --port 18611
```

## 系统模块与分层架构

源码位于 `src/urushi_lacquer/`，按职责划分为七个物理隔离的子包，遵循严格单向无环依赖：

- `sap_partition`：多晒漆槽生漆样本时间窗切分（左闭右开搅拌精制时段）、微批与槽位分片、空槽位填充掩码构造。
- `urushiol_norm`：漆酚含量/漆酶活性/槽温湿度跨批平移缩放、失效湿度计哨兵过滤、零方差保护与填充零贡献约束。
- `sunning_merge`：跨晒漆槽分片梯度确定性归约，结合规范样本键排序与高精度定点累加器，确保五种调度拓扑结果一致。
- `cure_scheduler`：成膜光泽与铅笔硬度微批梯度累积、全局范数裁剪、阴干轮次衰减步长调度与规则版本一致性校验。
- `gloss_inspector`：批间光泽硬度偏移门禁、异常起皱生漆分片自动降权隔离、迟到阴干检测撤回与版本回滚清理。
- `lacquer_repo`：SQLite WAL 模式规则版本与槽位检查点持久化账本，提供批次幂等提交与乐观锁并发保护。
- `film_replay`：批前后成膜对账摘要、五态等价对拍器与 O(N) 扩展性能基准。

## HTTP 服务接口

服务默认监听 `18611` 端口，提供健康检查、路由清单及晒漆核心业务接口：

- `GET /healthz`：查询服务存活状态与当前生效规则版本。
- `GET /routes`：列出服务暴露的所有 HTTP 路由。
- `POST /api/lacquer/batches`：提交一批晒漆槽观测记录，执行归一化、分片归约、起皱巡检、参数步进与幂等入账。
- `GET /api/lacquer/checkpoints`：按规则版本查询已持久化的成膜模型检查点及乐观锁修订号。
- `POST /api/lacquer/versions/rollback`：将精制规则版本回滚至指定历史版本，并隔离未完成的高版本累积器。
- `POST /api/lacquer/reconcile`：执行批前后指标对账与五态等价一致性验证，返回结构化摘要。

## 核心数据契约与文档

详细字段定义、数学约束、边界异常处理与二期扩展接口请参见：

- `docs/DESIGN.md`：架构拓扑、数值对齐机理、状态持久化与并发隔离设计。
- `docs/SPEC.md`：数据模型契约、状态机迁移、HTTP/CLI 协议与验收基线。

## 容器化部署（可选）

如需在隔离容器环境中运行 HTTP API 服务，可使用随附的容器编排配置：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18611/healthz
docker compose down --remove-orphans
```
