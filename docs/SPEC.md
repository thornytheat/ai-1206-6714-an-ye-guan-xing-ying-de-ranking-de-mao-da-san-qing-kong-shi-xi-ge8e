# 暗夜观星营地精排与重排技术规格 (`SPEC`)

## 1. 数据结构与特征契约

### 1.1 观测上下文 (`ExpeditionContext`)
- `expedition_id: str`：非空观测活动标识。
- `max_bortle_class: int`：可接受光害等级上限，整数范围 `[1, 9]`。
- `aperture_mm: float`：望远镜主镜孔径（毫米），必须 `> 0.0`。
- `preferred_terrains: tuple[str, ...]`：优先地貌列表，元素取自 `{"alpine", "desert", "plateau", "coastal"}`。
- `obs_start_utc: int` / `obs_end_utc: int`：由 ISO-8601 字符串（支持 `Z` 与 `±HH:MM`）归一的 UTC 纪元秒，严格约束为半开区间 `[obs_start_utc, obs_end_utc)`，满足 `obs_start_utc < obs_end_utc`。
- `slate_size: int`：期望输出终排数量，整数范围 `[1, 50]`。

### 1.2 营地遥测特征向量 (`CampTelemetry`)
- 特征维度顺序固定为 5 维：`[sqm_mag, cloud_cover_idx, seeing_arcsec, horizon_clearance_deg, wind_gust_mps]`。
- `sqm_mag`：天空质量仪亮度（mag/arcsec²），合法常规区间 `[16.5, 22.5]`。
- `cloud_cover_idx`：总云量指数，合法区间 `[0.0, 1.0]`。
- `seeing_arcsec`：大气视宁度（角秒），合法区间 `(0.0, 8.0]`。
- `horizon_clearance_deg`：地平线可观测仰角余量（度），合法区间 `[0.0, 90.0]`。
- `wind_gust_mps`：瞬时阵风（m/s），合法区间 `[0.0, 35.0]`。
- 月落暗夜窗 `[moonset_start_utc, moonset_end_utc)` 与晴空窗 `[clear_start_utc, clear_end_utc)` 均为半开 UTC 区间；若任一区间 `start >= end`，则该营地进入隔离清单并标记原因码 `ERR_INVALID_HALF_OPEN_WINDOW`。

## 2. 核心数学定义与容限

### 2.1 在线 Welford 归一化
对第 $k$ 维特征样本序列 $\{x_i\}_{i=1}^N$：
- $\mu_i = \mu_{i-1} + \frac{x_i - \mu_{i-1}}{i}$
- $M_{2,i} = M_{2,i-1} + (x_i - \mu_{i-1})(x_i - \mu_i)$
- 总体方差 $\sigma^2 = \frac{M_{2,N}}{N}$（若 $N < 1$ 则使用先验均值与方差），标准差 $\sigma_{\text{safe}} = \sqrt{\max(0.0, \sigma^2) + \epsilon}$，其中 $\epsilon = 10^{-8}$。
- 标准化特征 $z_k = \frac{x_k - \mu_k}{\sigma_{\text{safe},k}}$。推理期锁定冻结统计量，不随同批次其他样本漂移。

### 2.2 平移稳定 Softmax、温度校准与自由能拒识
给定候选原始得分向量 $\mathbf{s} = (s_1, \dots, s_M)$ 与温度参数 $T > 0$：
- $\tilde{s}_j = \frac{s_j}{T}$，$\tilde{s}_{\max} = \max_j \tilde{s}_j$
- $\text{LogSumExp}(\mathbf{s} / T) = \tilde{s}_{\max} + \ln \sum_{j=1}^M \exp(\tilde{s}_j - \tilde{s}_{\max})$
- 校准概率 $p_j = \exp(\tilde{s}_j - \text{LogSumExp}(\mathbf{s} / T))$，并在 `Decimal(1e-12)` 量化格点上把微小残差吸收到最大概率项上以保证 $\sum_{j=1}^M p_j = 1.000000000000$。
- 相对 `Decimal(prec=50)` 参考基线的最大绝对误差 `< 1e-9`。
- 单个候选在 4 类天空质量原型通道（深空极暗、高原良夜、海岸轻霾、城郊光害）上的通道对数得分向量 $\mathbf{u}_j \in \mathbb{R}^4$ 用于计算 Helmholtz 自由能：
  $$F(x_j) = -T \cdot \text{LogSumExp}(\mathbf{u}_j / T)$$
  当 $F(x_j) > E_{\text{ood}}$（默认 `-1.45`）或物理边界越界时，触发 `OOD_REJECTED` 拒识。

### 2.3 Hamilton 最大余额配额与滑动窗口打散
设有效可排候选中各地貌需求权重为 $w_t$，目标容量 $K = \min(\text{slate\_size}, |\text{eligible}|)$：
- 理论配额 $q_t = K \cdot \frac{w_t}{\sum_u w_u}$，先取整数部分 $\lfloor q_t \rfloor$，剩余名额 $R = K - \sum_t \lfloor q_t \rfloor$ 按小数余额 $q_t - \lfloor q_t \rfloor$ 降序（同余数按地貌字典序）逐一补齐，严格满足 $\sum_t Q_t = K$。
- 滑动窗口尺寸 $W$ 内限制同地貌出现次数 $\le c_{\text{terrain}}$、同 Bortle 等级 $\le c_{\text{bortle}}$，若受限于供给不足需放松窗口则标记 `WINDOW_RELAXED` 或 `QUOTA_RELAXED`。

### 2.4 半开窗交集与晴空衰减重排
有效观测净窗口为三区间半开交集：
$$I_j = [\text{obs\_start}, \text{obs\_end}) \cap [\text{moonset\_start}, \text{moonset\_end}) \cap [\text{clear\_start}, \text{clear\_end})$$
交集时长 $L_j = \max(0, \text{end}(I_j) - \text{start}(I_j))$（秒），覆盖率 $r_j = \frac{L_j}{\text{obs\_end} - \text{obs\_start}}$。
以窗口剩余中点偏移 $\Delta t_j$（分钟）与半衰期 $H$ 计算时效衰减因子：
$$d_j = r_j \cdot 2^{-\Delta t_j / H}$$
终排分 $\text{final\_score}_j = (1 - \alpha)\,\text{fine\_prob}_j + \alpha\, d_j$。若候选池为空或无任何营地满足最低净晴空时长，返回安全状态码 `EMPTY_POOL` / `ALL_OOD_REJECTED` / `NO_CLEAR_WINDOW`，不产生除零异常。

### 2.5 光害校准凭据、收缩融合与置信带闸门
校准样本来自**独立的当夜校准样本台账**（`light_calibration_samples`），与当批候选营地严格分离：候选批次的构成变化不会移动用于裁定同一营地拒识的当夜估计，从源头杜绝候选构成带偏。

- **适用范围裁定（先验 vs 当夜样本）**：对特征 $k$，设全局策略先验 $(\mu_0, \sigma_0)$ 的有效样本量为 $\kappa$，当夜有效（未撤回）样本数为 $n$，当夜 Welford 统计量为 $(\mu_n, \sigma_n^2)$。
  - 当 $n < n_{\min}$（`min_nightly_samples`，默认 3）：凭据来源标记 `global_prior_only`，融合统计量等于先验，先验仅用于归一化，**不产生可执行置信带**（`band_enforceable=false`），光害闸门一律放行。
  - 当 $n \ge n_{\min}$：凭据来源标记 `shrinkage_blend`，先验权重 $w_0=\kappa/(\kappa+n)$，当夜权重 $w_n=n/(\kappa+n)$：
    $$\mu_f = w_0\mu_0 + w_n\mu_n, \qquad \sigma_f^2 = \underbrace{w_0\sigma_0^2 + w_n\sigma_n^2}_{\text{组内}} + \underbrace{w_0 w_n(\mu_0-\mu_n)^2}_{\text{组间分歧}}$$
- **SQM 置信带**：仅对天空质量特征 `sqm_mag` 构建，临界值取自由度 $\nu=\kappa+n-1$ 的 Student-t 分位数 $t_{(1+\gamma)/2,\,\nu}$（$\gamma$ 为 `confidence_level`，默认 0.95，分位数由正则化不完全 Beta 函数在标准库内实现）：
  $$\text{band} = [\,\mu_f - t\,\sigma_{f,\text{safe}},\ \mu_f + t\,\sigma_{f,\text{safe}}\,]$$
- **光害上限闸门**：Bortle 等级 $b$ 对应 SQM 下限（越暗 SQM 越高）$L_b$。仅当凭据可执行且置信带**下界** $\text{band}_{\text{lower}} < L_b$ 时，营地以 `LIGHT_BAND_EXCEEDS_BORTLE_LIMIT` 拒绝入榜；下界不低于上限则整段不确定性都与该等级相容，放行。
- **凭据指纹与冻结统计量**：对先验、当夜有效样本明细、撤回样本 ID 与闸门参数做规范哈希得到 `evidence_fingerprint`；精排消费的冻结 Welford 统计量由同一凭据逐特征导出，归档排单原样嵌入该凭据。
- **样本撤回**：样本为软撤回（审计行永久保留，置 `is_revoked`）。撤回后新凭据不再包含该样本，指纹随之改变；精排缓存键包含凭据指纹，因此受影响凭据不可能被新排单复用。历史排单仍持有自己归档时嵌入的凭据，不受后续撤回影响。

## 3. 错误码与状态传播规范
- `ERR_INVALID_EXPEDITION` (HTTP 400)：观测参数缺失、类型错误或时间窗口 `start >= end`。
- `ERR_INVALID_HALF_OPEN_WINDOW` (隔离原因码)：单条营地月落或晴空窗口无效。
- `OOD_REJECTED` (拒识原因码)：自由能超阈或光害传感器越界。
- `LIGHT_BAND_EXCEEDS_BORTLE_LIMIT` (光害闸门拒识原因码)：SQM 校准置信带下界越过营地 Bortle 等级的光害上限。
- `LIGHT_BAND_ALL_REJECTED` (空池安全状态码)：光害置信带闸门拒绝了全部候选。
- `ERR_INVALID_CALIBRATION_SAMPLE` (HTTP 400)：校准样本字段缺失、格式错误或特征名非 `sqm_mag`。
- `ERR_DUPLICATE_CALIBRATION_SAMPLE` (HTTP 409)：校准样本 ID 重复注册。
- `ERR_CALIBRATION_SAMPLE_NOT_FOUND` (HTTP 404)：撤回目标样本不存在。
- `ERR_SLATE_RUN_NOT_FOUND` (HTTP 404)：replay 的 `run_id` 无归档记录。
- `ERR_MISSING_BORTLE_SQM_FLOOR` (HTTP 400)：策略缺少某 Bortle 等级的 SQM 下限配置。
- `ERR_STALE_POLICY_VERSION` (HTTP 409 / 400)：发布或回滚传入过期版本号。
- `ERR_CYCLE_DETECTED` (HTTP 400)：阶段依赖图存在环路。
- `ERR_ARCHIVE_EXPORT_FALLBACK` (降级标志)：导出路径不可写时保留数据库记录并回退响应。

## 4. 归档回溯与回滚重放不变式
- 每次排单在同一 SQLite WAL 事务内写入终排、逐营地决策与 `calibration_evidence_json` / `evidence_fingerprint`，保证归档凭据与精排实际凭据逐字节一致。
- `GET /api/astro/replay?run_id=...`（CLI `replay --run-id`）只读取归档快照、**不重算**：策略回滚或样本撤回后，仍能拿回该排单当时的排名结果与凭据，并通过 `matches_active_policy` 标注其与当前生效策略哈希是否一致。
- 校准样本的注册、撤回与排单归档均经 `BEGIN IMMEDIATE` 串行事务；并发提交由乐观版本锁与 WAL 写锁裁定，不产生丢失更新。
