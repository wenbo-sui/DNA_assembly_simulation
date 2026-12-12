# 人工细胞模拟框架

介观尺度、组合式的人工细胞模拟框架（设计见 `人工细胞模拟框架设计方案.md`）。
分子级模拟（oxDNA）只离线运行，用来提取参数，放在 `offline/`。

## 环境

```bash
poetry install          # Python 3.12–3.13
```

### 编译 oxDNA（仅 CPU）

oxDNA 源码与构建目录在 `project/.oxdna/`（已被 git 忽略），需要本地准备：

```bash
git clone https://github.com/lorenzo-rovigatti/oxDNA.git project/.oxdna/source
git -C project/.oxdna/source checkout 75ae96f0
cmake -S project/.oxdna/source -B project/.oxdna/build -DCMAKE_BUILD_TYPE=Release
cmake --build project/.oxdna/build -j
```

可执行文件位于 `project/.oxdna/build/bin/`（`oxDNA`、`confGenerator`、`DNAnalysis`）。

## 框架：第一阶段

```bash
poetry run pytest                                   # 解析解、守恒、梯度、端到端测试
poetry run python -c "from core.run import run; print(run('configs/phase1_membrane.json'))"      # 单个代表性囊泡
poetry run python -c "from core.run import run; print(run('configs/phase1_population.json'))"    # 分档群体 + 分裂
```

`run(config)` 是唯一入口：读取 JSON 配置（过程、初始状态、带来源的参数），
单位在接线时由 pint 换算，然后走融合路径（diffrax 刚性求解，可求梯度），返回 `xarray.Dataset`（群体字段维度为 `t × pop/bin`），
`attrs` 中记录各过程特征时间、配置哈希与 git 提交号，各变量的 `attrs['units']` 记录单位。

新增插件：在 `plugins/<族>/` 下写 `physics.py`（纯 JAX 函数）和 `process.py`（声明端口、单位、参数），
在配置的 `processes` 里写 `"模块:类名"`，不改 `core/`。

### 推断流程（模拟数据）

```bash
poetry run python analysis/run_phase1_synthetic.py      # 约 4 分钟，输出 output/analysis/phase1_synthetic/
```

用模型生成带噪声的浊度与 DLS 数据（配置 `configs/phase1_synthetic_fit.json`），拟合两组胶束投加量、留出一组检验预测，
再对每个参数做 profile likelihood，判断可辨识性。拿到真实数据后，只需把数据表换成 `data/processed/` 下的整洁表格。

### 显微镜实验（油酸囊泡，40× 倒置显微镜，各时间点重新取样）

模型配置 `configs/microscopy_oleate.json`（µm 尺度、多分散、持续搅拌），观测模型 `observables/microscopy.py`
（检测阈值、直径与长宽比测量误差、球柱体形状），分裂过程用 φ（不对称度）与 ε（泄漏）统一表示候选机制。

```bash
poetry run python analysis/run_microscopy_design.py      # 实验设计：能否区分 H1 对称 / H2 不对称 / H3 泄漏
```

真实数据：分割结果整理成两张表后用 `analysis/microscopy_data.py::to_counts` 转成计数表：

| 表 | 列 |
| --- | --- |
| 囊泡表（每个测到的囊泡一行） | `experiment, t_s, field, diameter_um, aspect_ratio` |
| 视野表（每个拍摄的视野一行，含空视野） | `experiment, t_s, field` |

`diameter_um` 为投影面积的等效直径，`aspect_ratio` 为长轴/短轴。

囊泡检测与直径测量（T/F 配对图像，T 定边界、F 打分筛选）的方法说明见 [`docs/VESICLE_METHOD_SHARE.md`](docs/VESICLE_METHOD_SHARE.md)。
该流程按圆拟合给出直径，导出到囊泡表时 `aspect_ratio` 记为 1；同一视野内的囊泡不是独立重复，需保留 `field`。

## 离线：oxDNA 最小示例

两条互补 10-nt 单链（`ACGTACGTAC` / `GTACGTACGT`），oxDNA2 模型，300 K，0.5 M 盐：

```bash
poetry run python offline/oxdna/run_minimal.py          # 默认盒子边长 20，输出到 output/minimal/
```

流程：`confGenerator` 随机放置 → MC 弛豫（`offline/oxdna/input/relax.in`）→ MD（`offline/oxdna/input/md.in`）→ 打印能量统计。
轨迹 `output/minimal/trajectory.dat` 可配合 `topology.top` 在 [oxView](https://sulcgroup.github.io/oxdna-viewer/) 中查看。

## 目录

| 路径 | 内容 |
| --- | --- |
| `core/` | 参数注册表、过程接口、融合路径、`run` 入口（新增组分时不改） |
| `plugins/<族>/` | 各插件：`physics.py` + `process.py` |
| `observables/` | 观测模型：薄球壳 RGD 光学、浊度、DLS（Z-average / PDI）、显微镜（检测、尺寸与形状）、噪声模型 |
| `configs/` | 实验配置 JSON |
| `docs/` | 方法文档（显微镜图像中的囊泡检测与尺寸分析） |
| `analysis/` | 推断：先验变换、多实验似然、MAP/MLE、Laplace、profile likelihood、模拟数据 |
| `offline/oxdna/` | oxDNA 输入与运行脚本 |
| `data/raw/`、`data/processed/` | 原始数据（只读）与清洗后的表格 |
| `tests/` | pytest |
| `output/` | 模拟输出（不入库） |
| `project/.oxdna/` | oxDNA 源码与构建（不入库） |
