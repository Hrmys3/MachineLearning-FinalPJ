# 训练入口新增 `--seed` 覆盖：改动说明

## 一句话

给训练入口补一个 `--seed N` 命令行参数，和已有的 `--budget` / `--output` 保持同一模式，
使得做种子重复实验时不必再复制 YAML 配置文件。

## 为什么值得加

仓库现有的训练入口只支持 `--budget` 和 `--output` 覆盖，**没有种子**。
而要改种子只能：复制一份 `configs/lift/default.yaml` → 改 `train.seed` → `--config` 指过去。

本次做种子对照（seed 42 vs 43）时就是这么绕的，副作用有三个：

1. 每次换种子都多出一个 YAML 副本，容易和真正的"实验配置"混淆；
2. 副本里其它字段（`train.output`、`train.budget`）也一并被复制，容易出现"以为改了、其实没改"的错配；
3. 报告里写"seed 43"时，读者看不出这个种子是通过哪个配置文件施加的。

加一个参数就消除了这层间接。

## 改动内容（3 个文件，+18 / −1）

| 文件 | 改动 |
|---|---|
| `src/mlpj/lift/train/train_act_lift.py` | 新增 `--seed` 参数 + 覆盖 `config['train']['seed']`（+3 行） |
| `tests/lift/test_training_cli.py` | 新增 `test_seed_override` 与 `test_invalid_seed`（+14 行） |
| `README.md` | 训练入口说明补上 `--seed N`（1 行） |

```diff
     parser.add_argument("--output", type=Path, help="新训练输出目录；覆盖train.output")
+    parser.add_argument("--seed", type=int, help="训练随机种子；覆盖train.seed")
     cli = parser.parse_args()
     config = load_config(cli.config)
     if cli.budget is not None:
         config['train']['budget'] = cli.budget
     if cli.output is not None:
         config['train']['output'] = str(cli.output)
+    if cli.seed is not None:
+        config['train']['seed'] = cli.seed
     return config
```

## 用法

```bash
# 以前：复制 YAML 再改
cp configs/lift/default.yaml configs/lift/seed43.yaml
sed -i 's/^  seed: 42/  seed: 43/' configs/lift/seed43.yaml
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py \
  --config configs/lift/seed43.yaml --budget 50 --output outputs/lift/act_lift50_s43_v1

# 现在：直接给参数
ACT_PRETRAINED=1 python scripts/lift/train/train_act_lift.py \
  --seed 43 --budget 50 --output outputs/lift/act_lift50_s43_v1
```

覆盖后的种子会随 `config` 一起写入 `output/.../config.json` 与 checkpoint 的
`training_seed` 字段，所以事后能追溯，和现有 `--budget` / `--output` 的行为一致。

## 兼容性

**纯增量，不改变任何现有行为。**

- 不传 `--seed` 时 `cli.seed is None`，`config` 与改动前逐字段相同——原有的
  `test_yaml_fallback` 与 `test_budget_and_output_override` 不受影响；
- 所有现有调用方（`scripts/lift/train/train_act_lift.py` 包装器、
  `src/mlpj/lift/tools/benchmark_speed.py`、`tests/lift/test_speed_options.py`）
  都不传 `--seed`，无需修改；
- 参数类型为 `int`，非法值由 argparse 以退出码 2 拒绝，与 `--budget` 一致。

## 验证情况

已做（在全新克隆上）：

- `git apply --check` 通过，`git apply` 后 `git diff --stat` 为 3 文件 / +18 −1
- `git diff --check` 无空白错误
- 两个改动文件 `python -m py_compile` 通过

**未做（需要项目环境）**：单元测试本身没有执行。这台 Windows 机器没有
torch / h5py，而 `train_act_lift` 在模块顶层导入它们，测试无法在此运行。
请在 Linux/CUDA 环境（或现有 WSL `ml` 环境）执行：

```bash
python -m unittest tests.lift.test_training_cli -v
```

预期 5 项通过（原有 3 项 + 新增 2 项）。

## 已知边界

传入负数种子时，`argparse` 会接受，但会在 `np.random.seed(-1)` 处抛出 `ValueError`。
本次为保持最小改动没有加校验；如果希望入口直接拒绝，可以再加两行：

```python
if cli.seed is not None and cli.seed < 0:
    parser.error("--seed 必须是非负整数")
```

## 建议的提交信息

```
feat(lift): allow overriding the training seed from the CLI

The training entry already accepts --budget and --output overrides, but
changing the seed required duplicating configs/lift/default.yaml. Add a
--seed override following the same pattern, plus two CLI tests and the
README note. No behaviour change when the flag is omitted.
```

## 建议在 HANDOFF_LIFT.md 补一句

> 训练入口新增 `--seed N` 覆盖 `train.seed`，与 `--budget` / `--output` 同一模式；
> 覆盖值写入 `config.json` 与 checkpoint 的 `training_seed`。用于种子重复实验，
> 不再需要复制 YAML。验证：`tests/lift/test_training_cli.py` 共 5 项。

## 交接方式

补丁文件：`seed-cli.patch`（相对仓库根目录）

```bash
cd <仓库根目录>
git apply --check seed-cli.patch   # 先检查
git apply seed-cli.patch           # 再应用
python -m unittest tests.lift.test_training_cli -v
```

补丁基于 `main` 分支 `21acae1`（Add files via upload）。若期间 `main` 有新提交，
`git apply` 可能会因上下文变化失败，改用 `git apply --3way` 一般能自动合并。
