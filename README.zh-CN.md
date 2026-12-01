# RQDP

本仓库提供论文《面向可信计数查询的冲突数据自适应核验方法》的代码、谓词数据和实验汇总。

- [`src/`](src/) 包含 RQDP、RQDP-A 和对照方法。[RBG 选择器](artifacts/v27/)用于较大批次。
- [`data/`](data/) 包含 Flights、UniAssets、Hospital、Beers 和 Stock 的谓词数据。数据来源和字段见 [DATA_CARD.md](DATA_CARD.md)。
- [`scripts/`](scripts/) 包含精确规划、对照实验和 Stock 的运行脚本。
- [`results/kais/`](results/kais/) 包含核验成本、首动作耗时、查询质量及规模扩展实验的汇总 CSV。

建议使用 Python 3.12。安装依赖和试跑命令见[英文说明](README.md)。
