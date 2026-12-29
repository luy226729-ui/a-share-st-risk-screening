# 数据来源与字段

本项目使用国泰安（CSMAR）的沪深 A 股数据。复现需自行取得七张表的访问权限。原始财报、个股名单与建模 CSV 均在本地处理。

## 输入文件

七份 CSV 放在 `data/raw/`。按以下顺序排列每张表的字段，第一行为表头。MySQL 按列位置读取。使用 UTF-8、逗号分隔、双引号包裹文本、CRLF 换行。删除额外的中文说明行和单位行。缺失金额保留空白，股票代码保留六位。

**资产负债表** · `raw_balance_sheet.csv`

`Stkcd, ShortName, Accper, Typrep, A001101000, A001100000, A001000000, A002100000, A002000000, A003103000, A003105000, A003000000`

**利润表** · `raw_income_statement.csv`

`Stkcd, ShortName, Accper, Typrep, B001101000, B001211000, B001211101, B001000000, B002000000`

**现金流量表** · `raw_cash_flow.csv`

`Stkcd, ShortName, Accper, Typrep, C001000000, C002006000`

**上市公司基本信息年度表** · `raw_company_basic.csv`

`Symbol, ShortName, EndDate, SecurityID, IndustryName, IndustryCode, IndustryNameC, IndustryCodeC, LISTINGDATE, LISTINGSTATE`

**特别处理变动表** · `raw_special_treatment.csv`

`Stkcd, Stknmebc, Stknmeac, Chgtype, Annoudt, Execudt, Chgreas, Chgrsdis`

**年度市场行情** · `raw_market_annual.csv`

`Stkcd, Trdynt, Clsdt, Yclsprc, Ysmvttl, Yarkettype`

**年报公告日期** · `raw_report_date.csv`

`Stkcd, Stknme, Reptyp, Accper, Annodt`

财务报表使用 A 类合并报表。金额以元计，年度市值以千元计，清洗时乘 1,000。年度行情的月日与交易年份拼接。完整转换见 [清洗脚本](../sql/02_create_dwd_from_raw.sql)。

## 建模输入

按 [SQL 执行顺序](../sql/README.md) 生成 `v_model_experiment`，导出到仓库根目录的 `model_experiment.csv`。每行对应一个实验中的一家公司和一个财年。同轮内以下四个字段联合唯一：`experiment`、`sample_role`、`stkcd`、`accper`。

| 字段 | 含义 |
|---|---|
| experiment、sample_role | 实验名称及训练或评估角色。只在同一实验内配对训练和评估 |
| stkcd、accper、fiscal_year | 六位股票代码、财年末日期、财年 |
| predict_date、st_next_365d | 年报公告日及次日起 365 天内是否公告从正常转为 ST 或 \*ST（AB、AD）。发生记 1，未发生记 0 |
| industrycode、industryname | 行业代码与名称，供分组复盘 |
| x1、x2、x3 | 营运资本、未分配利润、利润总额加利息费用，各除以总资产 |
| x4、x5 | 年末市值 / 总负债、营业收入 / 总资产 |
| cf1、cf2 | 经营现金流净额分别除以流动负债和总资产 |
| fcf_ratio、insolvent | 经营现金流净额减资本开支后除以总资产。总负债大于总资产时记 1，否则记 0 |
| rev_growth_yoy | 相邻财年营业收入同比增速，要求上年收入为正 |
| net_roa、cash_current_liab | 净利润 / 总资产、货币资金 / 流动负债 |
| z_score | 1.2x1 + 1.4x2 + 3.3x3 + 0.6x4 + 0.999x5，数值越小风险越高 |

## 样本验收

| 实验 | 训练财年 | 训练行数 | 评估财年 | 评估行数 | 评估事件数 |
|---|---|---:|---|---:|---:|
| cv_2021 | 2018–2019 | 5,933 | 2021 | 3,765 | 43 |
| cv_2022 | 2018–2020 | 9,066 | 2022 | 4,203 | 20 |
| holdout_2024 | 2018–2022 | 17,034 | 2024 | 4,624 | 69 |

各轮最晚训练标签成熟日早于首个评估日。完整样本要求 12 项特征均可用，因此结果只适用于通过筛选的公司。上述数量对应本次数据快照，更新数据时需重新核对观察期并检查 Notebook 中的固定断言。
