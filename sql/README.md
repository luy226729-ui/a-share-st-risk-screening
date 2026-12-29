# 从原始 CSV 到建模数据

使用 MySQL 8.0，在专用空库 st_risk_review 执行。重复运行会重建该库中的同名派生表。原始数据由使用者自行取得授权。

将七份 UTF-8、CRLF、带表头的 CSV 放在 data/raw/，文件名见 01 中的 LOAD DATA。执行前将七处 data/raw/ 替换为本机输入目录的绝对路径，使用正斜杠。客户端和服务器需允许从该目录导入 LOCAL 文件。建议使用英文目录。每步检查结果，报错或出现数据转换警告时暂停。

1. `01_load_and_profile.sql`　建库、按文本导入七表，检查行数、重复键和空值。
2. `02_create_dwd_from_raw.sql`　清洗日期及金额，保留空值，统一市值单位。
3. `03_build_st_365d_labels.sql`　构建风险集和公告次日起 365 天标签。检查本期 16 条公告晚于执行的记录。
4. `04_build_features_12.sql`　生成 12 个特征和 Z-score，完整样本 26,156 条。
5. `05_build_time_split_manifest.sql`　按标签成熟日划分三轮实验。三轮时间检查应为 1，2024 未满观察期为 0。

## 导出

执行以下查询，结果按 UTF-8 CSV 导出为 model_experiment.csv，首行保留字段名，股票代码保持六位，日期采用 YYYY-MM-DD。避免用 Excel 重新保存。Notebook 从当前目录或上一级读取该文件。

```sql
SELECT * FROM st_risk_review.v_model_experiment
ORDER BY experiment, sample_role, stkcd, accper;
```

本期验收基准为 44,625 行、22 列。2021、2022、2024 财年评估组分别为 3,765、4,203、4,624 家，正例 43、20、69 家。实验间可重复使用同一公司年度。事件截止日取最大公告日，更新数据时应重新核实覆盖范围。
