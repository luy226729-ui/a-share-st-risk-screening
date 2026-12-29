-- ST 预警：按预测日与 365 天标签成熟日建立时间切分清单。
-- 前提：04_build_features_12.sql 已通过验收，主分析样本为 26,156 行。
-- 同一张 mart_model_12_complete 表用于 5/9/10/12 组特征比较。
-- 两轮历史验证用于选择模型与特征组；前 5% 核查比例事先固定。
-- 2024 财年按时间切出用于回测；该年份曾在较早方案中被查看过，
-- 因此当前修订版不能把它称为完全未接触过的盲测。
-- 每轮训练标签必须在该轮最早的验证/测试预测日之前成熟。
-- 2023 财年留作时间缓冲，不参与最终训练或测试。
-- 本脚本只重建派生的切分清单，不更改样本或标签。

USE st_risk_review;

DROP TABLE IF EXISTS mart_eval_manifest;
CREATE TABLE mart_eval_manifest AS
SELECT 'cv_2021' AS experiment, 'train' AS sample_role,
       stkcd, accper, fiscal_year, predict_date,
       DATE_ADD(predict_date, INTERVAL 365 DAY) AS label_mature_date,
       st_next_365d
FROM mart_model_12_complete WHERE fiscal_year BETWEEN 2018 AND 2019
UNION ALL
SELECT 'cv_2021', 'eval', stkcd, accper, fiscal_year, predict_date,
       DATE_ADD(predict_date, INTERVAL 365 DAY), st_next_365d
FROM mart_model_12_complete WHERE fiscal_year=2021
UNION ALL
SELECT 'cv_2022', 'train', stkcd, accper, fiscal_year, predict_date,
       DATE_ADD(predict_date, INTERVAL 365 DAY), st_next_365d
FROM mart_model_12_complete WHERE fiscal_year BETWEEN 2018 AND 2020
UNION ALL
SELECT 'cv_2022', 'eval', stkcd, accper, fiscal_year, predict_date,
       DATE_ADD(predict_date, INTERVAL 365 DAY), st_next_365d
FROM mart_model_12_complete WHERE fiscal_year=2022
UNION ALL
SELECT 'holdout_2024', 'train', stkcd, accper, fiscal_year, predict_date,
       DATE_ADD(predict_date, INTERVAL 365 DAY), st_next_365d
FROM mart_model_12_complete WHERE fiscal_year BETWEEN 2018 AND 2022
UNION ALL
SELECT 'holdout_2024', 'eval', stkcd, accper, fiscal_year, predict_date,
       DATE_ADD(predict_date, INTERVAL 365 DAY), st_next_365d
FROM mart_model_12_complete WHERE fiscal_year=2024;

ALTER TABLE mart_eval_manifest
  ADD PRIMARY KEY (experiment, sample_role, stkcd, accper);

-- 按实验读取的宽视图：切分身份 + 完整的建模宽表字段。
-- 同一公司年度会在不同实验中重复出现；取数时必须筛选 experiment。
CREATE OR REPLACE VIEW v_model_experiment AS
SELECT m.experiment, m.sample_role, f.*
FROM mart_eval_manifest m
JOIN mart_model_12_complete f
  ON f.stkcd=m.stkcd AND f.accper=m.accper;

-- 验收 1：六个训练/验证/测试组的样本数和正例数。
SELECT experiment, sample_role,
       MIN(fiscal_year) AS first_fiscal_year,
       MAX(fiscal_year) AS last_fiscal_year,
       COUNT(*) AS n,
       SUM(st_next_365d=1) AS positives,
       SUM(st_next_365d=0) AS negatives
FROM mart_eval_manifest
GROUP BY experiment, sample_role
ORDER BY experiment, sample_role;

-- 验收 2：每轮训练标签的最晚成熟日必须早于验证/测试的最早预测日。
SELECT experiment,
       MAX(CASE WHEN sample_role='train' THEN label_mature_date END)
         AS last_train_label_mature_date,
       MIN(CASE WHEN sample_role='eval' THEN predict_date END)
         AS first_eval_predict_date,
       MAX(CASE WHEN sample_role='train' THEN label_mature_date END)
         < MIN(CASE WHEN sample_role='eval' THEN predict_date END)
         AS no_label_time_leakage
FROM mart_eval_manifest
GROUP BY experiment
ORDER BY experiment;

-- 验收 3：2024 测试样本的 365 天窗口已被 ST 事件文件完整覆盖。
SELECT COUNT(*) AS test_rows,
       SUM(label_mature_date > (SELECT MAX(annoudt) FROM dwd_st))
         AS incomplete_test_label_windows
FROM mart_eval_manifest
WHERE experiment='holdout_2024' AND sample_role='eval';
