-- ST 预警：12 个候选特征与固定的分组消融样本。
-- 前提：03_build_st_365d_labels.sql 的三组验收已经通过。
-- 只重建 mart_features_12 和 mart_model_12_complete；不修改原始表、清洗表或标签表。
-- 每个特征只使用预测日（年报公布日）之前可获得的财年信息。
-- X3=(利润总额+利息费用)/总资产，是用现有报表字段重构的 EBIT/资产。
-- 财务费用 fin_exp 不是利息费用，不得代入 X3；原始空白必须保持 NULL。
-- 盈余公积不并入主口径 X2；X2=(未分配利润/总资产)。
-- 第 5/9/10/12 特征组应在同一批完整样本上训练和比较。

USE st_risk_review;

DROP TABLE IF EXISTS mart_features_12;
CREATE TABLE mart_features_12 AS
SELECT q.*,
       1.2*q.x1 + 1.4*q.x2 + 3.3*q.x3 + 0.6*q.x4 + 0.999*q.x5
         AS z_score
FROM (
  SELECT l.stkcd, l.accper, l.fiscal_year, l.predict_date,
         l.st_next_365d,
         o.industrycode, o.industryname,
         -- Altman 的五个比率。市值已经在 DWD 转换为人民币元。
         (o.current_assets-o.current_liab)/o.total_assets AS x1,
         o.retained_earn/o.total_assets AS x2,
         CASE WHEN o.interest_exp IS NULL OR o.total_profit IS NULL
              THEN NULL
              ELSE (o.total_profit+o.interest_exp)/o.total_assets
         END AS x3,
         CASE WHEN o.total_liab>0 THEN o.mktcap_cny/o.total_liab
              ELSE NULL END AS x4,
         o.revenue/o.total_assets AS x5,
         -- 三个现金流比率及资不抵债状态。
         CASE WHEN o.current_liab>0
              THEN o.operating_cashflow/o.current_liab ELSE NULL END AS cf1,
         o.operating_cashflow/o.total_assets AS cf2,
         (o.operating_cashflow-o.capex)/o.total_assets AS fcf_ratio,
         (o.total_liab>o.total_assets) AS insolvent,
         -- 必须有相邻上一财年的可用营业收入；不跨年填补。
         CASE WHEN prev.revenue>0 AND o.revenue IS NOT NULL
              THEN (o.revenue-prev.revenue)/prev.revenue
              ELSE NULL END AS rev_growth_yoy,
         o.net_profit/o.total_assets AS net_roa,
         CASE WHEN o.current_liab>0 THEN o.cash/o.current_liab
              ELSE NULL END AS cash_current_liab
  FROM mart_st_label_365 l
  JOIN mart_observation o
    ON o.stkcd=l.stkcd AND o.accper=l.accper
  LEFT JOIN dwd_income prev
    ON prev.stkcd=o.stkcd
   AND prev.accper=DATE_SUB(o.accper, INTERVAL 1 YEAR)
   AND prev.typrep='A'
) q;
ALTER TABLE mart_features_12 ADD PRIMARY KEY (stkcd, accper);
ALTER TABLE mart_features_12 ADD INDEX idx_year_label (fiscal_year, st_next_365d);

-- 最终建模宽表（mart_model_12_complete）：一行=一家公司、一个财年，
-- 包含股票代码、财年、预测日、ST 标签、行业、12 个特征及 Z 分数。
-- 分组消融统一样本：2018 年起利息费用覆盖较完整；12 个特征均可计算。
-- 2011-2017 年原则上不进入严格 X3 主分析；2025 年标签窗口未满。
-- 同一张表中分别取 x1-x5、前 9、前 10、全部 12 列做模型对比。
DROP TABLE IF EXISTS mart_model_12_complete;
CREATE TABLE mart_model_12_complete AS
SELECT * FROM mart_features_12
WHERE fiscal_year>=2018
  AND x1 IS NOT NULL AND x2 IS NOT NULL AND x3 IS NOT NULL
  AND x4 IS NOT NULL AND x5 IS NOT NULL
  AND cf1 IS NOT NULL AND cf2 IS NOT NULL
  AND fcf_ratio IS NOT NULL AND insolvent IS NOT NULL
  AND rev_growth_yoy IS NOT NULL AND net_roa IS NOT NULL
  AND cash_current_liab IS NOT NULL;
ALTER TABLE mart_model_12_complete ADD PRIMARY KEY (stkcd, accper);
ALTER TABLE mart_model_12_complete ADD INDEX idx_year_label (fiscal_year, st_next_365d);

-- 验收 1：标签表与特征表行数应相等；主分析样本应小于特征表。
SELECT (SELECT COUNT(*) FROM mart_st_label_365) AS labeled_rows,
       (SELECT COUNT(*) FROM mart_features_12) AS feature_rows,
       (SELECT COUNT(*) FROM mart_model_12_complete) AS complete_case_rows;

-- 验收 2：逐项记录缺失造成的样本损失；这是质量审计，不改变任何数据。
SELECT COUNT(*) AS n_2018_plus,
       SUM(x1 IS NULL) AS missing_x1,
       SUM(x2 IS NULL) AS missing_x2,
       SUM(x3 IS NULL) AS missing_x3,
       SUM(x4 IS NULL) AS missing_x4,
       SUM(x5 IS NULL) AS missing_x5,
       SUM(cf1 IS NULL) AS missing_cf1,
       SUM(cf2 IS NULL) AS missing_cf2,
       SUM(fcf_ratio IS NULL) AS missing_fcf_ratio,
       SUM(rev_growth_yoy IS NULL) AS missing_rev_growth,
       SUM(net_roa IS NULL) AS missing_net_roa,
       SUM(cash_current_liab IS NULL) AS missing_cash_current_liab
FROM mart_features_12 WHERE fiscal_year>=2018;

-- 验收 3：各年正负样本，用于决定训练、验证、测试的时间切分。
SELECT fiscal_year, COUNT(*) AS n,
       SUM(st_next_365d=1) AS positives,
       SUM(st_next_365d=0) AS negatives,
       ROUND(100*AVG(st_next_365d),3) AS positive_rate_pct
FROM mart_model_12_complete
GROUP BY fiscal_year ORDER BY fiscal_year;

-- 验收 4：严格 X3 不应为 NULL，且没有把缺失利息费用变成 0。
SELECT COUNT(*) AS model_rows,
       SUM(x3 IS NULL) AS missing_x3_in_model,
       SUM(fiscal_year<2018) AS pre_2018_rows
FROM mart_model_12_complete;
