-- ST 预警项目：公司年度观测样本与未来 365 天新增 ST/*ST 标签
-- 前提：02_create_dwd_from_raw.sql 的三组验收已经通过。
-- 事件码依据本次下载的 SPT_Trdchg[DES][csv].txt：
-- A=正常上市，B=ST，D=*ST，C=PT，S=暂停上市，T=退市整理，X=终止上市。
-- 正例：预测日之后 365 天内出现 A->B 或 A->D 的新公告（允许恢复后再次进入）。
-- 预测日：该年度年报公布日。已公告待执行、已进入非正常状态的公司退出风险集。
-- 为避免未观察完整窗口的假阴性，统一要求 365 天窗口在事件数据截止日前结束。
-- 截止日取本次 ST 文件最大公告日，是保守口径；刷新文件后会自动更新。
-- 本脚本仅重建 mart_* 派生表，不修改 ODS、EDA、DWD 或 CSV。

USE st_risk_review;

-- 1. 财务年度末有市场数据、年报已公布、财年末已上市的沪深 A 股样本。
DROP TABLE IF EXISTS mart_observation;
CREATE TABLE mart_observation AS
SELECT b.stkcd, b.accper, b.fiscal_year,
       rd.annodt AS predict_date,
       co.listingdate, co.industrycode, co.industryname,
       b.cash, b.current_assets, b.total_assets,
       b.current_liab, b.total_liab, b.surplus_reserve,
       b.retained_earn, b.total_equity,
       i.revenue, i.fin_exp, i.interest_exp,
       i.total_profit, i.net_profit,
       cf.operating_cashflow, cf.capex,
       m.close_date, m.close_price, m.mktcap_cny, m.market_type
FROM dwd_balance b
JOIN dwd_income i
  ON i.stkcd=b.stkcd AND i.accper=b.accper
JOIN dwd_cashflow cf
  ON cf.stkcd=b.stkcd AND cf.accper=b.accper
JOIN dwd_company co
  ON co.stkcd=b.stkcd AND co.enddate=b.accper
JOIN dwd_market m
  ON m.stkcd=b.stkcd AND m.trading_year=b.fiscal_year
JOIN dwd_report_date rd
  ON rd.stkcd=b.stkcd AND rd.accper=b.accper
WHERE b.typrep='A' AND i.typrep='A' AND cf.typrep='A'
  AND rd.reptyp='4'
  AND m.is_hushen_a=1
  AND co.listingdate<=b.accper
  AND b.total_assets>0
  AND rd.annodt>b.accper
  AND m.close_date<=rd.annodt;
ALTER TABLE mart_observation ADD PRIMARY KEY (stkcd, accper);
ALTER TABLE mart_observation ADD INDEX idx_predict_date (predict_date);

-- 2. 风险集与标签审计。审计列用于筛样和复核，不作为模型特征。
DROP TABLE IF EXISTS mart_label_audit;
CREATE TABLE mart_label_audit AS
SELECT o.stkcd, o.accper, o.fiscal_year, o.predict_date,
       cutoff.last_announcement AS data_cutoff,
       COALESCE((
         SELECT RIGHT(s.chgtype,1)
         FROM dwd_st s
         WHERE s.stkcd=o.stkcd
           AND s.execudt<=o.predict_date
           AND s.annoudt<=o.predict_date
         ORDER BY s.execudt DESC, s.annoudt DESC, s.chgtype DESC
         LIMIT 1
       ),'A') AS known_state_at_prediction,
       EXISTS(
         SELECT 1 FROM dwd_st s
         WHERE s.stkcd=o.stkcd
           AND s.chgtype IN ('AB','AD')
           AND s.annoudt<=o.predict_date
           AND s.execudt>o.predict_date
       ) AS announced_pending_st,
       EXISTS(
         SELECT 1 FROM dwd_st s
         WHERE s.stkcd=o.stkcd
           AND s.reverse_date_flag=1
           AND s.execudt<=o.predict_date
           AND s.annoudt>o.predict_date
       ) AS reverse_date_overlap,
       (DATE_ADD(o.predict_date, INTERVAL 365 DAY)
          <= cutoff.last_announcement) AS complete_365d_window,
       EXISTS(
         SELECT 1 FROM dwd_st s
         WHERE s.stkcd=o.stkcd
           AND s.chgtype IN ('AB','AD')
           AND s.annoudt>o.predict_date
           AND s.annoudt<=DATE_ADD(o.predict_date, INTERVAL 365 DAY)
       ) AS future_new_st
FROM mart_observation o
CROSS JOIN (SELECT MAX(annoudt) AS last_announcement FROM dwd_st) cutoff;
ALTER TABLE mart_label_audit ADD PRIMARY KEY (stkcd, accper);

-- 3. 最终标签表。只给已知正常、无已公告待执行事件、时间无歧义、
--    且完整观察 365 天的公司年度赋 0/1 标签。
DROP TABLE IF EXISTS mart_st_label_365;
CREATE TABLE mart_st_label_365 AS
SELECT stkcd, accper, fiscal_year, predict_date,
       data_cutoff,
       CAST(future_new_st AS UNSIGNED) AS st_next_365d
FROM mart_label_audit
WHERE known_state_at_prediction='A'
  AND announced_pending_st=0
  AND reverse_date_overlap=0
  AND complete_365d_window=1;
ALTER TABLE mart_st_label_365 ADD PRIMARY KEY (stkcd, accper);

-- 验收 1：初步观测样本应为 55,402 行，审计表行数应相同。
SELECT (SELECT COUNT(*) FROM mart_observation) AS observation_rows,
       (SELECT COUNT(*) FROM mart_label_audit) AS audit_rows,
       (SELECT COUNT(*) FROM mart_st_label_365) AS labeled_rows,
       (SELECT MAX(annoudt) FROM dwd_st) AS event_data_cutoff;

-- 验收 2：各排除原因可重叠，不能直接相加。
SELECT COUNT(*) AS audit_rows,
       SUM(known_state_at_prediction<>'A') AS not_normal_at_prediction,
       SUM(announced_pending_st=1) AS announced_pending_st,
       SUM(reverse_date_overlap=1) AS reverse_date_overlap,
       SUM(complete_365d_window=0) AS incomplete_365d_window
FROM mart_label_audit;

-- 验收 3：逐年正负样本及正例率。2025 财年预期因观察期未满而无标签。
SELECT fiscal_year, COUNT(*) AS n,
       SUM(st_next_365d=1) AS positives,
       SUM(st_next_365d=0) AS negatives,
       ROUND(100*AVG(st_next_365d), 3) AS positive_rate_pct
FROM mart_st_label_365
GROUP BY fiscal_year ORDER BY fiscal_year;
