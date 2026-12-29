-- ST 预警项目：清洗层 DWD（MySQL 8.0）
-- 运行前提：eda_raw_* 七张文本审计表已导入并核对。
-- 本脚本仅重建 dwd_* 派生表；不会修改 ods_*、eda_raw_* 或原始 CSV。
-- 原则：原始空串 -> NULL；原始真零保留；异常值保留待后续审计，不直接删样本。
-- 不在 DWD 层定义 ST 标签，也不把财务费用冒充利息费用。

USE st_risk_review;

-- 1. 资产负债表：金额从原始文本恢复真实缺失。
DROP TABLE IF EXISTS dwd_balance;
CREATE TABLE dwd_balance AS
SELECT stkcd, shortname,
       STR_TO_DATE(accper, '%Y-%m-%d') AS accper,
       CAST(LEFT(accper, 4) AS UNSIGNED) AS fiscal_year,
       typrep,
       CAST(NULLIF(TRIM(a001101000), '') AS DECIMAL(30,4)) AS cash,
       CAST(NULLIF(TRIM(a001100000), '') AS DECIMAL(30,4)) AS current_assets,
       CAST(NULLIF(TRIM(a001000000), '') AS DECIMAL(30,4)) AS total_assets,
       CAST(NULLIF(TRIM(a002100000), '') AS DECIMAL(30,4)) AS current_liab,
       CAST(NULLIF(TRIM(a002000000), '') AS DECIMAL(30,4)) AS total_liab,
       CAST(NULLIF(TRIM(a003103000), '') AS DECIMAL(30,4)) AS surplus_reserve,
       CAST(NULLIF(TRIM(a003105000), '') AS DECIMAL(30,4)) AS retained_earn,
       CAST(NULLIF(TRIM(a003000000), '') AS DECIMAL(30,4)) AS total_equity
FROM eda_raw_balance;
ALTER TABLE dwd_balance ADD PRIMARY KEY (stkcd, accper);

-- 2. 利润表：利息费用和财务费用分开保留。
DROP TABLE IF EXISTS dwd_income;
CREATE TABLE dwd_income AS
SELECT stkcd, shortname,
       STR_TO_DATE(accper, '%Y-%m-%d') AS accper,
       CAST(LEFT(accper, 4) AS UNSIGNED) AS fiscal_year,
       typrep,
       CAST(NULLIF(TRIM(b001101000), '') AS DECIMAL(30,4)) AS revenue,
       CAST(NULLIF(TRIM(b001211000), '') AS DECIMAL(30,4)) AS fin_exp,
       CAST(NULLIF(TRIM(b001211101), '') AS DECIMAL(30,4)) AS interest_exp,
       CAST(NULLIF(TRIM(b001000000), '') AS DECIMAL(30,4)) AS total_profit,
       CAST(NULLIF(TRIM(b002000000), '') AS DECIMAL(30,4)) AS net_profit
FROM eda_raw_income;
ALTER TABLE dwd_income ADD PRIMARY KEY (stkcd, accper);

-- 3. 现金流量表。
DROP TABLE IF EXISTS dwd_cashflow;
CREATE TABLE dwd_cashflow AS
SELECT stkcd, shortname,
       STR_TO_DATE(accper, '%Y-%m-%d') AS accper,
       CAST(LEFT(accper, 4) AS UNSIGNED) AS fiscal_year,
       typrep,
       CAST(NULLIF(TRIM(c001000000), '') AS DECIMAL(30,4)) AS operating_cashflow,
       CAST(NULLIF(TRIM(c002006000), '') AS DECIMAL(30,4)) AS capex
FROM eda_raw_cashflow;
ALTER TABLE dwd_cashflow ADD PRIMARY KEY (stkcd, accper);

-- 4. 公司年度信息。listingstate 不得直接解释为 enddate 当日状态。
DROP TABLE IF EXISTS dwd_company;
CREATE TABLE dwd_company AS
SELECT symbol AS stkcd, shortname,
       STR_TO_DATE(enddate, '%Y-%m-%d') AS enddate,
       CAST(LEFT(enddate, 4) AS UNSIGNED) AS fiscal_year,
       securityid, industryname, industrycode,
       industrynamec, industrycodec,
       STR_TO_DATE(listingdate, '%Y-%m-%d') AS listingdate,
       listingstate,
       (STR_TO_DATE(listingdate, '%Y-%m-%d')
          > STR_TO_DATE(enddate, '%Y-%m-%d')) AS prelisting_at_year_end
FROM eda_raw_company;
ALTER TABLE dwd_company ADD PRIMARY KEY (stkcd, enddate);

-- 5. 市值表：从原始 MM-DD 与交易年份恢复完整收盘日期。
-- CSMAR Ysmvttl 单位为千；沪深 A 股乘 1000 后为人民币元。
-- B 股币种不同，北交所是否纳入研究范围需在样本层决定。
DROP TABLE IF EXISTS dwd_market;
CREATE TABLE dwd_market AS
SELECT stkcd,
       CAST(trdynt AS UNSIGNED) AS trading_year,
       STR_TO_DATE(CONCAT(trdynt, '-', clsdt), '%Y-%m-%d') AS close_date,
       CAST(NULLIF(TRIM(yclsprc), '') AS DECIMAL(20,6)) AS close_price,
       CAST(NULLIF(TRIM(ysmvttl), '') AS DECIMAL(30,4)) AS mktcap_thousand_native,
       CASE WHEN CAST(yarkettype AS UNSIGNED) IN (1,4,16,32)
            THEN CAST(NULLIF(TRIM(ysmvttl), '') AS DECIMAL(30,4)) * 1000
            ELSE NULL END AS mktcap_cny,
       CAST(yarkettype AS UNSIGNED) AS market_type,
       (CAST(yarkettype AS UNSIGNED) IN (1,4,16,32)) AS is_hushen_a
FROM eda_raw_market;
ALTER TABLE dwd_market ADD PRIMARY KEY (stkcd, trading_year);

-- 6. ST 事件：完整保留历史，标记公告日晚于执行日的事件。
DROP TABLE IF EXISTS dwd_st;
CREATE TABLE dwd_st AS
SELECT stkcd, stknmebc, stknmeac, chgtype,
       STR_TO_DATE(annoudt, '%Y-%m-%d') AS annoudt,
       STR_TO_DATE(execudt, '%Y-%m-%d') AS execudt,
       chgreas, chgrsdis,
       (STR_TO_DATE(annoudt, '%Y-%m-%d')
          > STR_TO_DATE(execudt, '%Y-%m-%d')) AS reverse_date_flag
FROM eda_raw_st;
ALTER TABLE dwd_st ADD INDEX idx_stk_exec (stkcd, execudt);
ALTER TABLE dwd_st ADD INDEX idx_stk_announce (stkcd, annoudt);

-- 7. 年报公布日期。预测时点拟用 annodt，标签定义留待下一阶段。
DROP TABLE IF EXISTS dwd_report_date;
CREATE TABLE dwd_report_date AS
SELECT stkcd, stknme, reptyp,
       STR_TO_DATE(accper, '%Y-%m-%d') AS accper,
       CAST(LEFT(accper, 4) AS UNSIGNED) AS fiscal_year,
       STR_TO_DATE(annodt, '%Y-%m-%d') AS annodt
FROM eda_raw_report_date;
ALTER TABLE dwd_report_date ADD PRIMARY KEY (stkcd, accper);

-- 验收 1：清洗层行数。DWD 暂不按市场类型或缺失值删行。
SELECT 'balance' AS src, COUNT(*) AS n FROM dwd_balance
UNION ALL SELECT 'income', COUNT(*) FROM dwd_income
UNION ALL SELECT 'cashflow', COUNT(*) FROM dwd_cashflow
UNION ALL SELECT 'company', COUNT(*) FROM dwd_company
UNION ALL SELECT 'st', COUNT(*) FROM dwd_st
UNION ALL SELECT 'market', COUNT(*) FROM dwd_market
UNION ALL SELECT 'report_date', COUNT(*) FROM dwd_report_date;

-- 验收 2：清洗后 NULL 对应原始文本空串，真零仍保留。
SELECT (SELECT SUM(current_assets IS NULL) FROM dwd_balance)
         AS balance_null_current_assets,
       (SELECT SUM(current_assets = 0) FROM dwd_balance)
         AS balance_true_zero_current_assets,
       (SELECT SUM(interest_exp IS NULL) FROM dwd_income)
         AS income_null_interest,
       (SELECT SUM(interest_exp = 0) FROM dwd_income)
         AS income_true_zero_interest,
       (SELECT SUM(capex IS NULL) FROM dwd_cashflow)
         AS cashflow_null_capex;

-- 验收 3：日期恢复、预上市标记和 ST 倒序标记。
SELECT (SELECT SUM(close_date IS NULL) FROM dwd_market)
         AS market_null_close_date,
       (SELECT SUM(prelisting_at_year_end = 1) FROM dwd_company)
         AS company_prelisting_years,
       (SELECT SUM(reverse_date_flag = 1) FROM dwd_st)
         AS st_reverse_dates,
       (SELECT SUM(is_hushen_a = 1) FROM dwd_market)
         AS hushen_a_market_rows;
