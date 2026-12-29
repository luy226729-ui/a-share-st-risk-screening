CREATE DATABASE IF NOT EXISTS st_risk_review CHARACTER SET utf8mb4;
USE st_risk_review;
-- ============================================================
DROP TABLE IF EXISTS eda_raw_balance;
CREATE TABLE eda_raw_balance (
 stkcd VARCHAR(32), shortname VARCHAR(255), accper VARCHAR(32),
 typrep VARCHAR(32), a001101000 VARCHAR(128), a001100000 VARCHAR(128),
 a001000000 VARCHAR(128), a002100000 VARCHAR(128), a002000000 VARCHAR(128),
 a003103000 VARCHAR(128), a003105000 VARCHAR(128), a003000000 VARCHAR(128)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
LOAD DATA LOCAL INFILE 'data/raw/raw_balance_sheet.csv'
INTO TABLE eda_raw_balance CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n' IGNORE 1 LINES;

DROP TABLE IF EXISTS eda_raw_income;
CREATE TABLE eda_raw_income (
 stkcd VARCHAR(32), shortname VARCHAR(255), accper VARCHAR(32),
 typrep VARCHAR(32), b001101000 VARCHAR(128), b001211000 VARCHAR(128),
 b001211101 VARCHAR(128), b001000000 VARCHAR(128), b002000000 VARCHAR(128)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
LOAD DATA LOCAL INFILE 'data/raw/raw_income_statement.csv'
INTO TABLE eda_raw_income CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n' IGNORE 1 LINES;

DROP TABLE IF EXISTS eda_raw_cashflow;
CREATE TABLE eda_raw_cashflow (
 stkcd VARCHAR(32), shortname VARCHAR(255), accper VARCHAR(32),
 typrep VARCHAR(32), c001000000 VARCHAR(128), c002006000 VARCHAR(128)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
LOAD DATA LOCAL INFILE 'data/raw/raw_cash_flow.csv'
INTO TABLE eda_raw_cashflow CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n' IGNORE 1 LINES;

DROP TABLE IF EXISTS eda_raw_company;
CREATE TABLE eda_raw_company (
 symbol VARCHAR(32), shortname VARCHAR(255), enddate VARCHAR(32),
 securityid VARCHAR(64), industryname VARCHAR(512), industrycode VARCHAR(64),
 industrynamec VARCHAR(512), industrycodec VARCHAR(64),
 listingdate VARCHAR(32), listingstate VARCHAR(128)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
LOAD DATA LOCAL INFILE 'data/raw/raw_company_basic.csv'
INTO TABLE eda_raw_company CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n' IGNORE 1 LINES;

DROP TABLE IF EXISTS eda_raw_st;
CREATE TABLE eda_raw_st (
 stkcd VARCHAR(32), stknmebc VARCHAR(255), stknmeac VARCHAR(255),
 chgtype VARCHAR(32), annoudt VARCHAR(32), execudt VARCHAR(32),
 chgreas VARCHAR(255), chgrsdis TEXT
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
LOAD DATA LOCAL INFILE 'data/raw/raw_special_treatment.csv'
INTO TABLE eda_raw_st CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n' IGNORE 1 LINES;

DROP TABLE IF EXISTS eda_raw_market;
CREATE TABLE eda_raw_market (
 stkcd VARCHAR(32), trdynt VARCHAR(32), clsdt VARCHAR(32),
 yclsprc VARCHAR(128), ysmvttl VARCHAR(128), yarkettype VARCHAR(32)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
LOAD DATA LOCAL INFILE 'data/raw/raw_market_annual.csv'
INTO TABLE eda_raw_market CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n' IGNORE 1 LINES;

DROP TABLE IF EXISTS eda_raw_report_date;
CREATE TABLE eda_raw_report_date (
 stkcd VARCHAR(32), stknme VARCHAR(255), reptyp VARCHAR(32),
 accper VARCHAR(32), annodt VARCHAR(32)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
LOAD DATA LOCAL INFILE 'data/raw/raw_report_date.csv'
INTO TABLE eda_raw_report_date CHARACTER SET utf8mb4
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n' IGNORE 1 LINES;

-- 原始文本表行数必须与原 CSV 数据行数逐一相同。
SELECT 'balance' AS src, COUNT(*) AS raw_n FROM eda_raw_balance
UNION ALL SELECT 'income', COUNT(*) FROM eda_raw_income
UNION ALL SELECT 'cashflow', COUNT(*) FROM eda_raw_cashflow
UNION ALL SELECT 'company', COUNT(*) FROM eda_raw_company
UNION ALL SELECT 'st', COUNT(*) FROM eda_raw_st
UNION ALL SELECT 'market', COUNT(*) FROM eda_raw_market
UNION ALL SELECT 'report_date', COUNT(*) FROM eda_raw_report_date;

-- 关键业务键在原始 CSV 中是否重复。正常情况下前 6 行 duplicate_key 为 0。
SELECT 'balance' AS src, COUNT(*) AS n,
 COUNT(*) - COUNT(DISTINCT stkcd, accper) AS duplicate_key
FROM eda_raw_balance
UNION ALL SELECT 'income', COUNT(*), COUNT(*) - COUNT(DISTINCT stkcd, accper)
FROM eda_raw_income
UNION ALL SELECT 'cashflow', COUNT(*), COUNT(*) - COUNT(DISTINCT stkcd, accper)
FROM eda_raw_cashflow
UNION ALL SELECT 'company', COUNT(*), COUNT(*) - COUNT(DISTINCT symbol, enddate)
FROM eda_raw_company
UNION ALL SELECT 'market', COUNT(*), COUNT(*) - COUNT(DISTINCT stkcd, trdynt)
FROM eda_raw_market
UNION ALL SELECT 'report_date', COUNT(*), COUNT(*) - COUNT(DISTINCT stkcd, accper)
FROM eda_raw_report_date;

-- ST 事件重复候选：同一股票、变动类型、公告日、执行日重复时人工核对。
SELECT stkcd, chgtype, annoudt, execudt, COUNT(*) AS n
FROM eda_raw_st
GROUP BY stkcd, chgtype, annoudt, execudt
HAVING COUNT(*) > 1 ORDER BY n DESC LIMIT 20;

-- 原始文件的空业务键。任一非 0 都要暂停核对导入。
SELECT 'balance' AS src, SUM(stkcd = '' OR accper = '') AS blank_key
FROM eda_raw_balance
UNION ALL SELECT 'income', SUM(stkcd = '' OR accper = '') FROM eda_raw_income
UNION ALL SELECT 'cashflow', SUM(stkcd = '' OR accper = '') FROM eda_raw_cashflow
UNION ALL SELECT 'company', SUM(symbol = '' OR enddate = '') FROM eda_raw_company
UNION ALL SELECT 'market', SUM(stkcd = '' OR trdynt = '') FROM eda_raw_market
UNION ALL SELECT 'report_date', SUM(stkcd = '' OR accper = '') FROM eda_raw_report_date
UNION ALL SELECT 'st', SUM(stkcd = '' OR execudt = '') FROM eda_raw_st;

-- ============================================================
-- 第 5 段：关键金额的真实缺失、真实零值、非法文本。
-- blank_n=CSV 空白；literal_zero_n=CSV 明确写了数值 0。
-- bad_number_n 非 0 时暂停，先查原文，不做隐式数值转换。
-- ============================================================
WITH raw_values AS (
 SELECT 'balance' AS src,'cash' AS field_name,a001101000 AS raw_value FROM eda_raw_balance
 UNION ALL SELECT 'balance','current_assets',a001100000 FROM eda_raw_balance
 UNION ALL SELECT 'balance','total_assets',a001000000 FROM eda_raw_balance
 UNION ALL SELECT 'balance','current_liabilities',a002100000 FROM eda_raw_balance
 UNION ALL SELECT 'balance','total_liabilities',a002000000 FROM eda_raw_balance
 UNION ALL SELECT 'balance','surplus_reserve',a003103000 FROM eda_raw_balance
 UNION ALL SELECT 'balance','retained_profit',a003105000 FROM eda_raw_balance
 UNION ALL SELECT 'balance','total_equity',a003000000 FROM eda_raw_balance
 UNION ALL SELECT 'income','revenue',b001101000 FROM eda_raw_income
 UNION ALL SELECT 'income','finance_expense',b001211000 FROM eda_raw_income
 UNION ALL SELECT 'income','interest_expense',b001211101 FROM eda_raw_income
 UNION ALL SELECT 'income','total_profit',b001000000 FROM eda_raw_income
 UNION ALL SELECT 'income','net_profit',b002000000 FROM eda_raw_income
 UNION ALL SELECT 'cashflow','operating_cashflow',c001000000 FROM eda_raw_cashflow
 UNION ALL SELECT 'cashflow','capital_expenditure',c002006000 FROM eda_raw_cashflow
 UNION ALL SELECT 'market','year_close_price',yclsprc FROM eda_raw_market
 UNION ALL SELECT 'market','market_value',ysmvttl FROM eda_raw_market
)
SELECT src, field_name, COUNT(*) AS total,
       SUM(raw_value IS NULL OR TRIM(raw_value) = '') AS blank_n,
       SUM(REGEXP_LIKE(TRIM(raw_value), '^-?0+([.]0+)?$')) AS literal_zero_n,
       SUM(raw_value IS NOT NULL AND TRIM(raw_value) <> '' AND
           NOT REGEXP_LIKE(TRIM(raw_value), '^-?[0-9]+([.][0-9]+)?$')) AS bad_number_n
FROM raw_values GROUP BY src, field_name ORDER BY src, field_name;

-- 按年份核查利息费用：只看全表缺失率会掩盖年份差异。
SELECT LEFT(accper,4) AS fiscal_year, COUNT(*) AS total,
       SUM(TRIM(b001211101) = '') AS blank_interest,
       SUM(TRIM(b001211000) = '') AS blank_finance_expense
FROM eda_raw_income GROUP BY LEFT(accper,4) ORDER BY fiscal_year;

-- ============================================================