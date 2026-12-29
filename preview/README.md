# ST 风险预警：Z-score 与四种分类器的时间外回测

## 0. 项目总览

### 0.1 研究问题与业务场景

以各公司年报**公告日**为评分时点，待当年样本评分齐备后统一排序，挑出未来 365 天新公告 ST／*ST 风险较高的公司供人工核查。研究两件事：①固定权重 **Altman 式 Z-score** 在本项目 ST 任务上有多少区分与核查价值，原始三区界限是否适合直接用于核查？②四种监督分类器和新增财务维度相对该基线贡献多少？这是风险排序和二分类标签，评分不是已校准的 ST 发生概率。

### 0.2 结论摘要

**运行结果速览：**2021／2022 历史验证在四分类器中按等权平均 AP 选出 KNN，再按同样规则选 12 特征。该组合历史平均 AP=0.1110，同期固定权重 Z-score=0.1446，不能说它在历史两轮稳定胜出。2024 时间外回测有 4,624 家、69 个新增 ST；前 5% 核查 232 家，KNN 12 特征命中 26 家，Z-score 命中 22 家。二者 AP 为 0.1136 与 0.0931，差值的配对 95% 区间 [-0.0419, 0.0875] 跨零，增益尚不确定。 可复算的完整结论见第 8 章。开发中已反复查看该年度结果，表现可能偏乐观。所有2024数字均为**时间外回测**，原始 Z-score 针对美国企业破产开发，与中国 A 股新增 ST 的标签和制度不同；本报告只检验当前样本与窗口的适用性。

### 0.3 阅读路线

1 数据与口径 → 2 实验设计与防泄漏 → 3 训练期 EDA → 4 Z-score 与四分类器 → 5 特征组增量 → 6 2024 回测及稳健性 → 7 业务解读与探索 → 8 结论与复现。图表下方按读数—解释—限制解读；模型和特征只根据 2021／2022 历史验证确定。

<details><summary>查看 Python 代码</summary>

```python
from pathlib import Path
import pandas as pd
import sklearn

print('pandas:', pd.__version__)
print('scikit-learn:', sklearn.__version__)
```

</details>

```text
pandas: 2.3.3
scikit-learn: 1.7.2
```

<details><summary>查看 Python 代码</summary>

```python
import matplotlib.pyplot as plt
from IPython.display import Markdown
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Noto Sans SC', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
```

</details>

## 1. 数据与口径

### 1.1 SQL 数据交接

`model_experiment.csv` 由 `st_risk_review.v_model_experiment` 导出，源于七张国泰安表经 数据核对→数据清洗→标签与特征宽表→时间切分。主输入是 44,625 行、22 列；`stkcd` 作为字符串读取，保留六位前导零。SQL 口径详见 [SQL 执行说明](../sql/README.md)。

<details><summary>查看 Python 代码</summary>

```python
project_dir = Path.cwd()
csv_path = project_dir / 'model_experiment.csv'
if not csv_path.exists():
    csv_path = project_dir.parent / 'model_experiment.csv'
assert csv_path.exists(), f'找不到 CSV：{csv_path}'

df = pd.read_csv(
    csv_path,
    encoding='utf-8-sig',
    dtype={'stkcd': 'string', 'industrycode': 'string'},
    parse_dates=['accper', 'predict_date'],
)
print('数据形状（行，列）：', df.shape)
display(df.groupby(['experiment','sample_role']).size().rename('记录数').reset_index())
```

</details>

```text
数据形状（行，列）： (44625, 22)
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>sample_role</th>
<th>记录数</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>eval</td>
<td>3765</td>
</tr>
<tr>
<th>1</th>
<td>cv_2021</td>
<td>train</td>
<td>5933</td>
</tr>
<tr>
<th>2</th>
<td>cv_2022</td>
<td>eval</td>
<td>4203</td>
</tr>
<tr>
<th>3</th>
<td>cv_2022</td>
<td>train</td>
<td>9066</td>
</tr>
<tr>
<th>4</th>
<td>holdout_2024</td>
<td>eval</td>
<td>4624</td>
</tr>
<tr>
<th>5</th>
<td>holdout_2024</td>
<td>train</td>
<td>17034</td>
</tr>
</tbody>
</table>

### 1.2 预测时点、标签与风险集

预测日是年报公告日。`st_next_365d=1` 表示随后 365 天内公告新增 A→B（ST）或 A→D（*ST）。预测日已非正常、已公告待执行 ST、日期含糊或无法完整观察窗口的记录在 SQL 中排除。未来 ST 事件只用于标签，绝不进入特征。相同公司可在不同财年的训练、验证中出现；核对的是**时间先后**及公司财年记录，而非要求不同年份公司完全不重叠。

<details><summary>查看 Python 代码</summary>

```python
FEATURES_12 = [
    'x1', 'x2', 'x3', 'x4', 'x5',
    'cf1', 'cf2', 'fcf_ratio', 'insolvent',
    'rev_growth_yoy', 'net_roa', 'cash_current_liab',
]
expected = {
    ('cv_2021', 'train'): (5933, 84),
    ('cv_2021', 'eval'): (3765, 43),
    ('cv_2022', 'train'): (9066, 113),
    ('cv_2022', 'eval'): (4203, 20),
    ('holdout_2024', 'train'): (17034, 176),
    ('holdout_2024', 'eval'): (4624, 69),
}

assert df.shape == (44625, 22), f'导出行列数不符：{df.shape}'
assert df['stkcd'].str.fullmatch(r'\d{6}').fillna(False).all(), '股票代码前导零可能丢失'
assert df['st_next_365d'].isin([0, 1]).all(), '标签必须只有 0/1'
assert df[FEATURES_12].notna().all().all(), '完整样本中出现特征空值'
assert not df.duplicated(['experiment', 'sample_role', 'stkcd', 'accper']).any(), '实验内公司年度重复'

group_check = df.groupby(['experiment', 'sample_role']).agg(
    n=('stkcd', 'size'), positives=('st_next_365d', 'sum')
)
actual = {key: (int(row.n), int(row.positives))
          for key, row in group_check.iterrows()}
assert actual == expected, f'分组与 SQL 不一致：{actual}'
display(group_check)
print('数据交接检查通过。')
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th></th>
<th>n</th>
<th>positives</th>
</tr>
<tr>
<th>experiment</th>
<th>sample_role</th>
<th></th>
<th></th>
</tr>
</thead>
<tbody>
<tr>
<th>cv_2021</th>
<th>eval</th>
<td>3765</td>
<td>43</td>
</tr>
<tr>
<th>train</th>
<td>5933</td>
<td>84</td>
</tr>
<tr>
<th>cv_2022</th>
<th>eval</th>
<td>4203</td>
<td>20</td>
</tr>
<tr>
<th>train</th>
<td>9066</td>
<td>113</td>
</tr>
<tr>
<th>holdout_2024</th>
<th>eval</th>
<td>4624</td>
<td>69</td>
</tr>
<tr>
<th>train</th>
<td>17034</td>
<td>176</td>
</tr>
</tbody>
</table>

```text
数据交接检查通过。
```

### 1.3 样本筛选与正例基数

44,625 是三轮实验记录数，不能当独立公司财年数。2018 年后已标记记录 29,686 条，严格 X3 和 12 特征完整案例后为 26,156 条；实验清单再次复用部分公司财年。完整案例避免 5→9→10→12 因样本不同而假增益，但可能偏向披露更完整的公司。年度正例很少，需连同正例率解释每期 AP。

<details><summary>查看 Python 代码</summary>

```python
independent = df.drop_duplicates(['stkcd', 'accper'])
assert len(independent) == 21658
print('独立公司财年：', len(independent), '；其中正例：', int(independent.st_next_365d.sum()))
prevalence_table = group_check.copy()
prevalence_table['positive_rate_pct'] = (100 * prevalence_table['positives'] / prevalence_table['n']).round(3)
display(prevalence_table)
```

</details>

```text
独立公司财年： 21658 ；其中正例： 245
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th></th>
<th>n</th>
<th>positives</th>
<th>positive_rate_pct</th>
</tr>
<tr>
<th>experiment</th>
<th>sample_role</th>
<th></th>
<th></th>
<th></th>
</tr>
</thead>
<tbody>
<tr>
<th>cv_2021</th>
<th>eval</th>
<td>3765</td>
<td>43</td>
<td>1.142</td>
</tr>
<tr>
<th>train</th>
<td>5933</td>
<td>84</td>
<td>1.416</td>
</tr>
<tr>
<th>cv_2022</th>
<th>eval</th>
<td>4203</td>
<td>20</td>
<td>0.476</td>
</tr>
<tr>
<th>train</th>
<td>9066</td>
<td>113</td>
<td>1.246</td>
</tr>
<tr>
<th>holdout_2024</th>
<th>eval</th>
<td>4624</td>
<td>69</td>
<td>1.492</td>
</tr>
<tr>
<th>train</th>
<td>17034</td>
<td>176</td>
<td>1.033</td>
</tr>
</tbody>
</table>

### 1.4 十二项特征选择与固定权重 Z-score
1.十二特征选择原因：
本项目要在年报公告日判断公司未来 365 天新增 ST／*ST 的风险。财务困难可能表现为盈利下降、债务压力上升，也可能表现为账面有利润，却缺少偿债现金。因此，先用 Altman 式 Z-score 的五个比率建立固定权重参照，再逐组加入其他风险维度；新增指标是否有用，最终由同样本的 5→9→10→12 特征消融检验，而不是仅凭财务直觉认定。
五个基础比率分别观察：
- X1＝（流动资产－流动负债）／总资产：营运资本缓冲。越低，短期资产覆盖短期债务的空间通常越小。
- X2＝未分配利润／总资产：历史利润积累。长期亏损的公司可能缺少内部积累；这里用未分配利润近似原模型的留存收益口径。
- X3＝（利润总额＋真实利息费用）／总资产：近似观察扣除融资成本前的盈利能力。盈利不足可能削弱偿债能力；这是根据现有报表字段重构的 EBIT 近似口径。
- X4＝年末市值／负债合计：从市场估值与负债的相对关系观察风险缓冲。比值下降，可能反映市场给予公司的估值相对其债务缩小。
- X5＝营业收入／总资产：资产形成收入的效率。它补充了盈利比率没有直接表达的经营周转信息。
其余七项用于检验五个基础比率以外的信息：
- 现金流与资不抵债（增加至 9 项）：`cf1＝经营现金流／流动负债` 看经营现金覆盖短债的能力；`cf2＝经营现金流／总资产` 看资产产生现金的能力；`fcf_ratio＝（经营现金流－资本支出）／总资产` 看资本支出后剩余的现金；`insolvent＝负债合计>总资产` 标记账面资不抵债。它们用于检验利润和资产比率是否遗漏了现金压力。
- 成长（增加至 10 项）：`rev_growth_yoy＝营业收入同比增长率`，观察收入是否持续收缩。
- 盈利与即时流动性（增加至 12 项）：`net_roa＝净利润／总资产` 衡量各项费用后的最终盈利；`cash_current_liab＝货币资金／流动负债` 衡量现有货币资金覆盖短债的程度。它们与已有比率可能相关，所以仍须通过消融检验增量。

  其中，金额在 SQL 层统一；市值为人民币元。分母无效、前一年营收无效及真实利息费用缺失均保持缺失。
2.Z-SCORE基线的权重与计算：

本项目固定使用：Z＝1.2X1＋1.4X2＋3.3X3＋0.6X4＋0.999X5

五项比率按固定权重相加，形成一个财务区分分数。在这个评分方向下，营运资本、利润积累、盈利、相对市值或收入周转越弱，Z 值通常越低；因此Z 值越低，按原模型的财务困难方向看，风险越高。Z 值不是未来发生 ST 的概率，例如 Z＝1.5 不能解释为 15% 或 1.5% 的 ST 概率。

原模型常用三个区间：Altman 原始研究
- Z＜1.81：风险区。按原破产研究的界限，财务困难信号较强。
- 1.81≤Z≤2.99：灰区。仅凭该分数难以明确归入两端，需要结合其他信息判断。
- Z＞2.99：相对安全区。按原模型财务困难信号较弱；安全不代表未来一定不会新增 ST。

这三个界限来自美国企业破产预测，而本项目研究的是中国沪深 A 股新增 ST／ST。此外，X2 和 X3 使用了本项目可获得字段构造的近似口径，所以应称为Altman 式 Z-score基线，不能说完全复刻了原始模型。三区在这里用于描述性诊断；实际比较核查效果时，仍把 Z-score 与机器学习模型都限制为相同的前 5% 核查名额。

<details><summary>查看 Python 代码</summary>

```python
FEATURES_5 = ['x1', 'x2', 'x3', 'x4', 'x5']
FEATURES_9 = FEATURES_5 + ['cf1', 'cf2', 'fcf_ratio', 'insolvent']
FEATURES_10 = FEATURES_9 + ['rev_growth_yoy']
FEATURE_GROUPS = {5: FEATURES_5, 9: FEATURES_9, 10: FEATURES_10, 12: FEATURES_12}

assert FEATURES_12 == FEATURES_10 + ['net_roa', 'cash_current_liab']
for n_features, columns in FEATURE_GROUPS.items():
    print(f'{n_features} features: {columns}')
```

</details>

```text
5 features: ['x1', 'x2', 'x3', 'x4', 'x5']
9 features: ['x1', 'x2', 'x3', 'x4', 'x5', 'cf1', 'cf2', 'fcf_ratio', 'insolvent']
10 features: ['x1', 'x2', 'x3', 'x4', 'x5', 'cf1', 'cf2', 'fcf_ratio', 'insolvent', 'rev_growth_yoy']
12 features: ['x1', 'x2', 'x3', 'x4', 'x5', 'cf1', 'cf2', 'fcf_ratio', 'insolvent', 'rev_growth_yoy', 'net_roa', 'cash_current_liab']
```

## 2. 实验设计与防泄漏

### 2.1 时间切分与标签成熟日

一条2024 财年记录，通常要等到 2025 年年报公告日才能用于预测。从公告日起，再观察 365 天是否新增 ST；到这 365 天结束，训练所需的真实标签才算成熟。

因此三轮实验依次是：2018–2019 训练→2021 验证；2018–2020 训练→2022 验证；2018–2022 训练→2024 回测。中间分别留出 2020、2021、2023 财年。训练年份逐轮增加，但不能把标签尚未成熟的紧邻年份直接加入训练。

2023 作为缓冲年的原因：部分 2023 财年的年报在 2024 年公告，其后 365 天的结果要到 2025 年才能确认；而 2024 回测中最早的预测日是 **2025-01-25**。若在这一天训练模型时使用尚未确认的 2023 标签，就提前用了未来信息。2023 数据并非永久弃用，等标签成熟、预测时点进一步向后推时可以纳入。

注意点：**训练集中最晚的标签成熟日 < 评估集中最早的预测日**。最终一轮实际是 **2024-04-28 < 2025-01-25**。取最晚对最早，是为了保证评估第一家公司时，训练集的**所有**标签都已可知；只存日期、不知同日先后顺序，所以要求严格早于。这样切分才接近实际业务中用当时已知的信息预警后来事件的过程。

<details><summary>查看 Python 代码</summary>

```python
import math
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 42
ALERT_SHARE = 0.05
VALID_EXPERIMENTS = ("cv_2021", "cv_2022")
TEST_EXPERIMENT = "holdout_2024"
assert 0 < ALERT_SHARE < 1


def split_part(experiment, role):
    """取指定实验的指定角色；绝不把三个实验拼成训练集。"""
    part = df.loc[
        (df["experiment"] == experiment) & (df["sample_role"] == role)
    ].copy()
    assert len(part) > 0, (experiment, role)
    return part


def ranking_metrics(frame, risk_score, name, share=ALERT_SHARE):
    """按固定核查比例计算排名效果；分数越大风险越高。"""
    y = frame["st_next_365d"].to_numpy(dtype=int)
    score = np.asarray(risk_score, dtype=float)
    assert len(y) == len(score) and np.isfinite(score).all()
    assert 0 < y.sum() < len(y)
    k = math.ceil(share * len(y))
    tickers = frame["stkcd"].astype(str).to_numpy()
    order = np.lexsort((tickers, -score))
    selected = order[:k]
    hits = int(y[selected].sum())
    prevalence = float(y.mean())
    precision = hits / k
    return {
        "model": name, "n": len(y), "positives": int(y.sum()),
        "prevalence": prevalence, "ap": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score), "review_n": k, "hits": hits,
        "precision_at_5pct": precision, "recall_at_5pct": hits / int(y.sum()),
        "lift_at_5pct": precision / prevalence,
        "tp": hits, "fp": k - hits,
        "fn": int(y.sum()) - hits,
        "tn": len(y) - k - (int(y.sum()) - hits),
    }


timeline = []
for experiment in VALID_EXPERIMENTS + (TEST_EXPERIMENT,):
    train_part = split_part(experiment, "train")
    eval_part = split_part(experiment, "eval")
    last_train_label = (train_part["predict_date"] + pd.Timedelta(days=365)).max()
    first_eval_prediction = eval_part["predict_date"].min()
    assert last_train_label < first_eval_prediction
    timeline.append({
        "experiment": experiment, "train_n": len(train_part),
        "train_positives": int(train_part["st_next_365d"].sum()),
        "eval_n": len(eval_part),
        "eval_positives": int(eval_part["st_next_365d"].sum()),
        "last_train_label_mature": last_train_label.date(),
        "first_eval_prediction": first_eval_prediction.date(),
    })
print("时间切分复核：")
display(pd.DataFrame(timeline))
print(f"预警名单固定为每期前 {ALERT_SHARE:.0%}；2024 测试效果暂不计算。")
```

</details>

```text
时间切分复核：
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>train_n</th>
<th>train_positives</th>
<th>eval_n</th>
<th>eval_positives</th>
<th>last_train_label_mature</th>
<th>first_eval_prediction</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>5933</td>
<td>84</td>
<td>3765</td>
<td>43</td>
<td>2021-07-01</td>
<td>2022-01-21</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>9066</td>
<td>113</td>
<td>4203</td>
<td>20</td>
<td>2022-04-30</td>
<td>2023-02-09</td>
</tr>
<tr>
<th>2</th>
<td>holdout_2024</td>
<td>17034</td>
<td>176</td>
<td>4624</td>
<td>69</td>
<td>2024-04-28</td>
<td>2025-01-25</td>
</tr>
</tbody>
</table>

```text
预警名单固定为每期前 5%；2024 测试效果暂不计算。
```

<details><summary>查看 Python 代码</summary>

```python
split_audit_rows = []
for experiment in VALID_EXPERIMENTS + (TEST_EXPERIMENT,):
    train = split_part(experiment, 'train')
    evaluation = split_part(experiment, 'eval')
    train_years = sorted(train.fiscal_year.unique().tolist())
    eval_years = sorted(evaluation.fiscal_year.unique().tolist())
    assert max(train_years) < min(eval_years)
    assert not set(zip(train.stkcd, train.accper)) & set(zip(evaluation.stkcd, evaluation.accper))
    overlap = len(set(train.stkcd) & set(evaluation.stkcd))
    split_audit_rows.append({
        'experiment': experiment,
        'train_years': f'{min(train_years)}–{max(train_years)}',
        'eval_year': eval_years[0],
        'train_companies': train.stkcd.nunique(),
        'eval_companies': evaluation.stkcd.nunique(),
        'historical_company_overlap': overlap,
    })
display(pd.DataFrame(split_audit_rows))
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>train_years</th>
<th>eval_year</th>
<th>train_companies</th>
<th>eval_companies</th>
<th>historical_company_overlap</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>2018–2019</td>
<td>2021</td>
<td>3165</td>
<td>3765</td>
<td>2944</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>2018–2020</td>
<td>2022</td>
<td>3403</td>
<td>4203</td>
<td>3143</td>
</tr>
<tr>
<th>2</th>
<td>holdout_2024</td>
<td>2018–2022</td>
<td>2024</td>
<td>4475</td>
<td>4624</td>
<td>4062</td>
</tr>
</tbody>
</table>

<details><summary>查看 Python 代码</summary>

```python
fig, ax = plt.subplots(figsize=(10, 2.7))
for i, (name, train_start, train_end, eval_year) in enumerate([
    ('cv_2021', 2018, 2019, 2021), ('cv_2022', 2018, 2020, 2022),
    ('holdout_2024', 2018, 2022, 2024)]):
    ax.barh(i, train_end-train_start+1, left=train_start-.5, color='#3b82a0', label='训练' if i==0 else '')
    ax.barh(i, 1, left=eval_year-.5, color='#d46c4e', label='验证／回测' if i==0 else '')
ax.set(yticks=range(3), yticklabels=['cv_2021','cv_2022','holdout_2024'],
       xticks=range(2018,2025), xlabel='财年', title='三轮时间切分：训练财年与评估财年')
ax.invert_yaxis(); ax.legend(); fig.tight_layout(); display(fig); plt.close(fig)
display(Markdown('**读数：**三轮均按财年向前训练，2023 未进入最终训练。**解释：**减少标签尚未成熟时的时间泄漏。**限制：**同一公司在不同财年可能重复，年度表现也受环境变化影响。'))
```

</details>

![分析图 1](figure-01.png)

**读数：**三轮均按财年向前训练，2023 未进入最终训练。**解释：**减少标签尚未成熟时的时间泄漏。**限制：**同一公司在不同财年可能重复，年度表现也受环境变化影响。


### 2.2 业务核查容量与模型评估指标

确定业务任务：本项目希望在年报公告后，给上市公司排出风险顺序，帮助人工优先核查可能在未来 365 天新增 ST／*ST 的公司。由于人工核查能力有限，因此研究中**事先设定每期只核查风险最高的前 5% 公司作为统一的资源情景**，并使不同年份、不同模型都在相同核查比例下比较；注意：这里的前 5%是**人数比例**，不是分数大于 0.05，也不是预测概率大于 0.5！第 6 章还会检查预算改为 1% 或 10% 时结果如何变化。

若某期有 \(n\) 家公司，核查名额为 \(K=\lceil0.05n\rceil\)；例如 2024 回测的 4,624 家对应 **232 个名额**。分类器按风险分数从高到低排列；Z-score 的含义相反，**Z 值越低，按该基线判断的财务风险越高**，所以比较时按 Z 值从低到高排列。分数并列时按六位股票代码升序，确保每次运行得到同一份名单。

**历史验证主要用 AP 选择模型。**AP（Average Precision）概括模型在不同召回位置上的 Precision–Recall 排序表现，不需要先指定一个分类分数界限。本项目的 2021、2022 验证集分别只有 **43、20 个正例**；若只看前 5% 命中数，名单边界附近一两家公司的名次变化就可能改变结论。AP 能同时检查更完整的风险排序，因此用两年**等权平均 AP**选择分类器和特征组。解读 AP 时必须同时看该年的正例率：随机排序的 AP 参照大致是正例率，两年正例率不同，不能脱离基数直接比较 AP 高低。AP 也会受少量正例影响，所以仍展示逐年结果，不把均值说成稳定优势。

**业务效果另用三个前 5% 指标回答：**

- **Precision@5%＝名单内实际新增 ST 家数／核查名额 \(K\)**：核查一批公司，能命中多少；对应人工工作的产出。
- **Recall@5%＝名单内实际新增 ST 家数／该期全部新增 ST 家数**：已发生的风险事件中，名单覆盖了多少。
- **Lift@5%＝Precision@5%／该期正例率**：相同核查比例下，名单命中率是总体事件率的多少倍，便于理解相对随机抽查的集中程度。

同时报告 **AP、ROC-AUC、命中数及 TP／FP／FN／TN**。ROC-AUC 衡量总体上能否把正例排在负例之前，但总体排序较好不保证最前面的 5% 名单也好；混淆矩阵则把核查命中、核查后未发生、漏掉的事件分别列清楚。

**为什么不以 Accuracy 或普通 F1 为主要选模标准？**新增 ST 的正例率约为 1%；若普通二分类把所有公司都判为不会新增 ST，Accuracy 仍可接近 99%，却一个风险事件也找不到。这个全部判正常的例子说明 Accuracy 的局限，**不能与本项目强制选出前 5% 名单的规则混为一谈**。普通 Precision、Recall 和 F1 都需要先设定超过多少分算正例；对本项目的核查任务，真正先确定的是**能查多少家**，而非统一的 0.5 分数界限。我们并没有弃用 Precision 和 Recall，而是直接报告与业务预算对应的 **Precision@5% 和 Recall@5%**；即使进一步计算 F1@5%，它也只是把这两个数合成一个值，反而不如分别展示核查产出和事件覆盖来得清楚。

<details><summary>查看 Python 代码</summary>

```python
majority_rows = []
for experiment in VALID_EXPERIMENTS:
    evaluation = split_part(experiment, 'eval')
    rate = evaluation.st_next_365d.mean()
    majority_rows.append({
        'experiment': experiment, 'n': len(evaluation),
        'positives': int(evaluation.st_next_365d.sum()),
        'positive_rate': rate,
        'all_normal_accuracy': 1 - rate,
        'all_normal_recall': 0.0,
        'random_ranking_ap_reference': rate,
    })
display(pd.DataFrame(majority_rows).round(4))
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>n</th>
<th>positives</th>
<th>positive_rate</th>
<th>all_normal_accuracy</th>
<th>all_normal_recall</th>
<th>random_ranking_ap_reference</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.9886</td>
<td>0.0</td>
<td>0.0114</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.9952</td>
<td>0.0</td>
<td>0.0048</td>
</tr>
</tbody>
</table>

### 2.4 少数类与训练内预处理
本项目的目标是识别未来新增 ST 的公司，但这类事件在样本中很少。例如最终训练集的 **17,034 条公司财年记录中只有 176 个正例，约占 1.03%**。这意味着模型即使把大多数公司排得合理，也可能很少接触到正例；评估时，少数几家正例的排序变化还会明显影响 AP 和前 5% 命中数。因此，验证集和 2024 回测集始终保留原有正例比例，才能回答面对真实稀少的风险事件，模型能把多少家排进有限的核查名单。如果把评估集人为调整成正负各半，得到的名单命中率就不再对应本项目的业务场景。

**训练阶段如何应对少数类，取决于模型本身。**逻辑回归和决策树使用固定的类别权重设置（`class_weight` 参数取 `balanced`）：训练时提高少数类样本在损失计算或树分裂中的权重，减少模型只关注多数类的倾向；这**不会复制正例，也不会改变验证集的正例率**。KNN 和高斯朴素贝叶斯没有相同的 `class_weight` 参数，因此按各自预先固定的训练方式运行，不能笼统声称四个模型都用了类别加权。加权训练得到的模型分数用于**排序**；尤其不能把逻辑回归加权后的输出直接解读为未经校准的真实 ST 发生概率。

本研究暂不采用 SMOTE。SMOTE 会在训练集的少数类样本之间插值生成新记录；但这里的财务比率来自同一套报表，彼此可能受共同的资产、负债或现金流分母约束。两个真实公司的比率逐列插值后，未必对应一家财务关系合理的公司。SMOTE 也必须严格放在每一轮训练集内部，不能在划分前对全数据生成样本，否则会把评估信息带入训练。

少数类之外，财务比率还可能因分母很小而出现极端值。极端值会明显影响 KNN 的距离、逻辑回归的拟合以及高斯朴素贝叶斯估计的类内分布。因此，每一轮先用**该轮训练集**计算连续特征的第 1 和第 99 百分位，把训练集超出边界的值截到边界，再用**同一组边界**处理对应的验证集或回测集。它保留公司记录，只限制极端数值的影响，不等于认定所有极端值都是错误。`insolvent` 是 0／1 状态，缩尾没有意义，故不处理。缩尾也可能压弱真实的风险信号，所以后续另用 0.5%／99.5% 边界检查结果是否敏感。

缩尾后，逻辑回归、KNN 和高斯朴素贝叶斯再使用 `StandardScaler`。其中，**KNN 尤其需要统一尺度**：否则数值范围大的比率会在距离计算中占据更大权重，即使它未必更有预测价值；标准化也让逻辑回归的正则化作用更可比。决策树按特征阈值分割样本，不依赖不同列之间的距离，因此不做标准化。缩尾边界以及标准化所用的均值、标准差都**只从当轮训练集估计**，再原样用于评估集：在真实预警日，模型不可能事先知道未来评估公司的整体分布。四个分类器的固定参数及这些处理规则依据历史验证设定，2024 回测仅用于报告时间外表现，不用于事后调整主方案。

## 3. 探索性分析（EDA）：建模前先回答三个问题

这一章的三个部分是**三类数据检查**。它们按顺序回答：①财务比率是否存在可能左右模型结果的极端值？②新增 ST 与未新增 ST 的公司在代表性财务指标上有何差别，两类是否仍大量重叠？③各指标之间是否有重复信息，单项指标与标签的方向是否符合财务直觉？这些结果分别帮助解释第 2 章的**训练内缩尾**、第 4 章的**组合建模**和第 5 章的**特征组消融**，不能直接替代跨年份验证。

以下仅使用最终训练期 **2018—2022 年的 17,034 条独立公司财年记录**，其中新增 ST 正例 **176 条（约 1.03%）**。不查看 2024 回测集的分布后再修改清洗规则或挑选变量。

### 3.1 描述统计与极端值：数据需要怎样预处理？

先看每列的中位数、1%／99% 分位数和最小／最大值。中位数代表典型公司；若最大值远离 99% 分位数，说明少数公司可能在距离计算、系数拟合或分布估计中占很大权重。财务比率的分母很小时可以出现极端值，因此**极端不等于录入错误**，本节不据此删除公司。检查结果用于说明为什么各轮模型会在训练集内部估计缩尾边界，并检查替代边界是否改变结论。

<details><summary>查看 Python 代码</summary>

```python
train_profile = split_part(TEST_EXPERIMENT, 'train')
profile = train_profile[FEATURES_12].describe(percentiles=[.01, .5, .99]).T
display(profile[['count', 'mean', 'std', 'min', '1%', '50%', '99%', 'max']].round(3))
print('资不抵债公司年度：', int(train_profile['insolvent'].sum()), '/', len(train_profile))
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>count</th>
<th>mean</th>
<th>std</th>
<th>min</th>
<th>1%</th>
<th>50%</th>
<th>99%</th>
<th>max</th>
</tr>
</thead>
<tbody>
<tr>
<th>x1</th>
<td>17034.0</td>
<td>0.225</td>
<td>0.233</td>
<td>-2.019</td>
<td>-0.341</td>
<td>0.224</td>
<td>0.752</td>
<td>0.944</td>
</tr>
<tr>
<th>x2</th>
<td>17034.0</td>
<td>0.128</td>
<td>0.335</td>
<td>-10.573</td>
<td>-0.970</td>
<td>0.165</td>
<td>0.536</td>
<td>0.814</td>
</tr>
<tr>
<th>x3</th>
<td>17034.0</td>
<td>0.044</td>
<td>0.097</td>
<td>-2.116</td>
<td>-0.309</td>
<td>0.049</td>
<td>0.244</td>
<td>0.840</td>
</tr>
<tr>
<th>x4</th>
<td>17034.0</td>
<td>7.150</td>
<td>15.440</td>
<td>0.026</td>
<td>0.130</td>
<td>3.219</td>
<td>60.933</td>
<td>573.955</td>
</tr>
<tr>
<th>x5</th>
<td>17034.0</td>
<td>0.614</td>
<td>0.517</td>
<td>-0.050</td>
<td>0.063</td>
<td>0.518</td>
<td>2.438</td>
<td>13.914</td>
</tr>
<tr>
<th>cf1</th>
<td>17034.0</td>
<td>0.226</td>
<td>0.465</td>
<td>-6.024</td>
<td>-0.519</td>
<td>0.149</td>
<td>1.740</td>
<td>22.812</td>
</tr>
<tr>
<th>cf2</th>
<td>17034.0</td>
<td>0.050</td>
<td>0.073</td>
<td>-0.704</td>
<td>-0.145</td>
<td>0.049</td>
<td>0.249</td>
<td>0.874</td>
</tr>
<tr>
<th>fcf_ratio</th>
<td>17034.0</td>
<td>0.002</td>
<td>0.081</td>
<td>-0.770</td>
<td>-0.222</td>
<td>0.005</td>
<td>0.200</td>
<td>0.847</td>
</tr>
<tr>
<th>insolvent</th>
<td>17034.0</td>
<td>0.001</td>
<td>0.025</td>
<td>0.000</td>
<td>0.000</td>
<td>0.000</td>
<td>0.000</td>
<td>1.000</td>
</tr>
<tr>
<th>rev_growth_yoy</th>
<td>17034.0</td>
<td>0.325</td>
<td>9.006</td>
<td>-1.309</td>
<td>-0.579</td>
<td>0.094</td>
<td>1.934</td>
<td>944.100</td>
</tr>
<tr>
<th>net_roa</th>
<td>17034.0</td>
<td>0.028</td>
<td>0.094</td>
<td>-2.120</td>
<td>-0.327</td>
<td>0.035</td>
<td>0.206</td>
<td>0.786</td>
</tr>
<tr>
<th>cash_current_liab</th>
<td>17034.0</td>
<td>0.795</td>
<td>1.309</td>
<td>0.001</td>
<td>0.038</td>
<td>0.431</td>
<td>5.974</td>
<td>29.013</td>
</tr>
</tbody>
</table>

```text
资不抵债公司年度： 11 / 17034
```

实际读数：训练期营收同比增长率的中位数为 **0.094**，99% 分位数为 **1.934**，最大值却达到 **944.100**；市值／负债比率 X4 的中位数为 **3.219**，99% 分位数为 **60.933**，最大值为 **573.955**。这说明少数极端记录与典型公司相距很远。`insolvent` 为 1 的记录仅 **11 条**，其中 **2 条**后来新增 ST，数量不足以据此建立稳定的单项判断规则。

对后续建模的作用：连续特征在各轮训练集内部按 1%／99% 分位缩尾，再把相同界限用于该轮评估集，可以限制极值对模型的影响，同时保留公司记录；二元的 `insolvent` 不缩尾。

解释边界：极端增长可能来自真实的低基数，缩尾也可能削弱真实风险信号，所以第 6 章还会检查替代缩尾界限。本表只描述训练数据，不能判断个别公司的原始报表是否有误。

### 3.2 正负例分布：财务信号能否区分新增 ST？

选取四个业务含义不同的代表变量：`x1` 看短期营运资本缓冲，`x3` 看近似 EBIT／资产，`cf2` 看经营现金流／资产，`net_roa` 看净利润／资产。这里同时看**方向**和**重叠**：如果正例整体偏低，说明指标包含风险线索；如果两类分布仍重叠，就不能单靠某个比率或固定界限形成核查名单。

图按正负例分别绘制密度，让仅有 176 条的正例也能看清形状；**密度高度不表示两类公司数量相同**。图形的显示范围按训练期 1%／99% 分位限制，以免少数极值拉长横轴；每轮建模仍重新从该轮训练集估计缩尾界限。

<details><summary>查看 Python 代码</summary>

```python
import matplotlib.pyplot as plt

eda_train = split_part(TEST_EXPERIMENT, 'train')
shown_features = ['x1', 'x3', 'cf2', 'net_roa']
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for feature, ax in zip(shown_features, axes.ravel()):
    low, high = eda_train[feature].quantile([.01, .99])
    for label, color in [(0, '#4472c4'), (1, '#d1495b')]:
        values = eda_train.loc[eda_train.st_next_365d == label, feature]
        values = values.clip(low, high)
        ax.hist(values, bins=35, density=True, alpha=.42,
                color=color, label=f'event={label}')
    ax.set(xlabel=feature, ylabel='Density', title=feature)
    ax.legend(fontsize=8)
fig.suptitle('Training years only: selected feature distributions')
fig.tight_layout()
eda_dir = project_dir / 'outputs' / 'st_risk_simple_models'
eda_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(eda_dir / 'eda_feature_distributions.png', dpi=160,
            bbox_inches='tight')
display(fig)
plt.close(fig)
```

</details>

![分析图 2](figure-02.png)

实际读数：在 176 条正例与 16,858 条负例中，X1 中位数分别为 **0.025／0.226**，X3 为 **−0.024／0.050**，经营现金流／资产为 **0.013／0.049**，净利润／资产为 **−0.040／0.035**。正例中约 **66.5%** 的公司净利润／资产为负，负例中约 **14.7%** 为负。图中虽然能看到总体位置差异，两类在各项指标上仍明显重叠。

对后续建模的作用：盈利、现金流和营运资本较弱与新增 ST 在训练期呈现一致的风险方向，支持继续检验这些指标的组合排序能力；重叠部分则说明某一比率低于零就预警会同时产生误报和漏报。

解释边界：这是描述性比较，不是单变量显著性检验或因果证据；正例只有 176 条，其他年份的分布和差距可能变化。

### 3.3 相关性：指标是否重复，单项信号有多强？

这里检查两种不同关系。**Spearman 热力图比较特征与特征**：它依据数值次序衡量是否一起升降，适合检查含极端值的财务比率是否传递相似信息。**点二列相关比较单项特征与 0／1 标签**：负值表示比率较高时新增 ST 标签倾向较少，正值表示相反方向。连续特征在计算点二列相关前，用训练期 1%／99% 分位限制极端值；二元 `insolvent` 保持原值。

这两项检查都只是描述：特征间高度相关不代表可以直接删去一个变量，单项与标签相关也不证明它加入模型后仍有独立增量。是否带来增量，需要在第 5 章的同样本消融中检验。

<details><summary>查看 Python 代码</summary>

```python
from scipy.stats import pointbiserialr

corr = eda_train[FEATURES_12].corr(method='spearman')
fig, ax = plt.subplots(figsize=(9, 7.6))
image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap='coolwarm')
ax.set_xticks(range(len(FEATURES_12)), FEATURES_12, rotation=60, ha='right')
ax.set_yticks(range(len(FEATURES_12)), FEATURES_12)
ax.set_title('Training years: Spearman feature correlations')
fig.colorbar(image, ax=ax, shrink=.8, label='Spearman rho')
fig.tight_layout()
fig.savefig(eda_dir / 'eda_feature_correlation_heatmap.png', dpi=160,
            bbox_inches='tight')
display(fig)
plt.close(fig)

point_rows = []
y_eda = eda_train.st_next_365d.to_numpy(dtype=int)
for feature in FEATURES_12:
    values = eda_train[feature].to_numpy(dtype=float)
    if feature != 'insolvent':
        low, high = np.quantile(values, [.01, .99])
        values = np.clip(values, low, high)
    r, _ = pointbiserialr(y_eda, values)
    point_rows.append({'feature': feature, 'point_biserial_r': float(r)})
point_biserial = pd.DataFrame(point_rows).sort_values('point_biserial_r')
display(point_biserial.round(4))
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(point_biserial.feature, point_biserial.point_biserial_r,
        color='#4472c4')
ax.axvline(0, color='black', linewidth=.8)
ax.set(xlabel='Point-biserial r',
       title='Training years: one-feature association with new ST')
fig.tight_layout()
fig.savefig(eda_dir / 'eda_point_biserial.png', dpi=160,
            bbox_inches='tight')
display(fig)
plt.close(fig)
```

</details>

![分析图 3](figure-03.png)

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>feature</th>
<th>point_biserial_r</th>
</tr>
</thead>
<tbody>
<tr>
<th>10</th>
<td>net_roa</td>
<td>-0.1590</td>
</tr>
<tr>
<th>2</th>
<td>x3</td>
<td>-0.1436</td>
</tr>
<tr>
<th>1</th>
<td>x2</td>
<td>-0.1222</td>
</tr>
<tr>
<th>0</th>
<td>x1</td>
<td>-0.0864</td>
</tr>
<tr>
<th>9</th>
<td>rev_growth_yoy</td>
<td>-0.0552</td>
</tr>
<tr>
<th>6</th>
<td>cf2</td>
<td>-0.0536</td>
</tr>
<tr>
<th>5</th>
<td>cf1</td>
<td>-0.0526</td>
</tr>
<tr>
<th>4</th>
<td>x5</td>
<td>-0.0442</td>
</tr>
<tr>
<th>11</th>
<td>cash_current_liab</td>
<td>-0.0399</td>
</tr>
<tr>
<th>3</th>
<td>x4</td>
<td>-0.0293</td>
</tr>
<tr>
<th>7</th>
<td>fcf_ratio</td>
<td>-0.0225</td>
</tr>
<tr>
<th>8</th>
<td>insolvent</td>
<td>0.0431</td>
</tr>
</tbody>
</table>

![分析图 4](figure-04.png)

实际读数：特征间绝对 Spearman 相关最高的是 **X3 与净利润／资产（|ρ|＝0.975）**，其次是 **经营现金流／流动负债与经营现金流／资产（|ρ|＝0.908）**。两组都在描述相近的盈利或现金流状况，提示新增特征可能与基础比率重复。单项特征与 ST 标签的点二列相关绝对值最大的是 **净利润／资产（r＝−0.159）**，X3 为 **r＝−0.144**：两者方向符合盈利较低、风险较高的直觉，但系数并不意味着可单独准确预测。

对后续建模的作用：这些结果说明第 5 章必须在**同一批公司**上比较 5→9→10→12 组特征，并反向移除新增组，才能判断相关指标在既有信息之外是否改善排序。

解释边界：pearman 相关不是独立贡献；点二列相关未控制其他变量，且稀有正例使单项统计更不稳定，所以不能单凭本章的热力图或相关系数就宣布某项特征有效，也不能解释为因果关系。

## 4. 固定权重 Z-score 与四个分类器：先确定比较对象

本章回答两个连续问题：传统财务评分在本项目中能否识别风险？**以及**只给五个相同比率时，学习数据中的关系是否比固定权重更有用？先评估不重新训练的 Altman 式 Z-score，再让四个结构不同的分类器使用同一批公司、同五个比率和同一验证年度。这样，模型之间的差异主要来自评分方法，而不是特征数量或样本变化。Z-score 是外部基线，不参加分类器内部的获选排序。

### 4.1 Z-score：先看分区里有谁，再用真实标签评价

**请先分清两种数字。**Z-score 只由当时可用的财务比率算出分数，再按固定界限把公司放入风险区、灰区或安全区；图上每根柱子的**公司总数**是按分数划出的分区规模。公司后来是否真的新增 ST，是 365 天后根据 ST 事件形成的 **0/1 真实标签**，并不是 Z-score 自己预测出来的实际数。下表同时列出各区总数、真实发生 ST 和真实未发生 ST，柱子上也标出真实 ST 人数。

Z-score 按固定公式汇总五项比率，**分数越低代表传统财务困境风险越高**。原始三区为 Z<1.81 的风险区、1.81≤Z≤2.99 的灰区、Z>2.99 的安全区；这些界限来自原研究的破产问题，不能直接当作中国 A 股新增 ST 的合适阈值。因此做两项不同检验：一是观察三区各有多少公司、事件是否集中，二是把所有公司按低 Z 到高 Z 排序，只查前 5%，与机器学习使用相同资源预算。

历史验证结果：2021 年 Z-score 的 AP=0.2313，在 189 家核查名单中命中 22/43 个事件；2022 年 AP=0.0579，在 211 家中命中 7/20 个。原始风险区分别覆盖 729 家（19.4%）和 921 家（21.9%），远超 5% 预算；区外仍分别有 14 和 6 个事件。它说明固定评分有排序信号，同时原界限需要的核查资源过多，也不能覆盖全部事件。两个年度的 AP 差异还提醒我们：不能仅凭某一年给 Z-score 下适用或不适用的定论。

<details><summary>查看 Python 代码</summary>

```python
z_validation_rows = []
z_legacy_rows = []
for experiment in VALID_EXPERIMENTS:
    valid = split_part(experiment, "eval")
    z = valid["z_score"].to_numpy(dtype=float)
    row = {"experiment": experiment}
    row.update(ranking_metrics(valid, -z, "Z_score"))
    z_validation_rows.append(row)

    legacy_flag = z < 1.81
    legacy_hits = int(valid.loc[legacy_flag, "st_next_365d"].sum())
    z_legacy_rows.append({
        "experiment": experiment, "legacy_cutoff": 1.81,
        "flagged": int(legacy_flag.sum()), "hits": legacy_hits,
        "precision": legacy_hits / max(int(legacy_flag.sum()), 1),
        "recall": legacy_hits / int(valid["st_next_365d"].sum()),
    })

z_validation = pd.DataFrame(z_validation_rows)
z_legacy = pd.DataFrame(z_legacy_rows)
print("Z-score在两轮验证集的主要结果：")
display(z_validation[["experiment", "n", "positives", "prevalence", "ap",
                      "roc_auc", "review_n", "hits", "precision_at_5pct",
                      "recall_at_5pct", "lift_at_5pct"]].round(4))
print("原始 Z-score<1.81 分界值：仅作诊断，不用于模型选择。")
display(z_legacy.round(4))
```

</details>

```text
Z-score在两轮验证集的主要结果：
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>n</th>
<th>positives</th>
<th>prevalence</th>
<th>ap</th>
<th>roc_auc</th>
<th>review_n</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
<th>lift_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.2313</td>
<td>0.7769</td>
<td>189</td>
<td>22</td>
<td>0.1164</td>
<td>0.5116</td>
<td>10.1920</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0579</td>
<td>0.7731</td>
<td>211</td>
<td>7</td>
<td>0.0332</td>
<td>0.3500</td>
<td>6.9718</td>
</tr>
</tbody>
</table>

```text
原始 Z-score<1.81 分界值：仅作诊断，不用于模型选择。
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>legacy_cutoff</th>
<th>flagged</th>
<th>hits</th>
<th>precision</th>
<th>recall</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>1.81</td>
<td>729</td>
<td>29</td>
<td>0.0398</td>
<td>0.6744</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>1.81</td>
<td>921</td>
<td>14</td>
<td>0.0152</td>
<td>0.7000</td>
</tr>
</tbody>
</table>

<details><summary>查看 Python 代码</summary>

```python
def z_zone_table(frame, period):
    """按固定 Z-score 界限分区，再与事后真实 ST 标签交叉统计。"""
    zone = pd.Categorical(
        np.select([frame.z_score < 1.81, frame.z_score <= 2.99],
                  ['risk_<1.81', 'grey_1.81_to_2.99'], default='safe_>2.99'),
        categories=['risk_<1.81', 'grey_1.81_to_2.99', 'safe_>2.99'], ordered=True,
    )
    out = frame.assign(z_zone=zone).groupby('z_zone', observed=False).agg(
        n=('stkcd', 'size'), actual_st=('st_next_365d', 'sum'),
    ).reset_index()
    out.insert(0, 'period', period)
    out['actual_non_st'] = out.n - out.actual_st
    out['event_rate'] = out.actual_st / out.n
    out['review_share'] = out.n / len(frame)
    return out

z_zones_validation = pd.concat(
    [z_zone_table(split_part(e, 'eval'), e) for e in VALID_EXPERIMENTS],
    ignore_index=True,
)
print('各区公司数与事后真实标签：')
display(z_zones_validation.round(4))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
zone_colors = ['#d46c4e', '#d4aa55', '#568a7b']
for ax, period in zip(axes, VALID_EXPERIMENTS):
    zt = z_zones_validation.query('period == @period')
    bars = ax.bar(zt.z_zone.astype(str), zt.n, color=zone_colors)
    ax.set(title=f'{period}：Z-score 分区规模与真实 ST 数', ylabel='分区公司总数')
    ax.set_ylim(0, zt.n.max() * 1.20)
    ax.tick_params(axis='x', rotation=20)
    for bar, row in zip(bars, zt.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 25,
                f'{int(row.n)} 家\n实际 ST {int(row.actual_st)}',
                ha='center', va='bottom', fontsize=9)
fig.tight_layout()
display(fig)
plt.close(fig)

# 只有把风险区当作二分类的预测阳性，才能计算 TP/FP/FN/TN。
zone_diagnostic_rows = []
for period in VALID_EXPERIMENTS:
    valid = split_part(period, 'eval')
    predicted_st = valid.z_score < 1.81
    actual_st = valid.st_next_365d.eq(1)
    tp = int((predicted_st & actual_st).sum())
    fp = int((predicted_st & ~actual_st).sum())
    fn = int((~predicted_st & actual_st).sum())
    tn = int((~predicted_st & ~actual_st).sum())
    zone_diagnostic_rows.append({
        'period': period, 'n': len(valid), 'actual_st_total': int(actual_st.sum()),
        'predicted_risk_zone': int(predicted_st.sum()),
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
        'precision': tp / (tp + fp),
        'recall': tp / (tp + fn),
        'accuracy': (tp + tn) / len(valid),
        'all_normal_accuracy': 1 - actual_st.mean(),
    })
zone_diagnostic = pd.DataFrame(zone_diagnostic_rows)
print('若把 Z<1.81 当作预测会新增 ST，得到的二分类诊断：')
display(zone_diagnostic.round(4))
```

</details>

```text
各区公司数与事后真实标签：
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>period</th>
<th>z_zone</th>
<th>n</th>
<th>actual_st</th>
<th>actual_non_st</th>
<th>event_rate</th>
<th>review_share</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>risk_&lt;1.81</td>
<td>729</td>
<td>29</td>
<td>700</td>
<td>0.0398</td>
<td>0.1936</td>
</tr>
<tr>
<th>1</th>
<td>cv_2021</td>
<td>grey_1.81_to_2.99</td>
<td>768</td>
<td>3</td>
<td>765</td>
<td>0.0039</td>
<td>0.2040</td>
</tr>
<tr>
<th>2</th>
<td>cv_2021</td>
<td>safe_&gt;2.99</td>
<td>2268</td>
<td>11</td>
<td>2257</td>
<td>0.0049</td>
<td>0.6024</td>
</tr>
<tr>
<th>3</th>
<td>cv_2022</td>
<td>risk_&lt;1.81</td>
<td>921</td>
<td>14</td>
<td>907</td>
<td>0.0152</td>
<td>0.2191</td>
</tr>
<tr>
<th>4</th>
<td>cv_2022</td>
<td>grey_1.81_to_2.99</td>
<td>924</td>
<td>2</td>
<td>922</td>
<td>0.0022</td>
<td>0.2198</td>
</tr>
<tr>
<th>5</th>
<td>cv_2022</td>
<td>safe_&gt;2.99</td>
<td>2358</td>
<td>4</td>
<td>2354</td>
<td>0.0017</td>
<td>0.5610</td>
</tr>
</tbody>
</table>

![分析图 5](figure-05.png)

```text
若把 Z<1.81 当作预测会新增 ST，得到的二分类诊断：
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>period</th>
<th>n</th>
<th>actual_st_total</th>
<th>predicted_risk_zone</th>
<th>TP</th>
<th>FP</th>
<th>FN</th>
<th>TN</th>
<th>precision</th>
<th>recall</th>
<th>accuracy</th>
<th>all_normal_accuracy</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>3765</td>
<td>43</td>
<td>729</td>
<td>29</td>
<td>700</td>
<td>14</td>
<td>3022</td>
<td>0.0398</td>
<td>0.6744</td>
<td>0.8104</td>
<td>0.9886</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>4203</td>
<td>20</td>
<td>921</td>
<td>14</td>
<td>907</td>
<td>6</td>
<td>3276</td>
<td>0.0152</td>
<td>0.7000</td>
<td>0.7828</td>
<td>0.9952</td>
</tr>
</tbody>
</table>

解读：2021 年共有 **3,765 家**待评价公司，后来实际新增 ST **43 家**。Z-score 把 **729 家**放进风险区；其中 **29 家**后来真的新增 ST（TP），另 **700 家**没有新增（FP）。风险区以外还有 **14 家**后来新增（FN），其余 **3,022 家**没有新增（TN）。若把风险区硬当成预测阳性，Precision＝29/729＝**3.98%**，Recall＝29/43＝**67.44%**。

2022 年同理：**4,203 家**中实际新增 ST **20 家**；Z-score 风险区 **921 家**，其中 **14 家**实际新增、**907 家**未新增；区外漏掉 **6 家**。此时 Precision＝14/921＝**1.52%**，Recall＝14/20＝**70%**。灰区和安全区也有真实 ST，所以安全区并不保证未来不会 ST。

**为什么不直接报普通 Accuracy？**将风险区当预测阳性的 Accuracy 约为 **81.0%／78.3%**，看似不低；但因为 ST 极少，若把所有公司一律说成不会新增 ST，Accuracy 反而约为 **98.9%／99.5%**，却一个 ST 都找不到。因此本项目重点看名单命中密度和覆盖率。按相同 **前 5% 核查容量**，2021 的 189 家名单命中 **22** 个（Precision@5% **11.64%**、Recall@5% **51.16%**）；2022 的 211 家命中 **7** 个（Precision@5% **3.32%**、Recall@5% **35%**）。这与用 Z<1.81 标记全部风险区是**两条不同的决策规则**，分母和召回范围不能混用。

### 4.2 四个分类器：用不同结构检验同一组财务信号

为什么选这四个？逻辑回归提供**线性、易解释**的参照；决策树检验**明确阈值和交互**；KNN 检验**局部相似公司**是否能帮助排序；高斯朴素贝叶斯提供**简单概率分布假设**下的对照。四者都用 X1—X5，能比较模型结构带来的变化。它们不是对所有算法的穷尽搜索；固定参数也只是可复现的候选设置。

每轮训练只从该轮训练集估计缩尾和标准化参数，再用于相应验证集。LR、DT 采用训练期类别权重；KNN、GNB 没有同样的 `class_weight` 设置，不强行把不同算法包装成完全相同的训练机制。分数只用于排序，**不把输出数值直接解释为真实 ST 概率**。逐模型先看跨年 AP 和前 5% 命中，随后在 4.3 汇总比较并按事先规则选模。

<details><summary>查看 Python 代码</summary>

```python
from time import perf_counter
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

MODEL_NAMES=('LR','DT','KNN','GNB')
CLIP_MAIN=(.01,.99)
def new_estimator(name, overrides=None):
    constructors={
        'LR': (LogisticRegression, dict(C=1.0,class_weight='balanced',solver='lbfgs',max_iter=3000)),
        'DT': (DecisionTreeClassifier,dict(max_depth=4,min_samples_leaf=60,class_weight='balanced',random_state=SEED)),
        'KNN': (KNeighborsClassifier,dict(n_neighbors=101,weights='distance',n_jobs=1)),
        'GNB': (GaussianNB,dict(var_smoothing=1e-9)),
    }
    cls,params=constructors[name]
    params.update(overrides or {})
    return cls(**params)

def transform_by_bundle(bundle, frame):
    X=frame[bundle['features']].astype(float).copy()
    continuous=bundle['continuous']
    X.loc[:,continuous]=X[continuous].clip(lower=bundle['lower'],upper=bundle['upper'],axis=1)
    return bundle['scaler'].transform(X) if bundle['scaler'] is not None else X

def score_estimator(estimator, X):
    return estimator.predict_proba(X)[:,1]

def fit_and_score(train,evaluation,features,model_name,clip=CLIP_MAIN,overrides=None):
    features=list(features); continuous=[x for x in features if x!='insolvent']
    X_train=train[features].astype(float).copy()
    low=X_train[continuous].quantile(clip[0]); high=X_train[continuous].quantile(clip[1])
    X_train.loc[:,continuous]=X_train[continuous].clip(lower=low,upper=high,axis=1)
    scaler=StandardScaler().fit(X_train) if model_name in ('LR','KNN','GNB') else None
    X_fit=scaler.transform(X_train) if scaler is not None else X_train
    estimator=new_estimator(model_name,overrides)
    started=perf_counter(); estimator.fit(X_fit,train.st_next_365d.to_numpy(dtype=int)); elapsed=perf_counter()-started
    bundle=dict(model_name=model_name,features=features,continuous=continuous,lower=low,
                upper=high,scaler=scaler,estimator=estimator,clip=clip,fit_seconds=elapsed)
    score=score_estimator(estimator,transform_by_bundle(bundle,evaluation))
    return bundle,score

def predict_with_bundle(bundle,frame):
    return score_estimator(bundle['estimator'],transform_by_bundle(bundle,frame))

parameter_keys={'LR':['C','class_weight','solver','max_iter'],
                'DT':['max_depth','min_samples_leaf','class_weight'],
                'KNN':['n_neighbors','weights','metric'],
                'GNB':['var_smoothing'],
                }
display(pd.DataFrame([{'model':name,'fixed_parameters':str({p:new_estimator(name).get_params()[p] for p in parameter_keys[name]})}
                      for name in MODEL_NAMES]))
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>model</th>
<th>fixed_parameters</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>LR</td>
<td>{'C': 1.0, 'class_weight': 'balanced', 'solver...</td>
</tr>
<tr>
<th>1</th>
<td>DT</td>
<td>{'max_depth': 4, 'min_samples_leaf': 60, 'clas...</td>
</tr>
<tr>
<th>2</th>
<td>KNN</td>
<td>{'n_neighbors': 101, 'weights': 'distance', 'm...</td>
</tr>
<tr>
<th>3</th>
<td>GNB</td>
<td>{'var_smoothing': 1e-09}</td>
</tr>
</tbody>
</table>

<details><summary>查看 Python 代码</summary>

```python
five_model_rows=[]; five_scores={}; five_bundles={}
for model_name in MODEL_NAMES:
    for experiment in VALID_EXPERIMENTS:
        train,valid=split_part(experiment,'train'),split_part(experiment,'eval')
        bundle,score=fit_and_score(train,valid,FEATURES_5,model_name)
        five_bundles[(model_name,experiment)]=bundle
        five_scores[(model_name,experiment)]=score
        five_model_rows.append({'experiment':experiment,'fit_seconds':bundle['fit_seconds'],
                                **ranking_metrics(valid,score,model_name)})
five_validation=pd.DataFrame(five_model_rows)
five_comparison=pd.concat([z_validation,five_validation],ignore_index=True)
five_summary=(five_validation.groupby('model',as_index=False)
              .agg(mean_ap=('ap','mean'),mean_recall_at_5pct=('recall_at_5pct','mean'),
                   total_hits=('hits','sum'),mean_fit_seconds=('fit_seconds','mean')))
model_order={name:i for i,name in enumerate(MODEL_NAMES)}
five_summary['precommitted_order']=five_summary.model.map(model_order)
five_summary=five_summary.sort_values(['mean_ap','mean_recall_at_5pct','precommitted_order'],
                                      ascending=[False,False,True]).reset_index(drop=True)
SELECTED_MODEL=str(five_summary.iloc[0].model)
display(five_validation[['experiment','model','n','positives','prevalence','ap','roc_auc','review_n','hits',
                         'precision_at_5pct','recall_at_5pct','lift_at_5pct','fit_seconds']].round(4))
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>model</th>
<th>n</th>
<th>positives</th>
<th>prevalence</th>
<th>ap</th>
<th>roc_auc</th>
<th>review_n</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
<th>lift_at_5pct</th>
<th>fit_seconds</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>LR</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.1378</td>
<td>0.8575</td>
<td>189</td>
<td>23</td>
<td>0.1217</td>
<td>0.5349</td>
<td>10.6552</td>
<td>0.0098</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>LR</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0649</td>
<td>0.8113</td>
<td>211</td>
<td>7</td>
<td>0.0332</td>
<td>0.3500</td>
<td>6.9718</td>
<td>0.0048</td>
</tr>
<tr>
<th>2</th>
<td>cv_2021</td>
<td>DT</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.0784</td>
<td>0.8164</td>
<td>189</td>
<td>23</td>
<td>0.1217</td>
<td>0.5349</td>
<td>10.6552</td>
<td>0.0165</td>
</tr>
<tr>
<th>3</th>
<td>cv_2022</td>
<td>DT</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0266</td>
<td>0.7528</td>
<td>211</td>
<td>8</td>
<td>0.0379</td>
<td>0.4000</td>
<td>7.9678</td>
<td>0.0228</td>
</tr>
<tr>
<th>4</th>
<td>cv_2021</td>
<td>KNN</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.1615</td>
<td>0.8490</td>
<td>189</td>
<td>22</td>
<td>0.1164</td>
<td>0.5116</td>
<td>10.1920</td>
<td>0.0056</td>
</tr>
<tr>
<th>5</th>
<td>cv_2022</td>
<td>KNN</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0423</td>
<td>0.7619</td>
<td>211</td>
<td>10</td>
<td>0.0474</td>
<td>0.5000</td>
<td>9.9597</td>
<td>0.0060</td>
</tr>
<tr>
<th>6</th>
<td>cv_2021</td>
<td>GNB</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.1210</td>
<td>0.8085</td>
<td>189</td>
<td>16</td>
<td>0.0847</td>
<td>0.3721</td>
<td>7.4123</td>
<td>0.0011</td>
</tr>
<tr>
<th>7</th>
<td>cv_2022</td>
<td>GNB</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0311</td>
<td>0.7544</td>
<td>211</td>
<td>4</td>
<td>0.0190</td>
<td>0.2000</td>
<td>3.9839</td>
<td>0.0010</td>
</tr>
</tbody>
</table>

#### 4.2.1 逻辑回归：检验线性加权能走多远

LR 把标准化后的五项比率组合成一条线性风险轴，再经 sigmoid 形成排序分数。它回答的问题是：在 Z-score 固定权重之外，训练数据估计的一组线性权重是否足够？L2 正则抑制系数过大，`balanced` 权重提高稀有正例在训练损失中的份量；这些参数只由训练轮次决定。若 LR 已有良好表现，更复杂模型未必有必要。

读系数图时要注意：系数对应经过缩尾与标准化的变量，并且是在其他比率同时进入模型时得到；财务指标彼此相关，系数大小和符号可能随样本变化。加权训练后的 `predict_proba` 没有经过校准，不能直接向业务方报作发生概率。

<details><summary>查看 Python 代码</summary>

```python
lr=five_bundles[('LR','cv_2022')]['estimator']
lr_coef=pd.Series(lr.coef_[0],index=FEATURES_5).sort_values()
display(five_validation.query("model=='LR'")[['experiment','ap','roc_auc','hits','precision_at_5pct','recall_at_5pct']].round(4))
fig,ax=plt.subplots(figsize=(7,3.4)); ax.barh(lr_coef.index,lr_coef.values,color='#3b82a0')
ax.axvline(0,color='black',lw=.8); ax.set(title='LR 2022 验证轮：训练得到的标准化系数',xlabel='系数（非因果）')
fig.tight_layout(); display(fig); plt.close(fig)
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>ap</th>
<th>roc_auc</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>0.1378</td>
<td>0.8575</td>
<td>23</td>
<td>0.1217</td>
<td>0.5349</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>0.0649</td>
<td>0.8113</td>
<td>7</td>
<td>0.0332</td>
<td>0.3500</td>
</tr>
</tbody>
</table>

![分析图 6](figure-06.png)

LR 的结果与含义：2021/2022 验证 AP 为 **0.1378/0.0649**，前 5% 分别命中 **23/7** 个事件。与同年 Z-score 的 **22/7** 个相比，名单命中只是 2021 多 1 个、2022 持平；虽然 LR 的 ROC-AUC 较高，不能因此说前端核查显著改善。两年平均 AP 约 **0.1013**，低于 Z-score 的约 **0.1446**。LR 说明五比率可以用可解释的监督线性组合排序，但训练估计权重并未在这两轮稳定压过固定评分。系数图只解释本轮拟合，不能写成单项风险的因果大小。

#### 4.2.2 决策树：检验阈值和指标组合

DT 按单项比率的阈值逐层分组，允许盈利差且流动性差之类的组合，而不要求每项指标对风险都呈线性作用。这一候选的意义在于观察**简单财务规则能否给出可读的风险路径**。限制最大深度为 4、每叶至少 60 条记录，是为了减轻少数正例下的过拟合；类别权重同样只在训练中使用。

图只展示所拟合树的前几层，是本轮模型如何分割训练数据的示意。叶节点会产生大量相同分数；若第 5% 名额边界正好落在并列组，名单对事先规定的股票代码排序规则敏感。因此树图可用于解释模型结构，不能将单条路径当作稳定的 ST 制度规则。

<details><summary>查看 Python 代码</summary>

```python
from sklearn.tree import plot_tree
dt_bundle=five_bundles[('DT','cv_2022')]; dt=dt_bundle['estimator']
display(five_validation.query("model=='DT'")[['experiment','ap','roc_auc','hits','precision_at_5pct','recall_at_5pct']].round(4))
fig,ax=plt.subplots(figsize=(13,5)); plot_tree(dt,feature_names=FEATURES_5,max_depth=2,filled=True,fontsize=8,ax=ax)
ax.set_title('DT 2022 验证轮：训练树前 3 层（缩尾后的比率）'); fig.tight_layout(); display(fig); plt.close(fig)
dt_score=five_scores[('DT','cv_2022')]; k_dt=math.ceil(ALERT_SHARE*len(dt_score))
ranked_dt=np.sort(dt_score)[::-1]; boundary=ranked_dt[k_dt-1]
tie_n=int(np.isclose(dt_score,boundary,rtol=0,atol=1e-12).sum())
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>ap</th>
<th>roc_auc</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>2</th>
<td>cv_2021</td>
<td>0.0784</td>
<td>0.8164</td>
<td>23</td>
<td>0.1217</td>
<td>0.5349</td>
</tr>
<tr>
<th>3</th>
<td>cv_2022</td>
<td>0.0266</td>
<td>0.7528</td>
<td>8</td>
<td>0.0379</td>
<td>0.4000</td>
</tr>
</tbody>
</table>

![分析图 7](figure-07.png)

DT 的结果与含义：2021/2022 AP 为 **0.0784/0.0266**，前 5% 命中 **23/8**，即名单命中不算最低，但完整排序的 AP 明显弱于 LR、KNN 和 Z-score。2022 年第 5% 边界分数的并列组有 **221 家**，几乎与 211 个名额相当：这让谁恰好进入名单高度依赖预定的股票代码 tie-break。因而树路径虽便于向业务解释阈值组合，这一棵浅树不适合作为本次主排序器的充分证据。

#### 4.2.3 KNN：检验财务状况相似的公司是否具有相似风险

KNN 不拟合一条全局公式，而是在缩尾、标准化的五维空间内找 101 个近邻，用距离加权的邻居标签形成风险排序。它回答的是：局部相似性能否捕捉线性模型遗漏的关系？标准化对 KNN 特别重要，因为量纲大的比率会主导距离。101 个邻居用于缓和仅约 1% 正例时邻域标签过稀的问题，但没有保证每个邻域都含正例。

它的弱点也必须和成绩一起看：无正例邻居的公司常得零分，产生大量并列，前端名单可能受距离尺度、邻居数和并列处理影响。邻居标签的加权比例未经概率校准；训练样本自身的近邻拟合效果也不是外推证据。

<details><summary>查看 Python 代码</summary>

```python
knn_rows=five_validation.query("model=='KNN'")
display(knn_rows[['experiment','ap','roc_auc','hits','precision_at_5pct','recall_at_5pct']].round(4))
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
for ax,period in zip(axes,VALID_EXPERIMENTS):
    valid=split_part(period,'eval'); score=five_scores[('KNN',period)]
    for label,color in [(0,'#3b82a0'),(1,'#d46c4e')]:
        ax.hist(score[valid.st_next_365d.to_numpy()==label],bins=35,alpha=.5,density=True,
                color=color,label=f'event={label}')
    ax.set(title=f'{period} 验证：KNN 排序分数',xlabel='近邻分数',ylabel='密度'); ax.legend(fontsize=8)
fig.tight_layout(); display(fig); plt.close(fig)
zero_counts=[int(np.isclose(five_scores[('KNN',e)],0).sum()) for e in VALID_EXPERIMENTS]
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>ap</th>
<th>roc_auc</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>4</th>
<td>cv_2021</td>
<td>0.1615</td>
<td>0.8490</td>
<td>22</td>
<td>0.1164</td>
<td>0.5116</td>
</tr>
<tr>
<th>5</th>
<td>cv_2022</td>
<td>0.0423</td>
<td>0.7619</td>
<td>10</td>
<td>0.0474</td>
<td>0.5000</td>
</tr>
</tbody>
</table>

![分析图 8](figure-08.png)

**KNN 的结果与含义。**2021/2022 AP 为 **0.1615/0.0423**，前 5% 命中 **22/10**。两年表现方向不同：2021 的 AP 高于 LR，却低于 Z-score；2022 的 AP 又低于 LR 和 Z-score，但多命中 3 个事件。零分公司分别有 **2,049/2,282 家**，说明在稀有正例下大量邻域没有正例可用于细分风险。它能在某些年份提供局部排序信号，也暴露明显的并列与跨年不稳；历史平均第一只能理解为预设候选中的微弱领先。

#### 4.2.4 高斯朴素贝叶斯：检验强分布假设的代价

GNB 分别估计正常与新增 ST 两类中每个比率的均值、方差，再组合类条件密度。它训练快、结构简单，作为一个**强假设参照**：若在此假设下仍能稳定排序，说明五项财务信号本身具有一定区分力。`var_smoothing` 只是防止方差过小造成数值不稳定，并不是少数类重采样。

第 3 章已发现 X3 与净利润/资产等指标高度相关，财务比率也有偏态和极端值；给定类别后各特征独立、近似高斯未必成立。输出分数贴近 0 或 1 不等于判断非常确定，更不代表概率校准良好。

<details><summary>查看 Python 代码</summary>

```python
gnb_bundle=five_bundles[('GNB','cv_2022')]; gnb=gnb_bundle['estimator']
gnb_rows=five_validation.query("model=='GNB'")
display(gnb_rows[['experiment','ap','roc_auc','hits','precision_at_5pct','recall_at_5pct']].round(4))
display(pd.DataFrame({'feature':FEATURES_5,'normal_mean':gnb.theta_[0],
                      'event_mean':gnb.theta_[1],'normal_var':gnb.var_[0],
                      'event_var':gnb.var_[1]}).round(3))
extreme=[int(((five_scores[('GNB',e)]<.01)|(five_scores[('GNB',e)]>.99)).sum()) for e in VALID_EXPERIMENTS]
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>ap</th>
<th>roc_auc</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>6</th>
<td>cv_2021</td>
<td>0.1210</td>
<td>0.8085</td>
<td>16</td>
<td>0.0847</td>
<td>0.3721</td>
</tr>
<tr>
<th>7</th>
<td>cv_2022</td>
<td>0.0311</td>
<td>0.7544</td>
<td>4</td>
<td>0.0190</td>
<td>0.2000</td>
</tr>
</tbody>
</table>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>feature</th>
<th>normal_mean</th>
<th>event_mean</th>
<th>normal_var</th>
<th>event_var</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>x1</td>
<td>0.010</td>
<td>-0.827</td>
<td>0.989</td>
<td>1.168</td>
</tr>
<tr>
<th>1</th>
<td>x2</td>
<td>0.016</td>
<td>-1.293</td>
<td>0.956</td>
<td>2.764</td>
</tr>
<tr>
<th>2</th>
<td>x3</td>
<td>0.017</td>
<td>-1.312</td>
<td>0.953</td>
<td>2.974</td>
</tr>
<tr>
<th>3</th>
<td>x4</td>
<td>0.003</td>
<td>-0.258</td>
<td>1.002</td>
<td>0.778</td>
</tr>
<tr>
<th>4</th>
<td>x5</td>
<td>0.005</td>
<td>-0.359</td>
<td>0.997</td>
<td>1.141</td>
</tr>
</tbody>
</table>

GNB 的结果与含义：2021/2022 AP 为 **0.1210/0.0311**，前 5% 命中 **16/4**，两年名单覆盖都弱于多数其他候选。尽管训练速度快，五个比率的相关性和非高斯形状可能使类条件密度的组合失真；分数大量贴近 0 或 1，也不应被写成高度确信。它在这里是一个有用的强假设反例，而非值得按极端分数直接派单的模型。

### 4.3 同五特征比较：先看逐年，再按预定规则获选

同一验证年度中，各方案面对完全相同的公司和正例，前 5% 名单大小也相同。**AP 是选分类器的主指标**，因为它看完整的正例排序；命中、Precision@5% 与 Recall@5% 则回答核查资源能覆盖多少风险。ROC-AUC 补充整体排序信息，但可能掩盖名单最前端的质量。由于 2021 与 2022 的正例基数不同，选择时取两轮 AP 的等权平均，同时必须列出每年结果，不能只报一个均值。完全同分时依次比较平均 Recall@5% 和预设模型顺序。

这里的获选仅指四个**具体参数配置**在两轮历史验证中的排序；Z-score 是独立外部基线。即使分类器均值排第一，也还需单独检验它是否真的超过 Z-score。名单重叠分析回答的是模型是否挑中了同一批公司，参数敏感性回答的是获选结果对附近设置有多敏感。

<details><summary>查看 Python 代码</summary>

```python
display(five_comparison[['experiment','model','n','positives','prevalence','ap','roc_auc',
                         'review_n','hits','precision_at_5pct','recall_at_5pct','lift_at_5pct']].round(4))
display(five_summary[['model','mean_ap','mean_recall_at_5pct','total_hits','mean_fit_seconds']].round(4))
fig,axes=plt.subplots(2,2,figsize=(12,7))
metric_specs=[('ap','AP'),('hits','前 5% 命中'),('recall_at_5pct','Recall@5%'),('roc_auc','ROC-AUC')]
color_map=dict(zip(['Z_score',*MODEL_NAMES],['#7a8793','#336f9e','#679c76','#e4a15a','#965f9e','#d46468']))
for ax,(metric,title) in zip(axes.ravel(),metric_specs):
    data=five_comparison.pivot(index='experiment',columns='model',values=metric).loc[list(VALID_EXPERIMENTS),list(color_map)]
    data.plot.bar(ax=ax,width=.82,color=[color_map[x] for x in data.columns],legend=False)
    ax.set(title=title,xlabel='验证轮',ylabel=title); ax.tick_params(axis='x',rotation=0)
    if metric=='ap':
        ax.scatter(range(2),[split_part(e,'eval').st_next_365d.mean() for e in VALID_EXPERIMENTS],
                   color='black',marker='_',s=250,zorder=5)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',ncol=6,bbox_to_anchor=(.5,1.03))
fig.suptitle('2021／2022 历史验证：同五特征、同前 5% 核查容量',y=1.08)
fig.tight_layout(); display(fig); plt.close(fig)
best_by_year=five_validation.loc[five_validation.groupby('experiment').ap.idxmax(),['experiment','model','ap']]
display(best_by_year)
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>model</th>
<th>n</th>
<th>positives</th>
<th>prevalence</th>
<th>ap</th>
<th>roc_auc</th>
<th>review_n</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
<th>lift_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>Z_score</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.2313</td>
<td>0.7769</td>
<td>189</td>
<td>22</td>
<td>0.1164</td>
<td>0.5116</td>
<td>10.1920</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>Z_score</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0579</td>
<td>0.7731</td>
<td>211</td>
<td>7</td>
<td>0.0332</td>
<td>0.3500</td>
<td>6.9718</td>
</tr>
<tr>
<th>2</th>
<td>cv_2021</td>
<td>LR</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.1378</td>
<td>0.8575</td>
<td>189</td>
<td>23</td>
<td>0.1217</td>
<td>0.5349</td>
<td>10.6552</td>
</tr>
<tr>
<th>3</th>
<td>cv_2022</td>
<td>LR</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0649</td>
<td>0.8113</td>
<td>211</td>
<td>7</td>
<td>0.0332</td>
<td>0.3500</td>
<td>6.9718</td>
</tr>
<tr>
<th>4</th>
<td>cv_2021</td>
<td>DT</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.0784</td>
<td>0.8164</td>
<td>189</td>
<td>23</td>
<td>0.1217</td>
<td>0.5349</td>
<td>10.6552</td>
</tr>
<tr>
<th>5</th>
<td>cv_2022</td>
<td>DT</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0266</td>
<td>0.7528</td>
<td>211</td>
<td>8</td>
<td>0.0379</td>
<td>0.4000</td>
<td>7.9678</td>
</tr>
<tr>
<th>6</th>
<td>cv_2021</td>
<td>KNN</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.1615</td>
<td>0.8490</td>
<td>189</td>
<td>22</td>
<td>0.1164</td>
<td>0.5116</td>
<td>10.1920</td>
</tr>
<tr>
<th>7</th>
<td>cv_2022</td>
<td>KNN</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0423</td>
<td>0.7619</td>
<td>211</td>
<td>10</td>
<td>0.0474</td>
<td>0.5000</td>
<td>9.9597</td>
</tr>
<tr>
<th>8</th>
<td>cv_2021</td>
<td>GNB</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.1210</td>
<td>0.8085</td>
<td>189</td>
<td>16</td>
<td>0.0847</td>
<td>0.3721</td>
<td>7.4123</td>
</tr>
<tr>
<th>9</th>
<td>cv_2022</td>
<td>GNB</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0311</td>
<td>0.7544</td>
<td>211</td>
<td>4</td>
<td>0.0190</td>
<td>0.2000</td>
<td>3.9839</td>
</tr>
</tbody>
</table>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>model</th>
<th>mean_ap</th>
<th>mean_recall_at_5pct</th>
<th>total_hits</th>
<th>mean_fit_seconds</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>KNN</td>
<td>0.1019</td>
<td>0.5058</td>
<td>32</td>
<td>0.0058</td>
</tr>
<tr>
<th>1</th>
<td>LR</td>
<td>0.1013</td>
<td>0.4424</td>
<td>30</td>
<td>0.0073</td>
</tr>
<tr>
<th>2</th>
<td>GNB</td>
<td>0.0761</td>
<td>0.2860</td>
<td>20</td>
<td>0.0011</td>
</tr>
<tr>
<th>3</th>
<td>DT</td>
<td>0.0525</td>
<td>0.4674</td>
<td>31</td>
<td>0.0196</td>
</tr>
</tbody>
</table>

![分析图 9](figure-09.png)

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>model</th>
<th>ap</th>
</tr>
</thead>
<tbody>
<tr>
<th>4</th>
<td>cv_2021</td>
<td>KNN</td>
<td>0.161459</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>LR</td>
<td>0.064893</td>
</tr>
</tbody>
</table>

**为什么最终选 KNN，却不能说它赢了 Z-score。**四分类器两年等权平均 AP：KNN **0.1019**、LR **0.1013**、GNB **0.0761**、DT **0.0525**。KNN 只领先 LR **0.0006**，且逐年 AP 冠军不同（2021 KNN、2022 LR），所以按预设规则让 KNN 进入下一章，并把领先称为**很弱的历史选择信号**。同一两轮中，Z-score 的平均 AP 约 **0.1446**，高于四个分类器；因此不能把在四分类器中获选写成机器学习已优于传统方法。前 5% 命中也不完全跟 AP 同向：KNN 两轮共 32 个、LR 30 个，Z-score 29 个，反映完整排序与固定容量名单关注的范围不同。

<details><summary>查看 Python 代码</summary>

```python
overlap_rows=[]
for period in VALID_EXPERIMENTS:
    valid=split_part(period,'eval'); codes=valid.stkcd.astype(str).to_numpy(); y=valid.st_next_365d.to_numpy()
    k=math.ceil(ALERT_SHARE*len(valid)); chosen={}
    for name in ('Z_score',*MODEL_NAMES):
        score=-valid.z_score.to_numpy() if name=='Z_score' else five_scores[(name,period)]
        order=np.lexsort((codes,-score))[:k]
        chosen[name]=set(codes[order])
    for name in MODEL_NAMES:
        both=chosen[name]&chosen['Z_score']
        overlap_rows.append({'experiment':period,'model':name,'overlap_with_Z':len(both),
                             'same_list_share':len(both)/k})
overlap_table=pd.DataFrame(overlap_rows)
display(overlap_table)
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>model</th>
<th>overlap_with_Z</th>
<th>same_list_share</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>LR</td>
<td>99</td>
<td>0.523810</td>
</tr>
<tr>
<th>1</th>
<td>cv_2021</td>
<td>DT</td>
<td>85</td>
<td>0.449735</td>
</tr>
<tr>
<th>2</th>
<td>cv_2021</td>
<td>KNN</td>
<td>100</td>
<td>0.529101</td>
</tr>
<tr>
<th>3</th>
<td>cv_2021</td>
<td>GNB</td>
<td>70</td>
<td>0.370370</td>
</tr>
<tr>
<th>4</th>
<td>cv_2022</td>
<td>LR</td>
<td>95</td>
<td>0.450237</td>
</tr>
<tr>
<th>5</th>
<td>cv_2022</td>
<td>DT</td>
<td>96</td>
<td>0.454976</td>
</tr>
<tr>
<th>6</th>
<td>cv_2022</td>
<td>KNN</td>
<td>107</td>
<td>0.507109</td>
</tr>
<tr>
<th>7</th>
<td>cv_2022</td>
<td>GNB</td>
<td>67</td>
<td>0.317536</td>
</tr>
</tbody>
</table>

名单重叠结果分析：KNN 与 Z-score 的前 5% 名单在 2021/2022 分别重合 **100/189** 和 **107/211** 家，约一半公司不同。即使命中数接近，两种评分在业务层面会派出相当不同的核查对象。重叠低并不自动证明哪套更好，也不能据此在验证集上临时拼一个集成名单；它提醒业务落地前需要复核不同方案分歧最大的公司。

### 4.4 有限参数敏感性：检查选择是否过度依赖一个设置

上一节使用固定参数，避免边看 2024 回测边调模型；但固定设置也可能碰巧有利。因此每个分类器只改变一个有明确含义的参数：LR 的正则强度、DT 的叶节点最少样本数、KNN 的邻居数、GNB 的方差平滑。仍使用 2021/2022 历史验证，并保持其它步骤不变。

这些比较的作用是**判断附近参数变化是否改变结论的量级**，不是完成全面超参数搜索，也不重新定义 4.3 的预设获选规则。尤其对正例很少的任务，AP 的小幅变化可能由少数公司的排名移动造成，不能仅看最优一格宣布参数已找到。

<details><summary>查看 Python 代码</summary>

```python
sensitivity_grid={'LR':('C',[.1,1,10]),'DT':('min_samples_leaf',[30,60,120]),
                  'KNN':('n_neighbors',[51,101,151]),
                  'GNB':('var_smoothing',[1e-8,1e-9,1e-10]),
                  }
sensitivity_rows=[]
for name,(parameter,values) in sensitivity_grid.items():
    for value in values:
        for period in VALID_EXPERIMENTS:
            train,valid=split_part(period,'train'),split_part(period,'eval')
            _,score=fit_and_score(train,valid,FEATURES_5,name,overrides={parameter:value})
            r=ranking_metrics(valid,score,name)
            sensitivity_rows.append({'model':name,'parameter':parameter,'value':value,'experiment':period,
                                     'ap':r['ap'],'hits':r['hits'],'recall_at_5pct':r['recall_at_5pct']})
sensitivity=pd.DataFrame(sensitivity_rows)
sensitivity_summary=sensitivity.groupby(['model','parameter','value'],as_index=False).agg(
    mean_ap=('ap','mean'),total_hits=('hits','sum'))
display(sensitivity_summary.round(5))
fig,axes=plt.subplots(1,4,figsize=(13,3.2))
for ax,name in zip(axes,MODEL_NAMES):
    sub=sensitivity_summary.query('model==@name')
    ax.plot(range(3),sub.mean_ap,marker='o'); ax.set_xticks(range(3),[f'{v:g}' for v in sub.value])
    ax.set(title=name,xlabel=sub.parameter.iloc[0],ylabel='两年平均 AP');ax.grid(alpha=.2)
fig.suptitle('历史验证单参数敏感性；主结果保持固定参数');fig.tight_layout();display(fig);plt.close(fig)
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>model</th>
<th>parameter</th>
<th>value</th>
<th>mean_ap</th>
<th>total_hits</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>DT</td>
<td>min_samples_leaf</td>
<td>30.0</td>
<td>0.05291</td>
<td>30</td>
</tr>
<tr>
<th>1</th>
<td>DT</td>
<td>min_samples_leaf</td>
<td>60.0</td>
<td>0.05247</td>
<td>31</td>
</tr>
<tr>
<th>2</th>
<td>DT</td>
<td>min_samples_leaf</td>
<td>120.0</td>
<td>0.05207</td>
<td>31</td>
</tr>
<tr>
<th>3</th>
<td>GNB</td>
<td>var_smoothing</td>
<td>0.0</td>
<td>0.07606</td>
<td>20</td>
</tr>
<tr>
<th>4</th>
<td>GNB</td>
<td>var_smoothing</td>
<td>0.0</td>
<td>0.07606</td>
<td>20</td>
</tr>
<tr>
<th>5</th>
<td>GNB</td>
<td>var_smoothing</td>
<td>0.0</td>
<td>0.07606</td>
<td>20</td>
</tr>
<tr>
<th>6</th>
<td>KNN</td>
<td>n_neighbors</td>
<td>51.0</td>
<td>0.08855</td>
<td>33</td>
</tr>
<tr>
<th>7</th>
<td>KNN</td>
<td>n_neighbors</td>
<td>101.0</td>
<td>0.10190</td>
<td>32</td>
</tr>
<tr>
<th>8</th>
<td>KNN</td>
<td>n_neighbors</td>
<td>151.0</td>
<td>0.09801</td>
<td>28</td>
</tr>
<tr>
<th>9</th>
<td>LR</td>
<td>C</td>
<td>0.1</td>
<td>0.10139</td>
<td>30</td>
</tr>
<tr>
<th>10</th>
<td>LR</td>
<td>C</td>
<td>1.0</td>
<td>0.10134</td>
<td>30</td>
</tr>
<tr>
<th>11</th>
<td>LR</td>
<td>C</td>
<td>10.0</td>
<td>0.10153</td>
<td>30</td>
</tr>
</tbody>
</table>

![分析图 10](figure-10.png)

参数诊断：在三个预设邻居数中，KNN 的历史平均 AP 分别为 **0.0886（51）/0.1019（101）/0.0980（151）**，附近变化能改动排序结论；LR 三个 C 的平均 AP 约 **0.1013—0.1015**，差别很小。DT 的叶节点设置和 GNB 的平滑设置在此范围内变化更小。由此可说 KNN 对邻居数有一定敏感性，不能说 101 是全局最优；这项诊断也没有为查看 2024 后换参数提供依据。

## 5. 特征组增量：新增信息是否真的改善排序？

第 4 章只改变模型结构、固定五项财务比率；本章反过来**固定获选分类器 KNN 及其参数，只改变输入特征**。这样才能讨论现金流、资不抵债、成长、盈利与短期流动性在五比率之外是否带来增量。所有组使用同一轮中相同的公司与标签，训练期预处理在各组内部重新拟合，避免把样本组成变化当成特征贡献。

### 5.1 按风险维度做 5→9→10→12 的同样本比较

五项是 Z-score 的财务锚点；九项加入现金流与资不抵债；十项再加入营收同比增长；十二项最后加入净利润/资产和货币资金/流动负债。每一步比较相邻两组的 AP，回答在已经拥有前面信息时，新维度是否进一步改善排序。按两轮**等权平均 AP** 选组；同分偏向列数更少的一组。与此同时列出逐年 AP 和前 5% 命中，避免均值掩盖方向相反的结果。

<details><summary>查看 Python 代码</summary>

```python
ablation_rows = []
ablation_scores = {}
for n_features, features in FEATURE_GROUPS.items():
    for experiment in VALID_EXPERIMENTS:
        valid = split_part(experiment, "eval")
        if n_features == 5:
            score = five_scores[(SELECTED_MODEL, experiment)]
        else:
            train = split_part(experiment, "train")
            _, score = fit_and_score(train, valid, features, SELECTED_MODEL)
        ablation_scores[(n_features, experiment)] = score
        row = {"experiment": experiment, "n_features": n_features}
        row.update(ranking_metrics(valid, score, f"{SELECTED_MODEL}_{n_features}"))
        ablation_rows.append(row)

ablation_validation = pd.DataFrame(ablation_rows)
ablation_summary = (ablation_validation.groupby("n_features", as_index=False)
                    .agg(mean_ap=("ap", "mean"), total_hits=("hits", "sum"),
                         mean_lift=("lift_at_5pct", "mean")))
ablation_summary = ablation_summary.sort_values(
    ["mean_ap", "n_features"], ascending=[False, True]
).reset_index(drop=True)
SELECTED_GROUP = int(ablation_summary.loc[0, "n_features"])
print("分组消融逐轮指标：")
display(ablation_validation[["experiment", "n_features", "ap", "roc_auc",
                             "review_n", "hits", "precision_at_5pct",
                             "recall_at_5pct", "lift_at_5pct"]].round(4))
print("按预先规则选出的特征组：")
display(ablation_summary.round(4))
print("SELECTED_GROUP =", SELECTED_GROUP)

ap_by_group = ablation_validation.pivot(
    index="experiment", columns="n_features", values="ap"
)

conditional_gain = pd.DataFrame({
    "cashflow_and_insolvency_9_minus_5": ap_by_group[9] - ap_by_group[5],
    "revenue_growth_10_minus_9": ap_by_group[10] - ap_by_group[9],
    "profit_and_liquidity_12_minus_10": ap_by_group[12] - ap_by_group[10],
})
print("分组条件增量（AP 差值；按行分别为两轮验证）：")
display(conditional_gain.round(4))

if SELECTED_GROUP != 5:
    chosen = ablation_summary.set_index('n_features').loc[SELECTED_GROUP]
    base = ablation_summary.set_index('n_features').loc[5]
    print(f'选择 {SELECTED_GROUP} 特征是因平均 AP 高于五特征：'
          f'{chosen.mean_ap:.4f} vs {base.mean_ap:.4f}；'
          f'但两轮前 5% 总命中为 {int(chosen.total_hits)} vs '
          f'{int(base.total_hits)}，业务指标未必同向。')
```

</details>

```text
分组消融逐轮指标：
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>n_features</th>
<th>ap</th>
<th>roc_auc</th>
<th>review_n</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
<th>lift_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>5</td>
<td>0.1615</td>
<td>0.8490</td>
<td>189</td>
<td>22</td>
<td>0.1164</td>
<td>0.5116</td>
<td>10.1920</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>5</td>
<td>0.0423</td>
<td>0.7619</td>
<td>211</td>
<td>10</td>
<td>0.0474</td>
<td>0.5000</td>
<td>9.9597</td>
</tr>
<tr>
<th>2</th>
<td>cv_2021</td>
<td>9</td>
<td>0.1422</td>
<td>0.8082</td>
<td>189</td>
<td>21</td>
<td>0.1111</td>
<td>0.4884</td>
<td>9.7287</td>
</tr>
<tr>
<th>3</th>
<td>cv_2022</td>
<td>9</td>
<td>0.0592</td>
<td>0.7807</td>
<td>211</td>
<td>7</td>
<td>0.0332</td>
<td>0.3500</td>
<td>6.9718</td>
</tr>
<tr>
<th>4</th>
<td>cv_2021</td>
<td>10</td>
<td>0.1410</td>
<td>0.8211</td>
<td>189</td>
<td>20</td>
<td>0.1058</td>
<td>0.4651</td>
<td>9.2654</td>
</tr>
<tr>
<th>5</th>
<td>cv_2022</td>
<td>10</td>
<td>0.0475</td>
<td>0.7973</td>
<td>211</td>
<td>7</td>
<td>0.0332</td>
<td>0.3500</td>
<td>6.9718</td>
</tr>
<tr>
<th>6</th>
<td>cv_2021</td>
<td>12</td>
<td>0.1507</td>
<td>0.7943</td>
<td>189</td>
<td>20</td>
<td>0.1058</td>
<td>0.4651</td>
<td>9.2654</td>
</tr>
<tr>
<th>7</th>
<td>cv_2022</td>
<td>12</td>
<td>0.0712</td>
<td>0.7934</td>
<td>211</td>
<td>8</td>
<td>0.0379</td>
<td>0.4000</td>
<td>7.9678</td>
</tr>
</tbody>
</table>

```text
按预先规则选出的特征组：
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>n_features</th>
<th>mean_ap</th>
<th>total_hits</th>
<th>mean_lift</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>12</td>
<td>0.1110</td>
<td>28</td>
<td>8.6166</td>
</tr>
<tr>
<th>1</th>
<td>5</td>
<td>0.1019</td>
<td>32</td>
<td>10.0758</td>
</tr>
<tr>
<th>2</th>
<td>9</td>
<td>0.1007</td>
<td>28</td>
<td>8.3502</td>
</tr>
<tr>
<th>3</th>
<td>10</td>
<td>0.0943</td>
<td>27</td>
<td>8.1186</td>
</tr>
</tbody>
</table>

```text
SELECTED_GROUP = 12
分组条件增量（AP 差值；按行分别为两轮验证）：
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>cashflow_and_insolvency_9_minus_5</th>
<th>revenue_growth_10_minus_9</th>
<th>profit_and_liquidity_12_minus_10</th>
</tr>
<tr>
<th>experiment</th>
<th></th>
<th></th>
<th></th>
</tr>
</thead>
<tbody>
<tr>
<th>cv_2021</th>
<td>-0.0192</td>
<td>-0.0012</td>
<td>0.0098</td>
</tr>
<tr>
<th>cv_2022</th>
<td>0.0168</td>
<td>-0.0116</td>
<td>0.0237</td>
</tr>
</tbody>
</table>

```text
选择 12 特征是因平均 AP 高于五特征：0.1110 vs 0.1019；但两轮前 5% 总命中为 28 vs 32，业务指标未必同向。
```

<details><summary>查看 Python 代码</summary>

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4.1))
years = list(VALID_EXPERIMENTS)
groups = [5, 9, 10, 12]
x = np.arange(len(groups))
width = .34
for j, year in enumerate(years):
    values = [ap_by_group.loc[year, group] for group in groups]
    axes[0].bar(x + (j - .5) * width, values, width, label=year)
axes[0].set_xticks(x, [str(group) for group in groups])
axes[0].set(xlabel='Number of features', ylabel='AP',
            title='Feature groups on the same sample')
axes[0].legend()
gain_labels = ['9−5', '10−9', '12−10']
for j, year in enumerate(years):
    axes[1].bar(np.arange(3) + (j - .5) * width,
                conditional_gain.loc[year].to_numpy(), width, label=year)
axes[1].axhline(0, color='black', linewidth=.8)
axes[1].set_xticks(np.arange(3), gain_labels)
axes[1].set(xlabel='Added group', ylabel='ΔAP',
            title='Conditional incremental value')
axes[1].legend()
fig.tight_layout()
ablation_chart = project_dir / 'outputs' / 'st_risk_simple_models' / 'validation_feature_ablation.png'
fig.savefig(ablation_chart, dpi=160, bbox_inches='tight')
display(fig)
plt.close(fig)
```

</details>

![分析图 11](figure-11.png)

增量结果的完整解释：5/9/10/12 特征的两轮平均 AP 分别为 **0.1019/0.1007/0.0943/0.1110**，按预设主指标选出十二项。但不能只报终点：5→9 的平均增量 **−0.0012**，2021 为负、2022 为正；9→10 的两年增量都为负，平均 **−0.0064**；10→12 的两年都为正，平均 **+0.0167**。因此更准确的结论是：**这套固定加入顺序下，最后一组盈利和短期流动性指标在两轮验证中提供了正增量，而成长指标没有。**

业务名单的结论更谨慎：五项两轮共命中 **32** 个事件，十二项共 **28** 个；2021 从 22 降到 20，2022 从 10 降到 8。AP 选十二项，是因为其完整排序平均更好，**不是因为它在固定 5% 名额下命中更多**。这个目标之间的张力必须保留到 2024 回测和项目结论中，不能写成七项新增比率都提高了预警效果。

### 5.2 反向移除：检验加入顺序造成的错觉

顺序加入的增量是**条件增量**：例如成长指标加入九项时无益，不代表它在所有特征组合下都无益。因此从十二项出发，分别移除现金流/资不抵债、成长、盈利/短期流动性三组，再用同样的历史验证比较。若加入和移除的判断不一致，说明组间可能相互替代或存在模型交互；不能宣称某一组存在稳定、独立的作用。


<details><summary>查看 Python 代码</summary>

```python
LEAVEOUT_GROUPS = {
    "remove_cashflow_insolvency": ["cf1", "cf2", "fcf_ratio", "insolvent"],
    "remove_growth": ["rev_growth_yoy"],
    "remove_profit_liquidity": ["net_roa", "cash_current_liab"],
}
leaveout_rows = []
for label, removed in LEAVEOUT_GROUPS.items():
    remaining = [f for f in FEATURES_12 if f not in removed]
    for experiment in VALID_EXPERIMENTS:
        train, valid = split_part(experiment, "train"), split_part(experiment, "eval")
        _, score = fit_and_score(train, valid, remaining, SELECTED_MODEL)
        row = {"experiment": experiment, "variant": label,
               "removed": ",".join(removed)}
        row.update(ranking_metrics(valid, score, label))
        row["ap_change_vs_full12"] = row["ap"] - float(
            ablation_validation.loc[
                (ablation_validation["experiment"] == experiment)
                & (ablation_validation["n_features"] == 12), "ap"
            ].iloc[0]
        )
        leaveout_rows.append(row)
leaveout_validation = pd.DataFrame(leaveout_rows)
display(leaveout_validation[["experiment", "variant", "ap", "ap_change_vs_full12",
                             "review_n", "hits"]].round(4))
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>experiment</th>
<th>variant</th>
<th>ap</th>
<th>ap_change_vs_full12</th>
<th>review_n</th>
<th>hits</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>remove_cashflow_insolvency</td>
<td>0.1940</td>
<td>0.0432</td>
<td>189</td>
<td>23</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>remove_cashflow_insolvency</td>
<td>0.0699</td>
<td>-0.0013</td>
<td>211</td>
<td>10</td>
</tr>
<tr>
<th>2</th>
<td>cv_2021</td>
<td>remove_growth</td>
<td>0.1814</td>
<td>0.0306</td>
<td>189</td>
<td>22</td>
</tr>
<tr>
<th>3</th>
<td>cv_2022</td>
<td>remove_growth</td>
<td>0.0812</td>
<td>0.0100</td>
<td>211</td>
<td>9</td>
</tr>
<tr>
<th>4</th>
<td>cv_2021</td>
<td>remove_profit_liquidity</td>
<td>0.1410</td>
<td>-0.0098</td>
<td>189</td>
<td>20</td>
</tr>
<tr>
<th>5</th>
<td>cv_2022</td>
<td>remove_profit_liquidity</td>
<td>0.0475</td>
<td>-0.0237</td>
<td>211</td>
<td>7</td>
</tr>
</tbody>
</table>

顺序敏感性的解读：从十二项中移除成长指标，2021/2022 的 AP 分别提高 **0.0306/0.0100**；与 9→10 的负增量同方向，提示该指标在当前候选设置中可能拖累排序。移除现金流/资不抵债组，2021 AP 提高 **0.0432**，2022 略降 **0.0013**，方向不一致。移除盈利/短期流动性组，两年 AP 都下降 **0.0098/0.0237**，与顺序加入的正增量吻合。

这说明十二项获选不能被简化成每组都有用。特别是移除成长后的十一项组合表现值得**未来预先设计的新实验**，但它未列入原先 5/9/10/12 的正式获选集合，不能事后把它变成本轮已验证主方案。各组还可能通过相关性相互替代，以上不是单变量的独立因果贡献。

## 6. 时间外回测：把历史选择放到 2024 检验

前两章已经依据 2021/2022 验证冻结了分类器 KNN 和十二特征。现在用 2018—2022 年训练数据重新拟合这套流程，在 2024 财年对应的 **4,624 家、69 个新增 ST** 上检查排序。2023 财年是标签成熟的时间缓冲，未进入最终训练或回测。

本章依次回答：各候选在同一回测样本上怎样；固定权重、监督评分和新增特征各产生多少表观差值；232 个核查名额具体意味着什么；差值有多不确定；预算和预处理变化后结论是否敏感。2024 的某个候选即便表现更好，也不据此改动已冻结的选择。

### 6.1 五比率下透明展示所有候选，再展示冻结方案

Z-score 与 LR、DT、KNN、GNB 五个五比率评分在相同的 4,624 家和 232 个名额下比较；最后另列 KNN 十二特征的冻结方案。这样既能看模型结构差别，也能看新增特征之后的结果，而不会把两种变化混为一谈。

<details><summary>查看 Python 代码</summary>

```python
final_train=split_part(TEST_EXPERIMENT,'train');final_test=split_part(TEST_EXPERIMENT,'eval')
assert final_train.fiscal_year.max()==2022 and final_test.fiscal_year.eq(2024).all()
test_scores={'Z_score':-final_test.z_score.to_numpy(dtype=float)}
test_bundles={}
for name in MODEL_NAMES:
    bundle,score=fit_and_score(final_train,final_test,FEATURES_5,name)
    test_bundles[name]=bundle;test_scores[name]=score
five_key=SELECTED_MODEL
selected_features=FEATURE_GROUPS[SELECTED_GROUP]
if SELECTED_GROUP==5:
    final_bundle=test_bundles[SELECTED_MODEL];test_score=test_scores[SELECTED_MODEL].copy()
else:
    final_bundle,test_score=fit_and_score(final_train,final_test,selected_features,SELECTED_MODEL)
selected_key=f'{SELECTED_MODEL}_{SELECTED_GROUP}_selected'
test_scores[selected_key]=test_score
test_metrics=pd.DataFrame([ranking_metrics(final_test,score,name) for name,score in test_scores.items()])
display(test_metrics[['model','n','positives','prevalence','ap','roc_auc','review_n','hits',
                      'precision_at_5pct','recall_at_5pct','lift_at_5pct','tp','fp','fn','tn']].round(4))
assert len(final_test)==4624 and final_test.st_next_365d.sum()==69
assert math.ceil(ALERT_SHARE*len(final_test))==232
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>model</th>
<th>n</th>
<th>positives</th>
<th>prevalence</th>
<th>ap</th>
<th>roc_auc</th>
<th>review_n</th>
<th>hits</th>
<th>precision_at_5pct</th>
<th>recall_at_5pct</th>
<th>lift_at_5pct</th>
<th>tp</th>
<th>fp</th>
<th>fn</th>
<th>tn</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>Z_score</td>
<td>4624</td>
<td>69</td>
<td>0.0149</td>
<td>0.0931</td>
<td>0.7132</td>
<td>232</td>
<td>22</td>
<td>0.0948</td>
<td>0.3188</td>
<td>6.3548</td>
<td>22</td>
<td>210</td>
<td>47</td>
<td>4345</td>
</tr>
<tr>
<th>1</th>
<td>LR</td>
<td>4624</td>
<td>69</td>
<td>0.0149</td>
<td>0.0950</td>
<td>0.8042</td>
<td>232</td>
<td>26</td>
<td>0.1121</td>
<td>0.3768</td>
<td>7.5102</td>
<td>26</td>
<td>206</td>
<td>43</td>
<td>4349</td>
</tr>
<tr>
<th>2</th>
<td>DT</td>
<td>4624</td>
<td>69</td>
<td>0.0149</td>
<td>0.0756</td>
<td>0.7636</td>
<td>232</td>
<td>25</td>
<td>0.1078</td>
<td>0.3623</td>
<td>7.2214</td>
<td>25</td>
<td>207</td>
<td>44</td>
<td>4348</td>
</tr>
<tr>
<th>3</th>
<td>KNN</td>
<td>4624</td>
<td>69</td>
<td>0.0149</td>
<td>0.0967</td>
<td>0.7500</td>
<td>232</td>
<td>23</td>
<td>0.0991</td>
<td>0.3333</td>
<td>6.6437</td>
<td>23</td>
<td>209</td>
<td>46</td>
<td>4346</td>
</tr>
<tr>
<th>4</th>
<td>GNB</td>
<td>4624</td>
<td>69</td>
<td>0.0149</td>
<td>0.0834</td>
<td>0.7805</td>
<td>232</td>
<td>21</td>
<td>0.0905</td>
<td>0.3043</td>
<td>6.0660</td>
<td>21</td>
<td>211</td>
<td>48</td>
<td>4344</td>
</tr>
<tr>
<th>5</th>
<td>KNN_12_selected</td>
<td>4624</td>
<td>69</td>
<td>0.0149</td>
<td>0.1136</td>
<td>0.7987</td>
<td>232</td>
<td>26</td>
<td>0.1121</td>
<td>0.3768</td>
<td>7.5102</td>
<td>26</td>
<td>206</td>
<td>43</td>
<td>4349</td>
</tr>
</tbody>
</table>

<details><summary>查看 Python 代码</summary>

```python
fig,axes=plt.subplots(1,3,figsize=(14,3.8))
five_test=test_metrics.query('model in @MODEL_NAMES or model=="Z_score"').set_index('model').loc[['Z_score',*MODEL_NAMES]]
for ax,(metric,title) in zip(axes,[('ap','AP'),('hits','前 5% 命中'),('roc_auc','ROC-AUC')]):
    ax.bar(five_test.index,five_test[metric],color=[color_map[x] for x in five_test.index]);
    ax.set(title=f'2024 回测：{title}',ylabel=title);ax.tick_params(axis='x',rotation=30)
axes[0].axhline(final_test.st_next_365d.mean(),ls='--',color='black',label='正例率');axes[0].legend()
fig.tight_layout();display(fig);plt.close(fig)
```

</details>

![分析图 12](figure-12.png)

2024 同尺度读数：在五比率比较中，Z-score AP **0.0931**、命中 **22/232**；LR 为 **0.0950、26/232**，DT 为 **0.0756、25/232**，KNN 为 **0.0967、23/232**，GNB 为 **0.0834、21/232**。冻结的 **KNN 十二特征**为 AP **0.1136**、命中 **26/232**。因此 2024 五比率 KNN 的 AP 略高于 LR，但 LR 的前 5% 命中多 3 个；冻结方案又与 LR 命中持平。不同指标回答不同问题，不应凭 2024 重新宣布另一个模型冠军。2024 正例率 **1.49%**，高于 2022 的 **0.48%**，单看 AP 绝对数也不能直接解释为模型能力变化。

### 6.2 将差值拆成评分方法与新增特征两段

沿着同一批公司、同一标签和同一 5% 名额，比较 **Z-score → KNN 五特征 → KNN 十二特征**。第一段固定五项输入，观察监督学习评分相对固定权重的差别；第二段固定 KNN 训练方法，观察增加七项比率后的差别；两段合起来才是最终方案相对 Z-score 的表观差值。AP 与名单命中回答不同问题，所以都要报告。

这里的增量是模型之间的回测差值，**不是因果效应**：监督训练、预处理、参数和特征间相互作用都会影响排名。真正能否重复，要看历史逐年结果及下一节的区间。

<details><summary>查看 Python 代码</summary>

```python
indexed=test_metrics.set_index('model')
pairs=[(five_key,'Z_score','supervised_process_on_5_minus_Z'),
       (selected_key,five_key,'added_features_minus_5'),
       (selected_key,'Z_score','final_minus_Z')]
test_increments=pd.DataFrame([{'comparison':label,'delta_ap':indexed.loc[a,'ap']-indexed.loc[b,'ap'],
     'delta_roc_auc':indexed.loc[a,'roc_auc']-indexed.loc[b,'roc_auc'],
     'delta_hits_at_5pct':int(indexed.loc[a,'hits']-indexed.loc[b,'hits']),
     'delta_recall_at_5pct':indexed.loc[a,'recall_at_5pct']-indexed.loc[b,'recall_at_5pct']}
    for a,b,label in pairs])
display(test_increments.round(4))
focus=indexed.loc[['Z_score',five_key,selected_key]]
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
for ax,metric,title in zip(axes,['ap','hits'],['AP','前 5% 命中']):
    ax.bar(['Z-score',f'{SELECTED_MODEL} 5',f'{SELECTED_MODEL} {SELECTED_GROUP}'],focus[metric],
           color=['#7a8793','#336f9e','#679c76']);ax.set(title=f'2024 回测：{title}',ylabel=title)
axes[0].axhline(final_test.st_next_365d.mean(),ls='--',color='black')
fig.tight_layout();display(fig);plt.close(fig)
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>comparison</th>
<th>delta_ap</th>
<th>delta_roc_auc</th>
<th>delta_hits_at_5pct</th>
<th>delta_recall_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>supervised_process_on_5_minus_Z</td>
<td>0.0036</td>
<td>0.0368</td>
<td>1</td>
<td>0.0145</td>
</tr>
<tr>
<th>1</th>
<td>added_features_minus_5</td>
<td>0.0169</td>
<td>0.0487</td>
<td>3</td>
<td>0.0435</td>
</tr>
<tr>
<th>2</th>
<td>final_minus_Z</td>
<td>0.0205</td>
<td>0.0855</td>
<td>4</td>
<td>0.0580</td>
</tr>
</tbody>
</table>

![分析图 13](figure-13.png)

拆解后的业务含义：Z-score→KNN 五特征的 AP 差为 **+0.0036**、前 5% 多命中 **1** 个；KNN 五特征→十二特征的 AP 差为 **+0.0169**、多命中 **3** 个；合起来相对 Z-score 是 **+0.0205 AP、+4 个命中**。这说明本次回测的表观改善主要出现在新增特征这一段，但在历史验证中十二特征的两年 AP 方向并不一致，且第五章的成长维度还出现负增量。故这一年差值是后续核验的线索，不是已证实的通用效果。

### 6.3 把前 5% 名单翻译为核查工作量

业务方不能无限核查，因此把 4,624 家按风险分数降序排列，取 `ceil(0.05×4624)=232` 家。名单内后来新增 ST 是 TP，名单内未发生是 FP，名单外发生是 FN，其余为 TN。**这是固定名额的排序决策，不是分数大于 0.5 的二分类阈值**；没有概率校准，不能把 0.5 当有业务意义的门槛。

PR 曲线展示不同核查范围下命中与覆盖的权衡；随机参照随当年正例率变化。ROC 曲线展示所有阈值上的整体区分能力，但本项目更关心名单前端。混淆矩阵能直观看到多查多少公司、漏掉多少事件，也提醒我们 FP 不是实际业务成本的完整估计：人工复核可能带来更细的收益与费用。

<details><summary>查看 Python 代码</summary>

```python
from sklearn.metrics import precision_recall_curve, roc_curve
import matplotlib.pyplot as plt

y_test = final_test['st_next_365d'].to_numpy(dtype=int)
selected_key = f'{SELECTED_MODEL}_{SELECTED_GROUP}_selected'
k = math.ceil(ALERT_SHARE * len(final_test))
order = np.lexsort((final_test.stkcd.astype(str).to_numpy(), -test_score))
selected_indices = order[:k]
selected_flags = np.zeros(len(final_test), dtype=bool)
selected_flags[selected_indices] = True
tp = int(y_test[selected_flags].sum())
fp = int(k - tp)
fn = int(y_test[~selected_flags].sum())
tn = int((~selected_flags).sum() - fn)
main_row = test_metrics.loc[test_metrics.model == selected_key].iloc[0]
assert (tp, fp, fn, tn) == tuple(int(main_row[x]) for x in ['tp', 'fp', 'fn', 'tn'])
print(f'核查容量：{k} 家；第 {k} 名分数：{test_score[order[k-1]]:.6f}')
display(pd.DataFrame([{'TP 命中': tp, 'FP 核查未发生': fp,
                       'FN 漏报': fn, 'TN 未预警未发生': tn,
                       'Precision@5%': tp/k, 'Recall@5%': tp/int(y_test.sum()),
                       'Lift@5%': (tp/k)/y_test.mean()}]).round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for name, score in test_scores.items():
    precision, recall, _ = precision_recall_curve(y_test, score)
    fpr, tpr, _ = roc_curve(y_test, score)
    axes[0].plot(recall, precision, label=name)
    axes[1].plot(fpr, tpr, label=name)
axes[0].axhline(y_test.mean(), color='gray', linestyle='--', label='event rate')
axes[1].plot([0, 1], [0, 1], color='gray', linestyle='--')
axes[0].set(xlabel='Recall', ylabel='Precision', title='2024 holdout: PR curves')
axes[1].set(xlabel='False positive rate', ylabel='True positive rate', title='2024 holdout: ROC curves')
for axis in axes:
    axis.legend(fontsize=8)
fig.tight_layout()
chart_path = project_dir / 'outputs' / 'st_risk_simple_models' / 'test_2024_pr_roc.png'
chart_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(chart_path, dpi=160, bbox_inches='tight')
display(fig)
plt.close(fig)
```

</details>

```text
核查容量：232 家；第 232 名分数：0.046274
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>TP 命中</th>
<th>FP 核查未发生</th>
<th>FN 漏报</th>
<th>TN 未预警未发生</th>
<th>Precision@5%</th>
<th>Recall@5%</th>
<th>Lift@5%</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>26</td>
<td>206</td>
<td>43</td>
<td>4349</td>
<td>0.1121</td>
<td>0.3768</td>
<td>7.5102</td>
</tr>
</tbody>
</table>

![分析图 14](figure-14.png)

结果解读：冻结的 KNN 十二特征在 2024 命中 **26/69** 个新增 ST，故 Recall@5%＝**37.68%**；232 家中 26 家发生，Precision@5%＝**11.21%**，约为当年总体正例率 **1.49%** 的 **7.51 倍**。还有 **206** 家被核查但未在窗口内新增 ST，**43** 个事件未进入名单。业务价值是把有限核查资源集中在事件更密集的公司，而不是准确宣布谁必然会 ST。

PR 曲线应先看随机参照，再看前端名单是否能在较低覆盖率下维持较高 Precision；ROC-AUC 虽可补充整体排序，却不回答只查 232 家这一资源约束。FP 也可能包括财务困难但未触发 ST 的公司，不能直接等同于无价值核查；FN 则是应复盘的遗漏样本。

### 6.4 配对分层 bootstrap：给差值加上不确定性

2024 只有 **69 个正例**，差几个命中就会明显改变 Recall@5%。因此把正例、负例分别有放回抽样 1,000 次；每次对两个待比方案使用**同一批重抽样公司**，重新按 5% 容量排序并计算 AP 与 Recall@5% 的差。配对保留方案之间的共同样本变化，分层则让每次抽样都保留正负两类；经验分位数形成 95% 区间。

区间跨 0，表示在这类重抽样波动下差值方向不稳定，**不能宣称优势已证实**。即使区间不跨 0，它也只覆盖当前 2024 公司样本的抽样波动，不解决年度制度变化、样本筛选的问题。

<details><summary>查看 Python 代码</summary>

```python
from sklearn.metrics import average_precision_score

BOOTSTRAP_REPS = 1000
y_test = final_test["st_next_365d"].to_numpy(dtype=int)
test_codes = final_test["stkcd"].astype(str).to_numpy()
positive_idx = np.flatnonzero(y_test == 1)
negative_idx = np.flatnonzero(y_test == 0)
rng = np.random.default_rng(SEED)
selected_key = f"{SELECTED_MODEL}_{SELECTED_GROUP}_selected"
compare_pairs = [
    (five_key, "Z_score", "supervised_process_on_5_minus_Z"),
    (selected_key, five_key, "added_features_minus_5"),
    (selected_key, "Z_score", "final_minus_Z"),
]


def recall_at_share(labels, scores, codes, share=ALERT_SHARE):
    """在当前重抽样样本中重新选前 K，沿用原有同分排序规则。"""
    k = math.ceil(share * len(labels))
    order = np.lexsort((codes, -scores))
    return float(labels[order[:k]].sum() / labels.sum())


bootstrap_ap = {label: [] for _, _, label in compare_pairs}
bootstrap_recall = {label: [] for _, _, label in compare_pairs}
for _ in range(BOOTSTRAP_REPS):
    sample = np.concatenate([
        rng.choice(positive_idx, size=len(positive_idx), replace=True),
        rng.choice(negative_idx, size=len(negative_idx), replace=True),
    ])
    sample_y = y_test[sample]
    sample_codes = test_codes[sample]
    ap = {name: average_precision_score(sample_y, score[sample])
          for name, score in test_scores.items()}
    recall = {name: recall_at_share(sample_y, score[sample], sample_codes)
              for name, score in test_scores.items()}
    for left, right, label in compare_pairs:
        bootstrap_ap[label].append(ap[left] - ap[right])
        bootstrap_recall[label].append(recall[left] - recall[right])

observed = test_metrics.set_index("model")
uncertainty_rows = []
for left, right, label in compare_pairs:
    ap_diff = np.asarray(bootstrap_ap[label])
    recall_diff = np.asarray(bootstrap_recall[label])
    uncertainty_rows.append({
        "comparison": label,
        "ap_difference": float(observed.loc[left, "ap"] - observed.loc[right, "ap"]),
        "ap_ci_2_5pct": float(np.quantile(ap_diff, .025)),
        "ap_ci_97_5pct": float(np.quantile(ap_diff, .975)),
        "recall_at_5pct_difference": float(observed.loc[left, "recall_at_5pct"]
                                             - observed.loc[right, "recall_at_5pct"]),
        "recall_ci_2_5pct": float(np.quantile(recall_diff, .025)),
        "recall_ci_97_5pct": float(np.quantile(recall_diff, .975)),
    })
uncertainty = pd.DataFrame(uncertainty_rows)
print("配对抽样差值；区间跨 0 时不称优势已证实：")
display(uncertainty.round(4))
```

</details>

```text
配对抽样差值；区间跨 0 时不称优势已证实：
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>comparison</th>
<th>ap_difference</th>
<th>ap_ci_2_5pct</th>
<th>ap_ci_97_5pct</th>
<th>recall_at_5pct_difference</th>
<th>recall_ci_2_5pct</th>
<th>recall_ci_97_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>supervised_process_on_5_minus_Z</td>
<td>0.0036</td>
<td>-0.0466</td>
<td>0.0670</td>
<td>0.0145</td>
<td>-0.0725</td>
<td>0.0870</td>
</tr>
<tr>
<th>1</th>
<td>added_features_minus_5</td>
<td>0.0169</td>
<td>-0.0352</td>
<td>0.0550</td>
<td>0.0435</td>
<td>-0.0580</td>
<td>0.1159</td>
</tr>
<tr>
<th>2</th>
<td>final_minus_Z</td>
<td>0.0205</td>
<td>-0.0419</td>
<td>0.0875</td>
<td>0.0580</td>
<td>-0.0580</td>
<td>0.1449</td>
</tr>
</tbody>
</table>

解读区间：三个 AP 差值的 95% 区间依次为 **[−0.0466, 0.0670]、[−0.0352, 0.0550]、[−0.0419, 0.0875]**，均跨 0；Recall@5% 差值的区间也均跨 0。点估计的正号意味着在这批 2024 公司上看到了改善，区间跨 0 意味着类似重抽样下也可能看不到改善甚至出现反向。业务表述应是2024 排序有积极信号，**稳定增益尚不确定**，而不是显著优于 Z-score。配对抽样使比较使用同一批公司，但无法替我们生成一个新的、未见过的年份。

### 6.5 稳健性：预算、缩尾和年度变化分别检查什么？

**预算敏感性**把核查比例从 5% 改为 1% 与 10%，检验排序前端扩大或缩小时，命中、Precision 和 Recall 怎样权衡；这是资源情景，不是重新训练模型。**预处理敏感性**将训练期缩尾界限由 1%/99% 改为 0.5%/99.5%，检验极端比率处理是否影响结果；替代界限仍只从训练集估计。**样本敏感性**排除金融行业后重算分母与名单；若被排除样本很少，就不夸大这一检查。

最后并列 2021、2022、2024 的正例率、AP 和前 5% 覆盖。由于正例基数与年度环境不同，跨年 AP 不能只看高低，还要看其相对正例率和名单实际命中。以上都用于描述稳定性，不按 2024 最好的缩尾或预算回头修改冻结方案。

<details><summary>查看 Python 代码</summary>

```python
robustness_rows = []
for share in (0.01, 0.05, 0.10):
    row = ranking_metrics(final_test, test_score, selected_key, share=share)
    robustness_rows.append({
        "check": f"top_{share:.0%}", "n": row["n"],
        "positives": row["positives"], "review_n": row["review_n"],
        "hits": row["hits"], "precision": row["hits"] / row["review_n"],
        "recall": row["hits"] / row["positives"],
        "lift": (row["hits"] / row["review_n"]) / row["prevalence"],
        "ap": row["ap"],
    })

non_financial = ~final_test["industrycode"].fillna("").astype(str).str.startswith("J")
nf_test = final_test.loc[non_financial].copy()
nf_score = test_score[np.asarray(non_financial)]
nf_row = ranking_metrics(nf_test, nf_score, selected_key)
robustness_rows.append({
    "check": "exclude_financial_J", "n": nf_row["n"],
    "positives": nf_row["positives"], "review_n": nf_row["review_n"],
    "hits": nf_row["hits"], "precision": nf_row["precision_at_5pct"],
    "recall": nf_row["recall_at_5pct"], "lift": nf_row["lift_at_5pct"],
    "ap": nf_row["ap"],
})

_, alt_score = fit_and_score(
    final_train, final_test, FEATURE_GROUPS[SELECTED_GROUP],
    SELECTED_MODEL, clip=(0.005, 0.995),
)
alt_row = ranking_metrics(final_test, alt_score, selected_key)
robustness_rows.append({
    "check": "clip_0.5_99.5", "n": alt_row["n"],
    "positives": alt_row["positives"], "review_n": alt_row["review_n"],
    "hits": alt_row["hits"], "precision": alt_row["precision_at_5pct"],
    "recall": alt_row["recall_at_5pct"], "lift": alt_row["lift_at_5pct"],
    "ap": alt_row["ap"],
})
robustness = pd.DataFrame(robustness_rows)
display(robustness.round(4))
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>check</th>
<th>n</th>
<th>positives</th>
<th>review_n</th>
<th>hits</th>
<th>precision</th>
<th>recall</th>
<th>lift</th>
<th>ap</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>top_1%</td>
<td>4624</td>
<td>69</td>
<td>47</td>
<td>9</td>
<td>0.1915</td>
<td>0.1304</td>
<td>12.8326</td>
<td>0.1136</td>
</tr>
<tr>
<th>1</th>
<td>top_5%</td>
<td>4624</td>
<td>69</td>
<td>232</td>
<td>26</td>
<td>0.1121</td>
<td>0.3768</td>
<td>7.5102</td>
<td>0.1136</td>
</tr>
<tr>
<th>2</th>
<td>top_10%</td>
<td>4624</td>
<td>69</td>
<td>463</td>
<td>40</td>
<td>0.0864</td>
<td>0.5797</td>
<td>5.7896</td>
<td>0.1136</td>
</tr>
<tr>
<th>3</th>
<td>exclude_financial_J</td>
<td>4603</td>
<td>69</td>
<td>231</td>
<td>26</td>
<td>0.1126</td>
<td>0.3768</td>
<td>7.5085</td>
<td>0.1141</td>
</tr>
<tr>
<th>4</th>
<td>clip_0.5_99.5</td>
<td>4624</td>
<td>69</td>
<td>232</td>
<td>28</td>
<td>0.1207</td>
<td>0.4058</td>
<td>8.0880</td>
<td>0.1303</td>
</tr>
</tbody>
</table>

<details><summary>查看 Python 代码</summary>

```python
capacity = robustness.loc[robustness['check'].isin(['top_1%', 'top_5%', 'top_10%'])]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(capacity.review_n, capacity.precision, marker='o')
axes[1].plot(capacity.review_n, capacity.recall, marker='o')
for ax, ylabel in zip(axes, ['Precision', 'Recall']):
    ax.set(xlabel='Firms reviewed', ylabel=ylabel)
    ax.grid(alpha=.25)
fig.suptitle('2024 capacity sensitivity; fixed risk ordering')
fig.tight_layout()
fig.savefig(eda_dir / 'test_2024_capacity_sensitivity.png', dpi=160,
            bbox_inches='tight')
display(fig)
plt.close(fig)

temporal_rows = []
for year in VALID_EXPERIMENTS:
    row = ablation_validation.loc[(ablation_validation.experiment == year)
                                  & (ablation_validation.n_features == SELECTED_GROUP)].iloc[0]
    temporal_rows.append({'year': year, 'n': int(row.n), 'positives': int(row.positives),
                          'positive_rate': row.prevalence, 'ap': row.ap,
                          'hits_at_5pct': int(row.hits),
                          'recall_at_5pct': row.recall_at_5pct})
row = test_metrics.loc[test_metrics.model == selected_key].iloc[0]
temporal_rows.append({'year': 'holdout_2024', 'n': int(row.n),
                      'positives': int(row.positives), 'positive_rate': row.prevalence,
                      'ap': row.ap, 'hits_at_5pct': int(row.hits),
                      'recall_at_5pct': row.recall_at_5pct})
temporal_robustness = pd.DataFrame(temporal_rows)
display(temporal_robustness.round(4))
print('非金融子样本移除公司数：', len(final_test) - len(nf_test),
      '；此项检验若移除很少，解释力有限。')
main = robustness.set_index('check').loc['top_5%']
alternative = robustness.set_index('check').loc['clip_0.5_99.5']
print(f'缩尾敏感性：主规则 AP={main.ap:.4f}、命中={int(main.hits)}；'
      f'改用 0.5%／99.5% 后 AP={alternative.ap:.4f}、'
      f'命中={int(alternative.hits)}。这是敏感性结果，不据此换主方案。')
```

</details>

![分析图 15](figure-15.png)

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>year</th>
<th>n</th>
<th>positives</th>
<th>positive_rate</th>
<th>ap</th>
<th>hits_at_5pct</th>
<th>recall_at_5pct</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>cv_2021</td>
<td>3765</td>
<td>43</td>
<td>0.0114</td>
<td>0.1507</td>
<td>20</td>
<td>0.4651</td>
</tr>
<tr>
<th>1</th>
<td>cv_2022</td>
<td>4203</td>
<td>20</td>
<td>0.0048</td>
<td>0.0712</td>
<td>8</td>
<td>0.4000</td>
</tr>
<tr>
<th>2</th>
<td>holdout_2024</td>
<td>4624</td>
<td>69</td>
<td>0.0149</td>
<td>0.1136</td>
<td>26</td>
<td>0.3768</td>
</tr>
</tbody>
</table>

```text
非金融子样本移除公司数： 21 ；此项检验若移除很少，解释力有限。
缩尾敏感性：主规则 AP=0.1136、命中=26；改用 0.5%／99.5% 后 AP=0.1303、命中=28。这是敏感性结果，不据此换主方案。
```

稳健性读数与取舍：若只查前 **1%＝47 家**，命中 **9** 个，Precision **19.15%**、Recall **13.04%**；查前 **5%＝232 家**，命中 **26** 个，Precision **11.21%**、Recall **37.68%**；查前 **10%＝463 家**，命中 **40** 个，Precision **8.64%**、Recall **57.97%**。扩大预算提高覆盖率，同时平均命中密度下降；真正的比例应由人工核查成本和漏报代价决定，而不是让模型凭 AP 自行决定。

替代缩尾 0.5%/99.5% 时，2024 AP 从 **0.1136** 变为 **0.1303**、命中从 **26** 变为 **28**，说明结果对极值处理有敏感性；该替代方案不能因为看到了 2024 改善就取代冻结方案。排除金融行业只移除 **21 家**，命中仍为 26，检查范围有限。十二特征方案在 2021/2022/2024 的 AP 为 **0.1507/0.0712/0.1136**，对应正例率 **1.14%/0.48%/1.49%**，波动提示仍需更新年份检验。

## 7. 业务解读与探索：从风险排名到可操作的问题

第 6 章回答模型在回测中排得怎样，本章回答如果把名单交给人工核查，能如何理解与使用。先看风险是否集中在名单前端、哪些公司被漏掉；再用训练期的规则与聚类描述典型财务画像；最后看冻结模型在 2024 的排序依赖哪些特征。**关联规则、聚类和置乱重要性是探索或事后解释，不参与第 4—5 章选模**，也不自动成为新预警规则。

### 7.1 风险分层、名单内未发生与名单外发生

把 2024 的公司按风险排名切成十组，可以判断名单头部的事件是否集中；再查看前 5% 中后来未发生的公司与名单外后来发生的公司，为人工复核和漏报复盘提供样本。标签是事后才知道的，不能写成当时已识别的事实。行业表汇总样本、事件和入选数，帮助发现可能需要人工解释的分布差异，但小行业不据此单独设阈值。

<details><summary>查看 Python 代码</summary>

```python
import matplotlib.pyplot as plt

casebook = final_test[["stkcd", "fiscal_year", "predict_date", "industrycode",
                       "industryname", "st_next_365d", "z_score"]].copy()
casebook["risk_score"] = test_score
casebook = casebook.sort_values(
    ["risk_score", "stkcd"], ascending=[False, True], kind="mergesort"
).reset_index(drop=True)
review_n = math.ceil(ALERT_SHARE * len(casebook))
casebook["rank"] = np.arange(1, len(casebook) + 1)
casebook["review_flag"] = (casebook["rank"] <= review_n).astype(int)
casebook["risk_decile"] = np.minimum(
    10, np.floor((casebook["rank"] - 1) * 10 / len(casebook)).astype(int) + 1
)
decile_summary = (casebook.groupby("risk_decile", as_index=False)
                  .agg(n=("stkcd", "size"), positives=("st_next_365d", "sum"),
                       mean_score=("risk_score", "mean")))
decile_summary["positive_rate"] = decile_summary["positives"] / decile_summary["n"]
display(decile_summary[["risk_decile", "n", "positives", "positive_rate"]].round(4))

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(decile_summary["risk_decile"].astype(str),
       decile_summary["positive_rate"] * 100, color="#31688e")
ax.axhline(y_test.mean() * 100, color="#d1495b", linestyle="--",
           label="2024 event rate")
ax.set(xlabel="Risk decile (1 = highest)", ylabel="New ST rate (%)",
       title="Holdout risk stratification")
ax.legend()
fig.tight_layout()
chart_dir = project_dir / "outputs" / "st_risk_simple_models"
chart_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(chart_dir / "test_2024_risk_deciles.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>risk_decile</th>
<th>n</th>
<th>positives</th>
<th>positive_rate</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>1</td>
<td>463</td>
<td>40</td>
<td>0.0864</td>
</tr>
<tr>
<th>1</th>
<td>2</td>
<td>462</td>
<td>8</td>
<td>0.0173</td>
</tr>
<tr>
<th>2</th>
<td>3</td>
<td>463</td>
<td>4</td>
<td>0.0086</td>
</tr>
<tr>
<th>3</th>
<td>4</td>
<td>462</td>
<td>4</td>
<td>0.0087</td>
</tr>
<tr>
<th>4</th>
<td>5</td>
<td>462</td>
<td>2</td>
<td>0.0043</td>
</tr>
<tr>
<th>5</th>
<td>6</td>
<td>463</td>
<td>3</td>
<td>0.0065</td>
</tr>
<tr>
<th>6</th>
<td>7</td>
<td>462</td>
<td>1</td>
<td>0.0022</td>
</tr>
<tr>
<th>7</th>
<td>8</td>
<td>463</td>
<td>2</td>
<td>0.0043</td>
</tr>
<tr>
<th>8</th>
<td>9</td>
<td>462</td>
<td>3</td>
<td>0.0065</td>
</tr>
<tr>
<th>9</th>
<td>10</td>
<td>462</td>
<td>2</td>
<td>0.0043</td>
</tr>
</tbody>
</table>

![分析图 16](figure-16.png)

风险分层的意义：最高风险十分位含 **463 家、40 个事件**，事件率 **8.64%**，约为全体 **1.49%** 的 **5.8 倍**，覆盖了 69 个事件中的约 **58%**。这支持风险向排序头部集中的业务叙述，也与前 5% 名单命中 26 个相吻合。十分位只是排名分组，8.64% 是该组在 2024 的事后事件率，不能当作群内每家公司的个人预测概率；若部署到未来，需持续监测名单容量和命中密度。

<details><summary>查看 Python 代码</summary>

```python
industry_summary = (casebook.assign(
    broad_industry=casebook['industrycode'].fillna('unknown').astype(str).str[:1]
).groupby('broad_industry', as_index=False)
 .agg(n=('stkcd', 'size'), positives=('st_next_365d', 'sum'),
      review_n=('review_flag', 'sum')))
industry_summary['positive_rate'] = industry_summary.positives / industry_summary.n
industry_summary = industry_summary.sort_values('n', ascending=False)
display(industry_summary[['broad_industry', 'n', 'positives', 'review_n',
                          'positive_rate']].round(4))

display(pd.crosstab(casebook.review_flag, casebook.st_next_365d,
                    rownames=['进入名单'], colnames=['新增 ST']))
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>broad_industry</th>
<th>n</th>
<th>positives</th>
<th>review_n</th>
<th>positive_rate</th>
</tr>
</thead>
<tbody>
<tr>
<th>2</th>
<td>C</td>
<td>3190</td>
<td>44</td>
<td>140</td>
<td>0.0138</td>
</tr>
<tr>
<th>8</th>
<td>I</td>
<td>373</td>
<td>5</td>
<td>25</td>
<td>0.0134</td>
</tr>
<tr>
<th>5</th>
<td>F</td>
<td>173</td>
<td>5</td>
<td>8</td>
<td>0.0289</td>
</tr>
<tr>
<th>3</th>
<td>D</td>
<td>137</td>
<td>1</td>
<td>1</td>
<td>0.0073</td>
</tr>
<tr>
<th>6</th>
<td>G</td>
<td>104</td>
<td>1</td>
<td>0</td>
<td>0.0096</td>
</tr>
<tr>
<th>12</th>
<td>M</td>
<td>98</td>
<td>1</td>
<td>1</td>
<td>0.0102</td>
</tr>
<tr>
<th>10</th>
<td>K</td>
<td>87</td>
<td>2</td>
<td>16</td>
<td>0.0230</td>
</tr>
<tr>
<th>13</th>
<td>N</td>
<td>83</td>
<td>2</td>
<td>12</td>
<td>0.0241</td>
</tr>
<tr>
<th>4</th>
<td>E</td>
<td>83</td>
<td>6</td>
<td>11</td>
<td>0.0723</td>
</tr>
<tr>
<th>1</th>
<td>B</td>
<td>77</td>
<td>0</td>
<td>1</td>
<td>0.0000</td>
</tr>
<tr>
<th>11</th>
<td>L</td>
<td>71</td>
<td>2</td>
<td>5</td>
<td>0.0282</td>
</tr>
<tr>
<th>17</th>
<td>R</td>
<td>49</td>
<td>0</td>
<td>3</td>
<td>0.0000</td>
</tr>
<tr>
<th>0</th>
<td>A</td>
<td>38</td>
<td>0</td>
<td>2</td>
<td>0.0000</td>
</tr>
<tr>
<th>9</th>
<td>J</td>
<td>21</td>
<td>0</td>
<td>1</td>
<td>0.0000</td>
</tr>
<tr>
<th>16</th>
<td>Q</td>
<td>17</td>
<td>0</td>
<td>3</td>
<td>0.0000</td>
</tr>
<tr>
<th>15</th>
<td>P</td>
<td>9</td>
<td>0</td>
<td>1</td>
<td>0.0000</td>
</tr>
<tr>
<th>7</th>
<td>H</td>
<td>8</td>
<td>0</td>
<td>2</td>
<td>0.0000</td>
</tr>
<tr>
<th>18</th>
<td>S</td>
<td>5</td>
<td>0</td>
<td>0</td>
<td>0.0000</td>
</tr>
<tr>
<th>14</th>
<td>O</td>
<td>1</td>
<td>0</td>
<td>0</td>
<td>0.0000</td>
</tr>
</tbody>
</table>

<table border="1" class="dataframe">
<thead>
<tr>
<th>新增 ST</th>
<th>0</th>
<th>1</th>
</tr>
<tr>
<th>进入名单</th>
<th></th>
<th></th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>4349</td>
<td>43</td>
</tr>
<tr>
<th>1</th>
<td>206</td>
<td>26</td>
</tr>
</tbody>
</table>

误报、漏报与行业表在业务中的意义：232 家名单中 **206 家**在 365 天内未新增 ST，名单外仍有 **43 家**后来新增 ST；前者占用核查名额，后者提示仍有未覆盖风险。行业表中如制造业样本 **3,190 家、事件 44 个**，样本量远大于多数行业；某些行业仅几十家公司或少数事件，比例容易波动。要讨论行业公平性或定制策略，需更多年份和稳定样本，不能凭本表得出行业因果结论。

### 7.2 训练期关联规则：把单项财务弱点组成可读画像

先把营运资本为负、留存收益为负、盈利为负、现金流为负等定义为业务上可理解的布尔条件，再比较双条件组合覆盖多少公司、其中多少后来新增 ST。事件率回答该组合中的风险有多集中；lift 是组合事件率除以训练期整体正例率，回答比训练基数高多少倍。要求一定的覆盖量，避免极少数公司的偶然高 lift 占据榜首。

这一分析只用 **2018—2022 训练期**，用于给人工核查提供解释线索。多个组合中挑出的高 lift 自带选择偏差；它没有在独立年份验证，不能替代模型前 5% 名单，也不能说明这些条件导致 ST。

<details><summary>查看 Python 代码</summary>

```python
from itertools import combinations

mining_train = split_part(TEST_EXPERIMENT, 'train')
flags = pd.DataFrame({
    'working_capital_negative': mining_train.x1 < 0,
    'retained_profit_negative': mining_train.x2 < 0,
    'operating_profit_negative': mining_train.x3 < 0,
    'cashflow_assets_negative': mining_train.cf2 < 0,
    'revenue_growth_negative': mining_train.rev_growth_yoy < 0,
    'net_profit_negative': mining_train.net_roa < 0,
    'insolvent': mining_train.insolvent == 1,
}, index=mining_train.index)
base_rate = mining_train.st_next_365d.mean()
rule_rows = []
for size in (1, 2):
    for antecedent in combinations(flags.columns, size):
        mask = flags[list(antecedent)].all(axis=1)
        covered = int(mask.sum())
        hits = int(mining_train.loc[mask, 'st_next_365d'].sum())
        if covered < 50 or hits < 3:
            continue
        rate = hits / covered
        rule_rows.append({'conditions': ' & '.join(antecedent),
                          'covered': covered, 'positives': hits,
                          'positive_rate': rate, 'lift_vs_train': rate / base_rate})
association_rules = (pd.DataFrame(rule_rows)
                     .sort_values(['lift_vs_train', 'covered'], ascending=[False, False])
                     .reset_index(drop=True))
print('训练样本正例率：', round(base_rate, 4), '；展示规则数：', len(association_rules))
display(association_rules.head(12).round(4))
```

</details>

```text
训练样本正例率： 0.0103 ；展示规则数： 21
```

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>conditions</th>
<th>covered</th>
<th>positives</th>
<th>positive_rate</th>
<th>lift_vs_train</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>working_capital_negative &amp; cashflow_assets_neg...</td>
<td>377</td>
<td>37</td>
<td>0.0981</td>
<td>9.4987</td>
</tr>
<tr>
<th>1</th>
<td>working_capital_negative &amp; operating_profit_ne...</td>
<td>667</td>
<td>60</td>
<td>0.0900</td>
<td>8.7062</td>
</tr>
<tr>
<th>2</th>
<td>working_capital_negative &amp; net_profit_negative</td>
<td>794</td>
<td>65</td>
<td>0.0819</td>
<td>7.9231</td>
</tr>
<tr>
<th>3</th>
<td>working_capital_negative &amp; retained_profit_neg...</td>
<td>758</td>
<td>60</td>
<td>0.0792</td>
<td>7.6610</td>
</tr>
<tr>
<th>4</th>
<td>retained_profit_negative &amp; operating_profit_ne...</td>
<td>1184</td>
<td>78</td>
<td>0.0659</td>
<td>6.3760</td>
</tr>
<tr>
<th>5</th>
<td>retained_profit_negative &amp; net_profit_negative</td>
<td>1284</td>
<td>84</td>
<td>0.0654</td>
<td>6.3317</td>
</tr>
<tr>
<th>6</th>
<td>retained_profit_negative &amp; cashflow_assets_neg...</td>
<td>722</td>
<td>46</td>
<td>0.0637</td>
<td>6.1663</td>
</tr>
<tr>
<th>7</th>
<td>operating_profit_negative &amp; cashflow_assets_ne...</td>
<td>906</td>
<td>50</td>
<td>0.0552</td>
<td>5.3413</td>
</tr>
<tr>
<th>8</th>
<td>cashflow_assets_negative &amp; net_profit_negative</td>
<td>959</td>
<td>52</td>
<td>0.0542</td>
<td>5.2479</td>
</tr>
<tr>
<th>9</th>
<td>working_capital_negative &amp; revenue_growth_nega...</td>
<td>1016</td>
<td>55</td>
<td>0.0541</td>
<td>5.2393</td>
</tr>
<tr>
<th>10</th>
<td>retained_profit_negative &amp; revenue_growth_nega...</td>
<td>1149</td>
<td>60</td>
<td>0.0522</td>
<td>5.0540</td>
</tr>
<tr>
<th>11</th>
<td>operating_profit_negative &amp; revenue_growth_neg...</td>
<td>1507</td>
<td>75</td>
<td>0.0498</td>
<td>4.8167</td>
</tr>
</tbody>
</table>

关联规则的实际发现：训练期整体新增 ST 率约 **1.03%**；营运资本为负且经营现金流/资产为负覆盖 **377** 个公司财年，其中 **37** 个后来新增 ST，事件率 **9.81%**，lift 约 **9.50**。另一条营运资本为负且经营利润为负覆盖 **667** 条、发生 **60** 个，事件率 **9.00%**。前一规则更集中，后一规则覆盖更广；业务上可把它们理解成不同的人工排查入口，而非自动判 ST 的硬规则。

表中一共展示 **21** 个候选组合，挑最高 lift 本身会高估泛化表现。它们没有独立年份复核、未与最终模型名单做增量比较，不能写进模型效果结论，也不能解释为负现金流导致 ST。

### 7.3 聚类画像：不看标签时财务状态会怎样分组？

用五项训练期财务比率先按训练期分位缩尾、标准化，再预设 K-means 分为三群。聚类时**不输入 ST 标签**；完成分群后才计算各群事件率。这回答的是公司财务状态是否形成可描述的群，而不是直接训练一个 ST 分类器。看各群的比率中位数，才能解释高风险群究竟弱在盈利、现金流还是营运资本。

群数三是展示性选择，群号本身没有经济含义。群的大小和画像受特征、缩尾及距离尺度影响；事后看到某群事件率高，不等于已验证其对新年份有预测能力。

<details><summary>查看 Python 代码</summary>

```python
from sklearn.cluster import KMeans

cluster_features = ['x1', 'x2', 'x3', 'cf2', 'net_roa']
raw_cluster = mining_train[cluster_features].astype(float)
q_low = raw_cluster.quantile(.01)
q_high = raw_cluster.quantile(.99)
clipped_cluster = raw_cluster.clip(lower=q_low, upper=q_high, axis=1)
cluster_scaler = StandardScaler().fit(clipped_cluster)
X_cluster = cluster_scaler.transform(clipped_cluster)
clusterer = KMeans(n_clusters=3, n_init=10, random_state=SEED)
cluster_id = clusterer.fit_predict(X_cluster)
clustered = mining_train[cluster_features + ['st_next_365d']].copy()
clustered['cluster'] = cluster_id
cluster_summary = (clustered.groupby('cluster', as_index=False)
                   .agg(n=('st_next_365d', 'size'),
                        positives=('st_next_365d', 'sum')))
cluster_summary['positive_rate'] = cluster_summary.positives / cluster_summary.n
display(cluster_summary.round(4))
cluster_profile = clustered.groupby('cluster')[cluster_features].median()
display(cluster_profile.round(3))
fig, ax = plt.subplots(figsize=(7, 3.7))
ax.bar(cluster_summary.cluster.astype(str),
       cluster_summary.positive_rate * 100, color='#31688e')
ax.axhline(base_rate * 100, color='#d1495b', linestyle='--',
           label='Training average')
ax.set(xlabel='Cluster (arbitrary label)', ylabel='New ST rate (%)',
       title='Training years: financial profiles')
ax.legend()
fig.tight_layout()
fig.savefig(chart_dir / 'training_financial_clusters.png', dpi=160,
            bbox_inches='tight')
display(fig)
plt.close(fig)
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>cluster</th>
<th>n</th>
<th>positives</th>
<th>positive_rate</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>0</td>
<td>9612</td>
<td>88</td>
<td>0.0092</td>
</tr>
<tr>
<th>1</th>
<td>1</td>
<td>6253</td>
<td>13</td>
<td>0.0021</td>
</tr>
<tr>
<th>2</th>
<td>2</td>
<td>1169</td>
<td>75</td>
<td>0.0642</td>
</tr>
</tbody>
</table>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>x1</th>
<th>x2</th>
<th>x3</th>
<th>cf2</th>
<th>net_roa</th>
</tr>
<tr>
<th>cluster</th>
<th></th>
<th></th>
<th></th>
<th></th>
<th></th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>0.145</td>
<td>0.122</td>
<td>0.036</td>
<td>0.031</td>
<td>0.021</td>
</tr>
<tr>
<th>1</th>
<td>0.372</td>
<td>0.266</td>
<td>0.090</td>
<td>0.088</td>
<td>0.074</td>
</tr>
<tr>
<th>2</th>
<td>0.103</td>
<td>-0.205</td>
<td>-0.129</td>
<td>0.007</td>
<td>-0.143</td>
</tr>
</tbody>
</table>

![分析图 17](figure-17.png)

聚类画像的实际发现：三群中，编号 2 的 **1,169** 条公司财年发生 **75** 个事件，事件率 **6.42%**；其留存收益/资产、近似 EBIT/资产、净利润/资产中位数分别约 **−0.205/−0.129/−0.143**，呈现较明显的亏损画像。编号 1 的 **6,253** 条仅 **13** 个事件，事件率 **0.21%**，盈利与现金流中位数更高；编号 0 处于两者之间（**9,612** 条、**88** 个事件、**0.92%**）。

这表明即使不把 ST 标签交给聚类算法，财务状态也可形成与事后事件率不同的群，便于描述风险画像。但群 2只是本次训练集的任意编号；三群预设且未对新年份验证，不能把聚类事件率当作可部署的风险概率。

### 7.4 置乱重要性：最终模型在 2024 依赖哪些输入？

对冻结的 KNN 十二特征模型，在 2024 回测样本中逐列打乱数值，保持其他列和标签不变；若 AP 下降，说明当前排序依赖该列提供的信息。这个方法可以解释**模型在本次回测里的依赖**，比拿 LR 系数或 DT 分裂去冒充 KNN 的解释更贴近最终方案。

它仍是事后诊断：十二项特征可能互相替代，单列打乱的下降不等于独立经济贡献；只有五次重复，稀少正例也会让估计波动。不会根据 2024 的重要性重新选择特征。

<details><summary>查看 Python 代码</summary>

```python
from sklearn.inspection import permutation_importance

features = final_bundle['features']
continuous = final_bundle['continuous']
X_importance = final_test[features].astype(float).copy()
X_importance.loc[:, continuous] = X_importance[continuous].clip(
    lower=final_bundle['lower'], upper=final_bundle['upper'], axis=1
)
if final_bundle['scaler'] is not None:
    X_importance = final_bundle['scaler'].transform(X_importance)
expected_score = final_bundle['estimator'].predict_proba(X_importance)[:, 1]
assert np.allclose(expected_score, test_score)

permutation = permutation_importance(
    final_bundle['estimator'], X_importance, y_test,
    n_repeats=5, random_state=SEED, scoring='average_precision', n_jobs=1,
)
importance = pd.DataFrame({
    'feature': features,
    'ap_decrease_mean': permutation.importances_mean,
    'ap_decrease_sd': permutation.importances_std,
}).sort_values('ap_decrease_mean', ascending=False)
display(importance.round(4))
fig, ax = plt.subplots(figsize=(8, 4.8))
ranked = importance.sort_values('ap_decrease_mean')
ax.barh(ranked.feature, ranked.ap_decrease_mean, color='#3a86ff')
ax.axvline(0, color='black', linewidth=.8)
ax.set(xlabel='Mean AP decrease after permutation',
       title='Exploratory feature dependence on the 2024 holdout')
fig.tight_layout()
fig.savefig(chart_dir / 'test_2024_feature_dependence.png',
            dpi=160, bbox_inches='tight')
display(fig)
plt.close(fig)
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>feature</th>
<th>ap_decrease_mean</th>
<th>ap_decrease_sd</th>
</tr>
</thead>
<tbody>
<tr>
<th>10</th>
<td>net_roa</td>
<td>0.0417</td>
<td>0.0051</td>
</tr>
<tr>
<th>7</th>
<td>fcf_ratio</td>
<td>0.0232</td>
<td>0.0033</td>
</tr>
<tr>
<th>6</th>
<td>cf2</td>
<td>0.0215</td>
<td>0.0121</td>
</tr>
<tr>
<th>2</th>
<td>x3</td>
<td>0.0176</td>
<td>0.0094</td>
</tr>
<tr>
<th>0</th>
<td>x1</td>
<td>0.0171</td>
<td>0.0114</td>
</tr>
<tr>
<th>3</th>
<td>x4</td>
<td>0.0062</td>
<td>0.0103</td>
</tr>
<tr>
<th>11</th>
<td>cash_current_liab</td>
<td>0.0029</td>
<td>0.0028</td>
</tr>
<tr>
<th>4</th>
<td>x5</td>
<td>0.0019</td>
<td>0.0028</td>
</tr>
<tr>
<th>8</th>
<td>insolvent</td>
<td>0.0000</td>
<td>0.0000</td>
</tr>
<tr>
<th>5</th>
<td>cf1</td>
<td>-0.0023</td>
<td>0.0067</td>
</tr>
<tr>
<th>9</th>
<td>rev_growth_yoy</td>
<td>-0.0043</td>
<td>0.0058</td>
</tr>
<tr>
<th>1</th>
<td>x2</td>
<td>-0.0150</td>
<td>0.0156</td>
</tr>
</tbody>
</table>

![分析图 18](figure-18.png)

**置乱结果的读法。**2024 中打乱 `net_roa` 后 AP 平均下降约 **0.0417**，`fcf_ratio` 下降 **0.0232**，`cf2` 下降 **0.0215**，说明冻结 KNN 的本次排序较依赖盈利与现金流信息。`x2` 的 AP 下降为负（约 **−0.0150**），意味着本次置乱反而改善了 AP；它可能反映冗余、噪声或小样本波动，**不能直接宣称 x2 对 ST 有保护作用**。`insolvent` 的置乱差约为 0，也可能因为该列在样本中极稀少。

这里是对已经看过的 2024 的事后模型解释，只有五次置乱；相关特征会互相替代，单列下降不等于独立因果贡献。它能帮助说明模型在本次名单里用了哪些信息，却不应用于重新挑选本次获选特征。

## 8. 结论与复现：回答研究问题，也说明证据有多强

### 8.1 两个研究问题的回答

问题一：Altman 式 Z-score 对中国 A 股新增 ST 是否有用？先看它能否把事件排向前端，再看原始三区若作为业务阈值要核查多少公司、会漏掉多少事件。能排序与原阈值可直接落地是两回事。

问题二：监督学习和新增风险维度带来多少增量？按历史验证选择分类器及特征组，再在 2024 用相同公司和核查预算拆开比较五特征监督评分与新增特征的差值。最后同时报告 AP、名单命中和配对区间；**点估计向好不等于稳定胜出**。

<details><summary>查看 Python 代码</summary>

```python
import json
import joblib

OUTPUT_DIR = project_dir / "outputs" / "st_risk_simple_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
tables = {
    "validation_z_baseline": z_validation,
    "validation_z_legacy_cutoff": z_legacy,
    "validation_z_zones": z_zones_validation,
    "validation_parameter_sensitivity": sensitivity,
    "validation_parameter_sensitivity_summary": sensitivity_summary,
    "validation_top5_overlap": overlap_table,
    "validation_five_feature_models": five_comparison,
    "validation_feature_ablation": ablation_validation,
    "validation_ablation_summary": ablation_summary,
    "validation_conditional_ap_gain": conditional_gain.reset_index(),
    "validation_leaveout": leaveout_validation,
    "test_2024_metrics": test_metrics,
    "test_2024_five_feature_models": five_test.reset_index(),
    "test_2024_ap_uncertainty": uncertainty[["comparison", "ap_difference", "ap_ci_2_5pct", "ap_ci_97_5pct"]],
    "test_2024_recall_uncertainty": uncertainty[["comparison", "recall_at_5pct_difference", "recall_ci_2_5pct", "recall_ci_97_5pct"]],
    "test_2024_uncertainty": uncertainty,
    "test_2024_increments": test_increments,
    "temporal_robustness": temporal_robustness,
    "association_rules_train": association_rules,
    "financial_clusters_train": cluster_summary,
    "financial_cluster_profile_train": cluster_profile.reset_index(),
    "eda_point_biserial_train": point_biserial,
    "test_2024_robustness": robustness,
    "test_2024_predictions": casebook,
    "test_2024_risk_deciles": decile_summary,
    "test_2024_industries": industry_summary,
    "test_2024_permutation_importance": importance,
}
for stem, table in tables.items():
    table.to_csv(OUTPUT_DIR / f"{stem}.csv", index=False, encoding="utf-8-sig")
joblib.dump(final_bundle, OUTPUT_DIR / "model_bundle.joblib")

config = {
    "seed": SEED, "review_share": ALERT_SHARE,
    "validation_experiments": list(VALID_EXPERIMENTS),
    "test_experiment": TEST_EXPERIMENT,
    "selected_model": SELECTED_MODEL, "selected_n_features": SELECTED_GROUP,
    "selected_features": FEATURE_GROUPS[SELECTED_GROUP],
    "clip_quantiles": list(CLIP_MAIN),
    "selection_metric": "equal-year mean AP; tie: equal-year mean Recall@5%; then precommitted model order",
    "label": "next 365 days ST announcement after report announcement",
    "test_used_for_revised_selection": False,
    "test_previously_inspected_under_prior_protocol": True,
    "candidate_models": list(MODEL_NAMES),
    "fixed_estimator_parameters": {name: {p: new_estimator(name).get_params()[p] for p in parameter_keys[name]} for name in MODEL_NAMES},
}
(OUTPUT_DIR / "experiment_config.json").write_text(
    json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
)

z_ap = float(test_metrics.loc[test_metrics.model == "Z_score", "ap"].iloc[0])
five_ap = float(test_metrics.loc[test_metrics.model == five_key, "ap"].iloc[0])
final_ap = float(test_metrics.loc[test_metrics.model == selected_key, "ap"].iloc[0])
final_hits = int(test_metrics.loc[test_metrics.model == selected_key, "hits"].iloc[0])
print(f"选择：{SELECTED_MODEL}，{SELECTED_GROUP} 个特征；2024 留出集 n={len(final_test)}，正例={y_test.sum()}。")
print(f"2024 AP：Z={z_ap:.4f}，同五特征 ML={five_ap:.4f}，最终={final_ap:.4f}。")
print(f"前 5% 名单 {review_n} 家，命中 {final_hits} 家 ST；其余指标见输出表。")
print("配对区间用于判断领先是否稳健；若跨过 0，不应宣称优势已被证实。")
print("结果目录：", OUTPUT_DIR.relative_to(project_dir))
```

</details>

```text
选择：KNN，12 个特征；2024 留出集 n=4624，正例=69。
2024 AP：Z=0.0931，同五特征 ML=0.0967，最终=0.1136。
前 5% 名单 232 家，命中 26 家 ST；其余指标见输出表。
配对区间用于判断领先是否稳健；若跨过 0，不应宣称优势已被证实。
结果目录： outputs\st_risk_simple_models
```

<details><summary>查看 Python 代码</summary>

```python
test_z_zones=z_zone_table(final_test,'holdout_2024')
test_z_zones.to_csv(OUTPUT_DIR/'test_2024_z_zones.csv',index=False,encoding='utf-8-sig')
display(test_z_zones.round(4))
z_risk=test_z_zones.iloc[0];z_missed=int(test_z_zones.actual_st.sum()-z_risk.actual_st)
ap_gap=float(indexed.loc[selected_key,'ap']-indexed.loc['Z_score','ap'])
ci=uncertainty.set_index('comparison').loc['final_minus_Z']
display(Markdown(f'**问题一｜固定权重 Z-score：**2024 财年 AP={indexed.loc["Z_score","ap"]:.4f}，前 5% 的 232 家命中 {int(indexed.loc["Z_score","hits"])} 个；按原始 Z<1.81 界限需核查 {int(z_risk.n)} 家（{z_risk.review_share:.1%}），仍漏掉区外 {z_missed} 个。说明它有排序价值，但原界限的资源代价与 ST 任务不匹配，不能直接用作最优阈值。\n\n'
    f'**问题二｜监督学习与新特征：**历史两轮四分类器中按平均 AP 选 {SELECTED_MODEL}，再选 {SELECTED_GROUP} 特征。2024 该方案 AP={indexed.loc[selected_key,"ap"]:.4f}，前 5% 命中 {int(indexed.loc[selected_key,"hits"])} 个，Precision={indexed.loc[selected_key,"precision_at_5pct"]:.2%}、Recall={indexed.loc[selected_key,"recall_at_5pct"]:.2%}、Lift={indexed.loc[selected_key,"lift_at_5pct"]:.2f}；相对 Z 的 AP 点估计差={ap_gap:+.4f}，配对 95% 区间 [{ci.ap_ci_2_5pct:.4f},{ci.ap_ci_97_5pct:.4f}]。'+('区间跨零，不能声称稳定优于 Z。' if ci.ap_ci_2_5pct<=0<=ci.ap_ci_97_5pct else '本次区间未跨零，仍需跨年核查。')))
historical_z_ap=float(z_validation.ap.mean())
historical_selected_ap=float(ablation_validation.loc[
    ablation_validation.n_features.eq(SELECTED_GROUP),'ap'].mean())
display(Markdown(f'**历史验证对照：**Z-score 两年平均 AP={historical_z_ap:.4f}，'
    f'{SELECTED_MODEL} {SELECTED_GROUP} 特征={historical_selected_ap:.4f}。'
    '历史两轮并不支持监督学习方案稳定超过固定权重基线；2024 的点估计改善只是一年回测，须连同区间和年份差异报告。'))

assert len(test_z_zones)==3 and test_z_zones.n.sum()==4624
assert test_z_zones.actual_st.sum()==69 and z_risk.actual_st==40 and z_missed==29
assert final_test.predict_date.nunique()==55
assert indexed.loc[selected_key,'hits']==indexed.loc['LR','hits']==26
assert indexed.loc['Z_score','hits']==22
```

</details>

<table border="1" class="dataframe">
<thead>
<tr>
<th></th>
<th>period</th>
<th>z_zone</th>
<th>n</th>
<th>actual_st</th>
<th>actual_non_st</th>
<th>event_rate</th>
<th>review_share</th>
</tr>
</thead>
<tbody>
<tr>
<th>0</th>
<td>holdout_2024</td>
<td>risk_&lt;1.81</td>
<td>1116</td>
<td>40</td>
<td>1076</td>
<td>0.0358</td>
<td>0.2413</td>
</tr>
<tr>
<th>1</th>
<td>holdout_2024</td>
<td>grey_1.81_to_2.99</td>
<td>997</td>
<td>10</td>
<td>987</td>
<td>0.0100</td>
<td>0.2156</td>
</tr>
<tr>
<th>2</th>
<td>holdout_2024</td>
<td>safe_&gt;2.99</td>
<td>2511</td>
<td>19</td>
<td>2492</td>
<td>0.0076</td>
<td>0.5430</td>
</tr>
</tbody>
</table>

**问题一｜固定权重 Z-score：**2024 财年 AP=0.0931，前 5% 的 232 家命中 22 个；按原始 Z<1.81 界限需核查 1116 家（24.1%），仍漏掉区外 29 个。说明它有排序价值，但原界限的资源代价与 ST 任务不匹配，不能直接用作最优阈值。

**问题二｜监督学习与新特征：**历史两轮四分类器中按平均 AP 选 KNN，再选 12 特征。2024 该方案 AP=0.1136，前 5% 命中 26 个，Precision=11.21%、Recall=37.68%、Lift=7.51；相对 Z 的 AP 点估计差=+0.0205，配对 95% 区间 [-0.0419,0.0875]。区间跨零，不能声称稳定优于 Z。

**历史验证对照：**Z-score 两年平均 AP=0.1446，KNN 12 特征=0.1110。历史两轮并不支持监督学习方案稳定超过固定权重基线；2024 的点估计改善只是一年回测，须连同区间和年份差异报告。

### 8.2 证据边界

第一，目标与理论不完全相同。原始 Z-score 面向特定历史样本中的企业破产，本项目标签是中国沪深 A 股在财报披露后 365 天内新增 ST／*ST。制度、市场和预测窗口都不同，所以我们检验的是**本项目口径下的适用性**，不能宣称推翻或证实理论在所有中国企业上适用。

第二，样本是完整案例。X3 只使用真实利息费用，缺失不补零，也不以财务费用代替；因此 2018 年以前及部分后续公司被排除。这样保住了比率口径，却使结论只适用于进入宽表的样本。筛选若与风险有关，性能不能无条件推广到全部 A 股。2018—2022 最终训练期只有 176 个正例，2022 验证只有 20 个，2024 回测只有 69 个，单年命中和 AP 都可能明显波动。

第三，排序、概率和归因要分开。本项目交付的是固定容量的风险排序，没有做概率校准，模型分数不能读作 ST 发生概率。特征组消融、关联规则、聚类和置乱重要性都只能描述在当前样本与流程中的关系，不能推出制度原因或因果作用。尤其当配对区间跨零时，应说2024 点估计改善，但稳定优势尚未证实。



### 8.3 从原始数据到结果文件的复现顺序

先按顺序执行 SQL `01` 至 `05`，按既定口径构建财务宽表、公告后预测时点、365 天新增 ST 标签与实验切分，核对各实验的公司数和正例数，再导出 `model_experiment.csv`。随后将 CSV 放在项目根目录，在 notebooks 目录**按单元格顺序**运行本 notebook：读取与验收 → 仅训练期 EDA → 历史验证选分类器和特征组 → 2024 时间外回测与不确定性 → 业务探索 → 保存表、图和训练后的模型 bundle。公司级名单仅供本地检查。结果写入 `notebooks/outputs/st_risk_simple_models/`。

复现时保留输入 CSV、SQL 口径、Python 包版本与随机种子；更改国泰安下载范围、数据截止日、真实利息费用处理或 ST 事件定义后，需重新验收 SQL 宽表并重跑整份 notebook。下方最后一个单元格打印输入、输出、环境和核心数量检查。

<details><summary>查看 Python 代码</summary>

```python
print('输入：',csv_path.name)
print('输出：',OUTPUT_DIR.relative_to(project_dir))
print('Python 环境：pandas',pd.__version__,'scikit-learn',sklearn.__version__)
print('已保存表数：',len(tables)+1,'；最终模型：',SELECTED_MODEL,'；特征数：',SELECTED_GROUP)
assert len(five_validation)==8 and len(test_metrics)==6
assert int(indexed.loc[selected_key,'review_n'])==232
print('建模 CSV 至结果导出验收通过。')
```

</details>

```text
输入： model_experiment.csv
输出： outputs\st_risk_simple_models
Python 环境：pandas 2.3.3 scikit-learn 1.7.2
已保存表数： 28 ；最终模型： KNN ；特征数： 12
建模 CSV 至结果导出验收通过。
```