<div align="center">

# RCPRB - US Recession Probabilities in Pseudo Real Time: Yield-Curve Probit vs Logit and LightGBM
### 8 Leading Indicators, NBER Announcement Lag, Horizons of 3, 6 and 12 Months, 5 Recessions and the 2022-2024 False Alarm

<br/>

![Data](https://img.shields.io/badge/Data-FRED%20%7C%20NBER%20%7C%20Fama--French-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Probit%20%7C%20Logit%20%7C%20LightGBM-0F766E?style=flat-square)
![AUC3](https://img.shields.io/badge/LightGBM%20AUC%203%20months-0.92-0F766E?style=flat-square)
![AUC12](https://img.shields.io/badge/Term%20spread%20AUC%2012%20months-0.78-0F766E?style=flat-square)
![Alarm](https://img.shields.io/badge/Yield%20curve%202023-73%25%2C%20no%20recession-B91C1C?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**Will the US be in recession a year from now? A pseudo-real-time test of the yield curve, the most quoted recession signal, against richer statistical and machine-learning models, with the delays a forecaster really faces.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>562</h2><sub>monthly forecast origins, Dec 1979 to Sep 2026</sub></td>
<td align="center"><h2>0.92</h2><sub>LightGBM AUC, 3 months ahead</sub></td>
<td align="center"><h2>0.78</h2><sub>term-spread probit AUC, 12 months ahead (best)</sub></td>
<td align="center"><h2>0 / 4</h2><sub>recessions since 1990 where the term spread passed 50%</sub></td>
<td align="center"><h2>73%</h2><sub>term-spread probability in 2023, no recession followed</sub></td>
<td align="center"><h2>+3.3 months</h2><sub>Sahm rule trigger after the recession start (mean)</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary & Release Lags](#data-dictionary--release-lags)
6. [Models & Hyperparameters](#models--hyperparameters)
7. [Mathematical Formulation](#mathematical-formulation)
8. [Results](#results)
9. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [FAQ](#faq)
15. [Author](#author)

---

## Problem & Protocol

Banks set their IFRS 9 forward-looking scenarios, treasurers their hedges and central banks their policy partly on the odds of a coming recession. The New York Fed publishes such a probability from the yield curve alone (Estrella and Mishkin, 1998). From 2022 to 2024 the curve stayed inverted for two years and no recession came. `RCPRB` asks how good these probabilities really are and whether more information helps.

- **Target.** The NBER recession indicator (`USREC`) h months after the forecast origin, for h = 3, 6 and 12.
- **Information set.** Eight indicators observed at the end of month t; macro data (unemployment, payrolls, industrial production, housing starts) lagged one month for their release delay. The unpublished October 2025 unemployment rate (federal shutdown) is carried forward from September.
- **Label delay.** The NBER dates turning points 4 to 21 months after they occur. A model refit at origin t only trains on targets dated at least 12 months before t.
- **Schedule.** Every January from 1980, all models are refit on an expanding window starting in February 1960, then forecast the twelve following origins.
- **Evaluation.** AUC, Brier score and Brier skill against the base rate; for each recession whose 18-month warning window is out of sample (1981, 1990, 2001, 2008, 2020), the first month the probability crossed 30% and 50%; false alarms when no recession is under way or starts within 18 months.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **FRED + French Loader** | Nine FRED series in one CSV and the Fama-French market return, schema-checked; a single missing release is carried forward, never interpolated | No look-ahead from data repair |
| **Release and Label Lags** | Macro features shifted one month; training targets end 12 months before each refit | Replicates what a forecaster knew at the time |
| **Four Models per Horizon** | Probit on the term spread (NY Fed style), probit on four financial features, L2 logit and LightGBM on all eight | Separates the value of the curve from the value of more data |
| **Event Scoring** | Lead time at 30% and 50% for every recession, missed recessions, false-alarm months and episodes, the 2022-2026 episode | Speaks the language of risk committees |
| **Sahm Rule Check** | First trigger of the real-time Sahm gap around each recession since 1970 | Shows the difference between a detector and a forecaster |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Models** | `statsmodels` (probit by maximum likelihood), `scikit-learn` (logistic regression, scaler, metrics), `lightgbm` |
| **Visualization** | `matplotlib` (300 DPI PNG), `plotly` (HTML dashboard) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (12 tests: missing-release fill, market return parsing, Sahm gap, one-month macro lag, h-month target, label-announcement lag, refit blocks, invariance to future labels, warning lead and episodes, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["FRED: rates, spreads, labour, output, housing, NBER"] --> C["8 indicators, macro lagged 1 month"]
    B["Fama-French market return"] --> C
    A --> D["USREC at t+3, t+6, t+12"]
    C --> E["Refit each January on labels known 12 months earlier"]
    D --> E
    E --> F["Probit term spread, probit financial, logit, LightGBM"]
    F --> G["AUC, Brier skill"]
    F --> H["Lead times, missed recessions, false alarms"]
    C --> I["Sahm rule trigger dates"]
    G --> J["300 DPI PNGs & Plotly dashboard"]
    H --> J
    I --> J

    style C fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style E fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style H fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
```

### No-Leakage Sequence

```mermaid
sequenceDiagram
    autonumber
    participant F as Features at end of month t
    participant N as NBER labels
    participant M as Models
    N->>M: Targets dated up to t - 12 (announced by then)
    Note over M: refit every January, expanding window from 1960
    F->>M: Rates and spreads of month t, macro data of month t-1
    M->>M: P(recession at t+h)
    N-->>M: Realized label, used only for scoring
```

---

## Data Dictionary & Release Lags

| Feature | Definition | Lag |
|---|---|---|
| `term_spread` | 10-year (`GS10`) minus 3-month (`TB3MS`) Treasury yield | none |
| `credit_spread` | Moody's BAA minus 10-year Treasury yield | none |
| `fed_funds_change_12m` | 12-month change in the effective fed funds rate | none |
| `stock_return_6m` | 6-month log return of the US market (Fama-French) | none |
| `sahm_gap` | 3-month average unemployment minus its lowest 3-month average of the prior 12 months | 1 month |
| `payroll_growth_6m` | 6-month log growth of nonfarm payrolls | 1 month |
| `industrial_growth_6m` | 6-month log growth of industrial production | 1 month |
| `housing_starts_change_12m` | 12-month log change of housing starts | 1 month |

Sample: 800 feature months (February 1960 to September 2026); the out-of-sample period has 562 origins and 6 recessions (1980, 1981-82, 1990-91, 2001, 2008-09, 2020).

---

## Models & Hyperparameters

| Model | Specification |
|---|---|
| Base rate | Share of recession months in the training window |
| Probit, term spread | P = Φ(a + b · spread), the New York Fed specification |
| Probit, financial | Term spread, credit spread, fed funds change, 6-month stock return |
| Logit, all features | L2 penalty C = 1 on standardized features |
| LightGBM, all features | 200 trees, learning rate 0.03, 7 leaves, min child 20, row and column subsampling 0.8 |

| Setting | Value |
|---|---|
| Label (NBER) delay | 12 months |
| Alarm thresholds | 30% and 50% |
| Warning window | 18 months before the recession start |
| Sahm trigger | gap ≥ 0.5 point |

---

## Mathematical Formulation

### 1. Probit (Estrella and Mishkin, 1998)

$$P(\text{USREC}_{t+h} = 1 \mid x_t) = \Phi(\alpha + \beta' x_t)$$

### 2. Training Set at Refit Origin $\tau$

$$\mathcal{T}_\tau = \{(x_s, y_{s+h}) : s + h \le \tau - 12\}$$

### 3. Brier Skill Score

$$\text{BSS} = 1 - \frac{\frac{1}{n}\sum (p_t - y_t)^2}{\frac{1}{n}\sum (\bar y_t - y_t)^2}$$

with $\bar y_t$ the base rate known at the time.

### 4. Sahm Gap

$$S_t = \bar u^{(3)}_t - \min_{1 \le k \le 12} \bar u^{(3)}_{t-k}, \qquad \text{trigger if } S_t \ge 0.5$$

---

## Results

Skill by horizon (out of sample):

| Model | AUC 3m | AUC 6m | AUC 12m | Brier skill 3m | Brier skill 6m | Brier skill 12m |
|---|---:|---:|---:|---:|---:|---:|
| Probit, term spread | 0.505 | 0.615 | **0.777** | -1.5% | -5.0% | **+4.2%** |
| Probit, financial | 0.873 | 0.757 | 0.696 | +12.6% | +4.6% | -3.7% |
| Logit, all features | 0.900 | 0.802 | 0.664 | +20.9% | **+8.3%** | -0.3% |
| LightGBM, all features | **0.922** | **0.852** | 0.721 | **+39.6%** | -3.4% | -3.6% |

Warning 12 months ahead: months before the recession start when the probability first passed 30% (and 50%):

| Recession | Probit, term spread | Probit, financial | Logit, all | LightGBM, all |
|---|---:|---:|---:|---:|
| Aug 1981 | 18 (18) | 18 (18) | 18 (18) | 17 (17) |
| Aug 1990 | missed (missed) | 17 (missed) | missed (missed) | 18 (16) |
| Apr 2001 | 8 (missed) | 12 (7) | 12 (7) | 12 (10) |
| Jan 2008 | 17 (missed) | 18 (missed) | missed (missed) | 18 (18) |
| Mar 2020 | 10 (missed) | 15 (missed) | 15 (missed) | 15 (15) |

False alarms 12 months ahead (no recession under way or within 18 months):

| Model | False-alarm months at 30% (episodes) | of which since 2022 | False-alarm months at 50% | Peak since 2022 |
|---|---:|---:|---:|---:|
| Probit, term spread | 25 (1) | 25 | 19 | 73% |
| Probit, financial | 31 (4) | 27 | 15 | 82% |
| Logit, all features | 25 (3) | 24 | 13 | 90% |
| LightGBM, all features | 52 (19) | 36 | 19 | 80% |

Sahm rule: first trigger 3, 8, 1, 4, 3, 3, 2 and 2 months after the start of the 1970, 1973, 1980, 1981, 1990, 2001, 2008 and 2020 recessions. It never fired before a recession began.

LightGBM feature gain: housing starts 19.8%, stock returns 18.8%, term spread 18.5%, fed funds change 12.4%, Sahm gap 10.4%.

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard** (probabilities at every horizon, AUC): [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/rcprb_recession_probability_study.ipynb`](notebooks/rcprb_recession_probability_study.ipynb)

<div align="center">
  <img src="images/rcprb_probability_timeline.png" alt="Probability timeline" width="95%"/>
  <br/>
  <sub>Figure 1: Twelve-month-ahead recession probabilities plotted at the month they target, NBER recessions in grey, and the term spread with inverted periods in red.</sub>
</div>
<br/>
<div align="center">
  <img src="images/rcprb_skill_by_horizon.png" alt="Skill by horizon" width="95%"/>
  <br/>
  <sub>Figure 2: AUC and Brier skill by horizon: rich models win at 3 months, the yield curve at 12.</sub>
</div>
<br/>
<div align="center">
  <img src="images/rcprb_warnings_false_alarms.png" alt="Warnings and false alarms" width="95%"/>
  <br/>
  <sub>Figure 3: Months of warning at the 30% threshold for each recession, and false-alarm months per model (diamonds: alarms since 2022).</sub>
</div>

---

## Quickstart & Reproduction

```powershell
# Install dependencies
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pip install -r requirements.txt

# Download the two public files into data/raw/
curl.exe -L -o data/raw/fred_macro.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC,GS10,TB3MS,FEDFUNDS,BAA,UNRATE,PAYEMS,INDPRO,HOUST"
curl.exe -L -o data/raw/ff_factors_monthly.zip "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"

.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

A full run takes about 40 seconds.

---

## Project Structure

```text
RCPRB/
├── artifacts/
│   ├── dashboard.html                    # Plotly HTML dashboard
│   └── results.json                      # Full metrics export
├── data/
│   └── raw/                              # FRED and Fama-French files (git-ignored)
├── images/
│   ├── rcprb_probability_timeline.png
│   ├── rcprb_skill_by_horizon.png
│   └── rcprb_warnings_false_alarms.png
├── notebooks/
│   └── rcprb_recession_probability_study.ipynb
├── src/
│   ├── core/
│   │   ├── rcprb_config.py               # Series, features, horizons, lags, thresholds
│   │   └── rcprb_contracts.py            # Typed domain contracts
│   ├── ingestion/
│   │   └── fred_macro_loader.py          # FRED and Fama-French readers, missing-release fill
│   ├── features/
│   │   └── recession_features.py         # Lagged indicators, Sahm gap, h-month targets
│   ├── modeling/
│   │   ├── pseudo_real_time.py           # Yearly refits on announced labels
│   │   └── recession_classifiers.py      # Probit, logit, LightGBM
│   ├── evaluation/
│   │   └── recession_evaluation.py       # Skill, lead times, false alarms, Sahm rule
│   └── visualization/
│       ├── rcprb_plotly_dashboard.py
│       └── rcprb_static_figures.py
├── tests/
│   ├── test_elmas_compliance.py
│   └── test_rcprb_features_and_models.py
├── ELMAS.md                              # ElmasCore development charter
├── main.py                               # Orchestrator
├── pytest.ini
├── requirements.txt
└── run.ps1                               # One-click runner
```

---

## Scientific Conclusion

1. **The right model depends on the horizon.** Three months ahead, models that read the labour market, output and stock prices see the downturn coming (LightGBM AUC 0.92, Brier skill +40%); the yield curve alone does no better than chance (AUC 0.50). Twelve months ahead, the order reverses: the term-spread probit ranks months best (AUC 0.78) and is the only model with clearly positive Brier skill.
2. **The yield curve ranks well but speaks softly.** Its 12-month probability never passed 50% before the 1990, 2001, 2008 and 2020 recessions (peaks 26% to 45%). At a 30% threshold it warned 8 to 18 months ahead of four of the five recessions, missing 1990.
3. **Its loudest signal was its only false alarm.** Since 1982, the term-spread probability peaked at 73% in 2023, after the deepest inversion in four decades, and no recession followed. All of its 25 false-alarm months at 30% belong to this one episode; every other model also raised the alarm.
4. **More features buy earlier warnings at the price of more false alarms.** LightGBM passed 30% 12 to 18 months before all five recessions, but also in 52 months with no recession ahead (19 separate episodes).
5. **The Sahm rule is a detector, not a forecaster.** It fired 1 to 8 months after the start of every recession since 1970 (3.3 months on average), and never before.

Limitations: current-vintage FRED data, so revisions to payrolls and industrial production are not replayed (ALFRED vintages would fix this); only six out-of-sample recessions, so lead-time comparisons rest on few events; the absence of a recession in 2023-2026 is taken from the NBER indicator as published in November 2026.

---

## Roadmap

- [x] Lagged indicators and NBER announcement lag
- [x] Probit, logit and LightGBM at three horizons
- [x] Event scoring: lead times, missed recessions, false alarms, Sahm rule
- [ ] Real-time data vintages from ALFRED
- [ ] Near-term forward spread (Engstrom and Sharpe) and excess bond premium
- [ ] Dynamic probit with the lagged recession state
- [ ] Mapping probabilities to IFRS 9 scenario weights

---

## FAQ

**Why lag the labels by 12 months?**  
The NBER announced the December 2007 peak in December 2008 and the June 2009 trough in September 2010. A model refit in 2009 could not have known that 2008 was a recession year. Without the lag, every model would look better around turning points.

**Why is a high AUC not enough?**  
AUC only says whether recession months get higher probabilities than other months. A risk committee acts on the level: a model that peaks at 40% before every recession ranks well but never crosses a 50% trigger.

**Why did the 2022-2024 inversion not lead to a recession?**  
The data cannot say. Candidate explanations include savings built up during the pandemic, fixed-rate mortgages that delayed the effect of rate hikes, and a term premium that pushed long yields down. The point here is that a model fitted on 1960-2021 had no way to know.

---

## Author

<div align="center">

**ElmasCore** &bull; *From Data to Systems*

[![GitHub](https://img.shields.io/badge/GitHub-elm--as-181717?style=for-the-badge&logo=github)](https://github.com/elm-as)

</div>
