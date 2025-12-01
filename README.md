# Mobile Experimentation Platform – A/B Testing & Causal Uplift Analysis

This project implements a **lightweight experimentation platform** for mobile products, focusing on:

- Proper **A/B test design** (randomization & balance checks)
- **Uplift estimation** on key metrics (conversion & revenue)
- **Segment-level impact analysis** (by user segment and country)
- Basic **power analysis & sample size calculation**

It is designed as a **portfolio-ready project** to demonstrate experimentation, statistics and causal thinking for Data Science roles.

---

## 🚀 What this project does

1. **Simulates realistic A/B experiments** with:
   - Multiple experiments (`experiment_id`)
   - User-level covariates: `country`, `device`, `segment`
   - Binary outcome: `conversion`
   - Continuous outcome: `revenue`
   - **Heterogeneous treatment effects** by user segment and country

2. **Analyzes a selected experiment**, including:
   - Randomization / balance checks
   - A/B test on conversion
   - A/B test on revenue
   - Uplift by segment (e.g. low / mid / high value users)
   - Uplift by country (e.g. AT / DE / ES / IT)
   - Approximate **power analysis** and required sample size

The goal is to mimic how a real experimentation platform would support **decision-making**:
> “Should we ship this variant? For which segments? With what confidence?”

---

## 🧰 Tech stack

- **Python**
- **NumPy**, **pandas**
- **SciPy**, **statsmodels** (statistical tests & power analysis)
- **scikit-learn** (can be extended for causal ML / uplift models)
- **Plotly** (optional for future visualizations)
  
---

## 📁 Project structure

```text
mobile-experimentation-platform/
├── .venv/                  # Local virtual environment (ignored by git)
├── data/
│   └── experiments_simulated.csv   # Synthetic experiments data
├── notebooks/              # Optional notebooks for exploration
├── src/
│   ├── generate_experiments.py     # Synthetic A/B experiments generator
│   └── analyze_experiment.py       # Core analysis script
├── requirements.txt
└── README.md
```
---

## ⚙️ Setup & Installation

From the project root:

# 1. Create and activate virtual environment
```
python3 -m venv .venv
source .venv/bin/activate   # macOS / Linux
```

# 2. Install dependencies
```
pip install --upgrade pip
pip install -r requirements.txt
```

🧪 1. Generate synthetic experiments

This script simulates 5 experiments with 5,000 users each, randomized 50/50 into control and treatment.

```
python src/generate_experiments.py
```
```
The dataset includes:

experiment_id

user_id

country (AT, DE, ES, IT)

device (ios, android)

segment (low, mid, high)

treatment (0 = control, 1 = treatment)

conversion (0/1)

revenue (continuous, only if conversion = 1)

p_conv_true (true underlying conversion probability)

start_date, end_date

Treatment effects are heterogeneous:

Higher uplift for high-value users

Different uplift per country
```
## 📊 2. Analyze an experiment
```
Run: python src/analyze_experiment.py --experiment-id 1
```
The script will:
```
Load the selected experiment from data/experiments_simulated.csv.
```
```
Run randomization checks:

Treatment share ≈ 50%

Distribution of country, device, segment by treatment

Perform A/B testing:

Conversion uplift (absolute difference + p-value)

Revenue uplift (difference in mean spend + p-value)

Compute uplift by segment and country:

Who benefits the most from the new variant?

Run a simplified power analysis:

Effect size (Cohen’s d)

Power given current sample size

Required sample size per group to achieve 80% power
```
Example output (summary):
```
 === Summary ===
Conversion uplift: 0.0204 (p=0.0099)
Revenue diff: 0.1356 (p=0.00036)

And uplift by segment:

=== Uplift by segment ===
segment  n_treat  n_control  conv_treat  conv_control    uplift
   high      ...        ...     0.1457       0.0913    0.0544
    mid      ...        ...     0.1037       0.0789    0.0247
    low      ...        ...     0.0622       0.0653   -0.0031
```

This shows that the treatment works especially well for high-value users, which is exactly the kind of insight product teams care about.

## 📐 3. Power analysis & sample size

The script also performs a simplified power analysis based on the observed uplift in conversion:

Computes an approximate effect size (Cohen’s d)

Estimates the power of the current experiment

Computes required sample size per group for target power (e.g. 80%)

Example:
```
=== Power analysis (simplified) ===
Approx. Cohen's d: 0.077
Sample size per group: 2425
Alpha: 0.05
Estimated power: 0.766
Required n per group for power=0.80: 2637
```
This is useful to answer:

**“Is this experiment underpowered?”**
“How many users do we actually need to detect this uplift reliably?”

---
## 🧠 How this can be extended

Possible extensions to grow this into an even more advanced portfolio project:

Add Bayesian A/B testing (e.g. posterior distributions of uplift)

Integrate uplift models / causal ML (CATE estimation, e.g. with causal forests)

Build a small Streamlit dashboard to:

Select experiment_id

Visualize uplift by segment / country

Display power & sample size recommendations

Add multiple testing correction (FDR control) when running many experiments

Simulate and detect underpowered / invalid experiments automatically

---

## 🙋‍♂️ Author

Juan Sebastián Enciso García
Data Scientist | Machine Learning | Reinforcement Learning
