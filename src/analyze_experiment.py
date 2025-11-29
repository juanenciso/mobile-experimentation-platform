import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower


DATA_PATH = Path("data/experiments_simulated.csv")


def load_experiment(exp_id: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[df["experiment_id"] == exp_id].copy()
    if df.empty:
        raise ValueError(f"No rows found for experiment_id={exp_id}")
    return df


def check_randomization(df: pd.DataFrame):
    print("\n=== Randomization / Balance checks ===")
    # proporción tratamiento
    treat_rate = df["treatment"].mean()
    print(f"Treatment share: {treat_rate:.3f} (ideal ~0.5)")

    for col in ["country", "device", "segment"]:
        ct = pd.crosstab(df[col], df["treatment"], normalize="index")
        print(f"\nDistribution of {col} by treatment:")
        print(ct)


def ab_test_conversion(df: pd.DataFrame):
    print("\n=== A/B test on conversion (binary) ===")
    treated = df[df["treatment"] == 1]["conversion"]
    control = df[df["treatment"] == 0]["conversion"]

    conv_t = treated.mean()
    conv_c = control.mean()
    uplift = conv_t - conv_c

    # test de proporciones approx con t-test sobre variable binaria
    t_stat, p_val = stats.ttest_ind(treated, control, equal_var=False)

    print(f"Control conversion: {conv_c:.4f}")
    print(f"Treatment conversion: {conv_t:.4f}")
    print(f"Uplift absolute: {uplift:.4f}")
    print(f"T-statistic: {t_stat:.3f}, p-value: {p_val:.4g}")

    return conv_c, conv_t, uplift, p_val


def ab_test_revenue(df: pd.DataFrame):
    print("\n=== A/B test on revenue (continuous, usually skewed) ===")
    treated = df[df["treatment"] == 1]["revenue"]
    control = df[df["treatment"] == 0]["revenue"]

    rev_t = treated.mean()
    rev_c = control.mean()
    diff = rev_t - rev_c

    # Usamos t-test Welch, aware de que revenue es skewed (en un proyecto real usaríamos bootstrap)
    t_stat, p_val = stats.ttest_ind(treated, control, equal_var=False)

    print(f"Control revenue mean: {rev_c:.4f}")
    print(f"Treatment revenue mean: {rev_t:.4f}")
    print(f"Diff (uplift): {diff:.4f}")
    print(f"T-statistic: {t_stat:.3f}, p-value: {p_val:.4g}")

    return rev_c, rev_t, diff, p_val


def segment_uplift(df: pd.DataFrame, by: str = "segment"):
    print(f"\n=== Uplift by {by} ===")
    rows = []
    for val, g in df.groupby(by):
        treated = g[g["treatment"] == 1]["conversion"]
        control = g[g["treatment"] == 0]["conversion"]
        if len(treated) < 20 or len(control) < 20:
            continue
        uplift = treated.mean() - control.mean()
        rows.append({
            by: val,
            "n_treat": len(treated),
            "n_control": len(control),
            "conv_treat": treated.mean(),
            "conv_control": control.mean(),
            "uplift": uplift,
        })
    if not rows:
        print("Not enough data for segment-level uplift.")
        return
    seg_df = pd.DataFrame(rows).sort_values("uplift", ascending=False)
    print(seg_df.to_string(index=False))


def power_analysis_simple(conv_control: float, uplift: float, n_per_group: int, alpha: float = 0.05):
    """
    Estimación simplificada de potencia de un test para conversión binaria.
    """
    print("\n=== Power analysis (simplified) ===")
    effect = uplift
    std_pooled = np.sqrt(conv_control * (1 - conv_control))
    # Cohen's d approx
    d = effect / std_pooled if std_pooled > 0 else 0.0

    power_calc = TTestIndPower()
    power = power_calc.power(effect_size=d, nobs1=n_per_group, alpha=alpha, ratio=1.0, alternative='two-sided')

    print(f"Approx. Cohen's d: {d:.3f}")
    print(f"Sample size per group: {n_per_group}")
    print(f"Alpha: {alpha}")
    print(f"Estimated power: {power:.3f}")

    # También podemos calcular tamaño de muestra necesario para potencia objetivo (ej. 0.8)
    target_power = 0.8
    if d > 0:
        n_required = power_calc.solve_power(effect_size=d, power=target_power, alpha=alpha, ratio=1.0)
        print(f"Required n per group for power={target_power:.2f}: {np.ceil(n_required):.0f}")
    else:
        print("Effect size is zero or invalid; cannot compute required sample size.")


def main(exp_id: int):
    print(f"=== Experimentation Platform – Analysis for experiment_id={exp_id} ===")

    df = load_experiment(exp_id)
    print(f"Rows: {len(df)} | Users: {df['user_id'].nunique()}")
    print(df.head())

    check_randomization(df)
    conv_c, conv_t, uplift_conv, p_conv = ab_test_conversion(df)
    rev_c, rev_t, diff_rev, p_rev = ab_test_revenue(df)

    segment_uplift(df, by="segment")
    segment_uplift(df, by="country")

    # power analysis usando conversión
    n_per_group = min((df["treatment"] == 1).sum(), (df["treatment"] == 0).sum())
    power_analysis_simple(conv_control=conv_c, uplift=uplift_conv, n_per_group=n_per_group)

    print("\n=== Summary ===")
    print(f"Conversion uplift: {uplift_conv:.4f} (p={p_conv:.4g})")
    print(f"Revenue diff: {diff_rev:.4f} (p={p_rev:.4g})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a simulated A/B experiment.")
    parser.add_argument("--experiment-id", type=int, default=1, help="experiment_id to analyze")
    args = parser.parse_args()
    main(args.experiment_id)

