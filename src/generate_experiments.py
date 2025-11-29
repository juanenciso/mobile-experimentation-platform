import numpy as np
import pandas as pd
from pathlib import Path

# ==========================
# CONFIG
# ==========================
N_EXPERIMENTS = 5
USERS_PER_EXPERIMENT = 5000
RANDOM_SEED = 42

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

np.random.seed(RANDOM_SEED)


def simulate_single_experiment(exp_id: int, n_users: int) -> pd.DataFrame:
    """
    Simula un experimento A/B con:
      - randomización 50/50
      - covariables: country, device, segment
      - outcome binario (conversion) + revenue
      - efecto de tratamiento heterogéneo por segmento y país
    """
    user_id = np.arange(1, n_users + 1)

    countries = np.random.choice(["AT", "DE", "ES", "IT"], size=n_users, p=[0.3, 0.3, 0.2, 0.2])
    devices = np.random.choice(["ios", "android"], size=n_users, p=[0.5, 0.5])
    segments = np.random.choice(["low", "mid", "high"], size=n_users, p=[0.4, 0.4, 0.2])

    # randomización simple 50/50
    treatment = np.random.binomial(1, 0.5, size=n_users)

    # baseline conversion prob según segmento y país
    base_conv = np.full(n_users, 0.05)

    base_conv += np.where(segments == "mid", 0.02, 0.0)
    base_conv += np.where(segments == "high", 0.05, 0.0)

    base_conv += np.where(countries == "DE", 0.01, 0.0)
    base_conv += np.where(countries == "ES", -0.005, 0.0)
    base_conv += np.where(countries == "IT", -0.01, 0.0)

    # tratamiento heterogéneo
    te = np.zeros(n_users)

    te += np.where(segments == "low", 0.005, 0.0)
    te += np.where(segments == "mid", 0.015, 0.0)
    te += np.where(segments == "high", 0.03, 0.0)

    te += np.where(countries == "AT", 0.01, 0.0)
    te += np.where(countries == "DE", 0.005, 0.0)

    # probabilidad final de conversión
    p_conv = base_conv + treatment * te
    p_conv = np.clip(p_conv, 0.001, 0.9)

    conversion = np.random.binomial(1, p_conv)

    # revenue ~ gamma con media más alta para high segment y para tratados
    base_revenue = 2.0 + np.where(segments == "mid", 1.0, 0.0) + np.where(segments == "high", 3.0, 0.0)
    base_revenue *= (1.0 + 0.2 * treatment)
    # revenue solo si convierte
    revenue = np.where(conversion == 1, np.random.gamma(shape=2.0, scale=base_revenue / 2.0), 0.0)

    # duración experimento (simulada)
    start_day = f"2025-01-{exp_id:02d}"
    end_day = f"2025-01-{exp_id+7:02d}"

    df = pd.DataFrame({
        "experiment_id": exp_id,
        "user_id": user_id,
        "country": countries,
        "device": devices,
        "segment": segments,
        "treatment": treatment,
        "conversion": conversion,
        "revenue": revenue,
        "p_conv_true": p_conv,
        "start_date": start_day,
        "end_date": end_day,
    })

    return df


def main():
    all_exps = []
    for exp_id in range(1, N_EXPERIMENTS + 1):
        print(f"Simulating experiment {exp_id}/{N_EXPERIMENTS}...")
        df_exp = simulate_single_experiment(exp_id, USERS_PER_EXPERIMENT)
        all_exps.append(df_exp)

    full_df = pd.concat(all_exps, ignore_index=True)
    out_path = OUTPUT_DIR / "experiments_simulated.csv"
    full_df.to_csv(out_path, index=False)
    print(f"✅ Saved {len(full_df)} rows to {out_path}")


if __name__ == "__main__":
    main()

