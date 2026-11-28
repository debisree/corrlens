"""Generate a deliberately messy mixed-type dataset with known relationships."""

import numpy as np
import pandas as pd


def make(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(40, 12, n).clip(18, 80).round()
    region = rng.choice(["North", "South", "East", "West"], n, p=[.3, .3, .2, .2])
    region_bonus = pd.Series(region).map({"North": 8000, "South": -4000, "East": 2000, "West": 0}).to_numpy()
    income = 20000 + 900 * age + region_bonus + rng.normal(0, 9000, n)
    spend = 0.25 * income + rng.lognormal(7, 0.8, n)              # skewed -> Spearman
    satisfaction = np.clip(np.round(3 + (spend - spend.mean()) / spend.std() + rng.normal(0, 1, n)), 1, 5)
    plan = np.where(income + rng.normal(0, 15000, n) > 60000, "Premium", "Basic")
    churned = np.where(rng.random(n) < np.where(satisfaction <= 2, 0.45, 0.12), "Yes", "No")
    zips = rng.choice(["02134", "10001", "60601", "94105", "73301"], n)
    store_zip = rng.choice([90210, 30301, 98101, 33101], n)        # integer-coded zip!
    df = pd.DataFrame({
        "customer_id": np.arange(100001, 100001 + n),               # integer ID
        "age": age.astype(int),
        "annual_income": [f"${v:,.0f}" for v in income],            # numbers stored as text
        "monthly_spend": spend.round(2),
        "discount_rate": [f"{v:.1f}%" for v in rng.uniform(0, 30, n)],  # % text, unrelated
        "satisfaction": satisfaction.astype(int),                   # 1-5 rating -> ordinal
        "region": region,
        "plan": plan,
        "churned": churned,                                         # yes/no
        "home_zip": zips,                                           # text zip with leading zero
        "store_zip": store_zip,
        "signup_date": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "notes": rng.choice(["Customer called about billing issue last week",
                             "Requested an upgrade to the premium plan soon",
                             "No contact since the initial onboarding call",
                             "Asked for a refund after the service outage"], n),
        "country": "US",                                            # constant
        "height_cm": rng.normal(170, 10, n).round(1),
    })
    df["height_in"] = (df["height_cm"] / 2.54).round(2)            # redundant with height_cm
    # sprinkle missing values
    for col in ["age", "monthly_spend", "region"]:
        df.loc[rng.random(n) < 0.03, col] = np.nan
    return df


if __name__ == "__main__":
    make().to_csv("messy_customers.csv", index=False)
    print("wrote messy_customers.csv")
