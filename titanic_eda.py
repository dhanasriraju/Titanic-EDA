from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = sns.load_dataset("titanic")
print("\n--- First rows ---\n", df.head())
print("\n--- Dataset info ---")
df.info()
print("\n--- Descriptive statistics ---\n", df.describe(include="all").T)
print("\n--- Missing values ---\n", df.isna().sum().sort_values(ascending=False))
print("\n--- Exact duplicate rows ---\n", df.duplicated().sum())

clean = df.drop_duplicates().copy()
clean["age"] = clean["age"].fillna(clean.groupby(["pclass", "sex"])["age"].transform("median"))
if clean["embarked"].isna().any():
    clean["embarked"] = clean["embarked"].fillna(clean["embarked"].mode().iloc[0])
clean["fare"] = clean["fare"].fillna(clean["fare"].median())
if isinstance(clean["deck"].dtype, pd.CategoricalDtype):
    clean["deck"] = clean["deck"].cat.add_categories(["Unknown"]).fillna("Unknown")
else:
    clean["deck"] = clean["deck"].fillna("Unknown")

by_sex = clean.groupby("sex", observed=False)["survived"].agg(passengers="count", survival_rate="mean").reset_index()
by_class = clean.groupby("pclass", observed=False)["survived"].agg(passengers="count", survival_rate="mean").reset_index()
by_port = clean.groupby("embarked", observed=False)["survived"].agg(passengers="count", survival_rate="mean").reset_index()
age_summary = clean.groupby("survived", observed=False)["age"].agg(["count", "mean", "median", "min", "max"]).reset_index()

clean.to_csv(OUT / "titanic_cleaned.csv", index=False)
by_sex.to_csv(OUT / "survival_by_sex.csv", index=False)
by_class.to_csv(OUT / "survival_by_class.csv", index=False)
by_port.to_csv(OUT / "survival_by_port.csv", index=False)
age_summary.to_csv(OUT / "age_summary_by_survival.csv", index=False)

sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))
sns.barplot(data=by_class, x="pclass", y="survival_rate")
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger class (1 = first, 3 = third)")
plt.ylabel("Survival rate")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(OUT / "survival_by_class.png", dpi=160)
plt.close()

plt.figure(figsize=(8, 5))
sns.countplot(data=clean, x="sex", hue="survived")
plt.title("Passenger Count by Sex and Survival")
plt.xlabel("Sex")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(OUT / "survival_by_sex.png", dpi=160)
plt.close()

female = clean.loc[clean["sex"] == "female", "survived"].mean()
male = clean.loc[clean["sex"] == "male", "survived"].mean()
report = f"""# Findings

- Dataset rows: {len(df)}
- Exact duplicate rows: {int(df.duplicated().sum())}
- Rows after duplicate removal: {len(clean)}
- Female survival rate: {female:.1%}
- Male survival rate: {male:.1%}

Survival rates differ across passenger groups. This is descriptive analysis and does not establish causation.
"""
(OUT / "eda_findings.md").write_text(report, encoding="utf-8")
print(report)
print("Saved outputs to", OUT)
