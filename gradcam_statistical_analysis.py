import numpy as np
import pandas as pd

PATH = "outputs/gradcam_hard_cases/correct_vs_incorrect_spatial_analysis.csv"
df = pd.read_csv(PATH)

metrics = ["top20_share", "centre_share", "entropy"]
dates = sorted(df["date"].astype(str).unique())

rng = np.random.default_rng(42)
N_BOOT = 10000
N_PERM = 10000

print("Date-wise sample counts:")
print(pd.crosstab(df["date"], df["group"]))

def cohens_d(a, b):
    pooled = np.sqrt(
        ((len(a)-1)*np.var(a, ddof=1) +
         (len(b)-1)*np.var(b, ddof=1)) /
        (len(a)+len(b)-2)
    )
    return (b.mean() - a.mean()) / pooled if pooled > 0 else np.nan

for metric in metrics:
    strata = []

    for date in dates:
        part = df[df["date"].astype(str) == date]
        a = part.loc[part["group"] == "correct", metric].dropna().to_numpy()
        b = part.loc[part["group"] == "incorrect", metric].dropna().to_numpy()

        if len(a) != len(b) or len(a) == 0:
            raise ValueError(f"Unequal or missing samples for date {date}")

        strata.append((a, b))

    total = sum(len(a) for a, b in strata)
    observed = sum(
        len(a) * (b.mean() - a.mean())
        for a, b in strata
    ) / total

    boot_diffs = np.empty(N_BOOT)

    for i in range(N_BOOT):
        differences = []
        for a, b in strata:
            ar = rng.choice(a, size=len(a), replace=True)
            br = rng.choice(b, size=len(b), replace=True)
            differences.extend([len(a) * (br.mean() - ar.mean())])
        boot_diffs[i] = sum(differences) / total

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    perm_diffs = np.empty(N_PERM)

    for i in range(N_PERM):
        weighted_differences = []

        for a, b in strata:
            combined = np.concatenate([a, b])
            shuffled = rng.permutation(combined)
            n = len(a)

            diff = shuffled[n:].mean() - shuffled[:n].mean()
            weighted_differences.append(n * diff)

        perm_diffs[i] = sum(weighted_differences) / total

    p_value = (
        np.sum(np.abs(perm_diffs) >= abs(observed)) + 1
    ) / (N_PERM + 1)

    all_correct = np.concatenate([a for a, b in strata])
    all_incorrect = np.concatenate([b for a, b in strata])

    print(f"\n===== {metric} =====")
    print(f"Correct mean:       {all_correct.mean():.4f}")
    print(f"Incorrect mean:     {all_incorrect.mean():.4f}")
    print(f"Difference (I-C):   {observed:.4f}")
    print(f"Stratified 95% CI:  [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"Cohen's d:          {cohens_d(all_correct, all_incorrect):.4f}")
    print(f"Stratified p-value: {p_value:.4f}")

print("\nInterpretation is conditional on these four dates.")
print("This does not establish generalization to unseen dates.")
