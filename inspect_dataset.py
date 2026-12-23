import pandas as pd
from pathlib import Path

datasets = []

for path in Path("data/raw").glob("*_avg_formants.tsv"):
    df = pd.read_csv(path, sep="\t")
    language = path.name.replace("_avg_formants.tsv", "")
    df["language"] = language
    datasets.append(df)

    print(f"\n{'=' * 50}")
    print(language.upper())
    print(f"Speakers: {df['spkr'].nunique()}")
    print(f"Observations: {len(df)}")
    print(f"Total tokens: {df['V_count_spkr'].sum()}")

    summary = df.groupby("vowel").agg(
        speakers=("spkr", "nunique"),
        observations=("spkr", "size"),
        tokens=("V_count_spkr", "sum"),
        mean_f1=("mean_f1", "mean"),
        mean_f2=("mean_f2", "mean")
    )

    print(summary.round(2))

data = pd.concat(datasets, ignore_index=True)

inventories = [
    set(group["vowel"])
    for _, group in data.groupby("language")
]

print("\nShared vowels:", sorted(set.intersection(*inventories)))