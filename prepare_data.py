from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUTPUT = Path("data/processed/formants.csv")

LANGUAGES = ["italian", "greek", "indonesian"]
VOWELS = ["i", "o", "u"]


def prepare_data():
    frames = []

    for language in LANGUAGES:
        path = RAW_DIR / f"{language}_avg_formants.tsv"
        df = pd.read_csv(path, sep="\t")

        df = df.rename(columns={
            "spkr": "speaker",
            "mean_f1": "f1",
            "mean_f2": "f2",
            "V_count_spkr": "count"
        })

        df["language"] = language
        df["speaker"] = (
            language + "_" + df["speaker"].astype(str)
        )

        df = df[df["vowel"].isin(VOWELS)]
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    data = data.dropna(subset=[
        "speaker", "vowel", "f1", "f2", "count"
    ])

    data = data[
        (data["f1"] > 0)
        & (data["f2"] > data["f1"])
        & (data["count"] > 0)
    ]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False)

    print(data.groupby(["language", "vowel"]).size())
    print(f"Saved {len(data)} observations to {OUTPUT}")

    return data


if __name__ == "__main__":
    prepare_data()