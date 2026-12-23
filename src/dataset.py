import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_dataset(data, test_size=0.2, seed=42):
    train_frames = []
    test_frames = []

    for language, group in data.groupby("language"):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=seed
        )

        train_idx, test_idx = next(
            splitter.split(group, groups=group["speaker"])
        )

        train_frames.append(group.iloc[train_idx])
        test_frames.append(group.iloc[test_idx])

    train = pd.concat(train_frames, ignore_index=True)
    test = pd.concat(test_frames, ignore_index=True)

    assert not (
        set(train["speaker"]) & set(test["speaker"])
    )

    return train, test