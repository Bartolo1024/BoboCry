from infant_cry.splits.strategies import (
    RandomStratifiedSplit,
    InfantGroupSplit,
    DatasetHoldoutSplit,
    LeaveOneDatasetOutSplit,
    StratifiedGroupKFoldSplit,
    OfficialDatasetSplit,
)

SPLIT_STRATEGIES = {
    "random_stratified": RandomStratifiedSplit,
    "infant_group": InfantGroupSplit,
    "dataset_holdout": DatasetHoldoutSplit,
    "leave_one_dataset_out": LeaveOneDatasetOutSplit,
    "stratified_group_kfold": StratifiedGroupKFoldSplit,
    "official": OfficialDatasetSplit,
}


def create_strategy(name):
    if name not in SPLIT_STRATEGIES:
        raise ValueError(f"Unknown split strategy {name}")
    return SPLIT_STRATEGIES[name]()
