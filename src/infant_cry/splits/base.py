from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import pandas as pd


@dataclass
class SplitFold:
    name: str
    partitions: dict[str, pd.DataFrame]
    excluded: pd.DataFrame
    risks: list[str] = field(default_factory=list)
    strict_infant: bool = False
    dataset_holdout: bool = False


class BaseSplitStrategy(ABC):
    @abstractmethod
    def split(self, manifest: pd.DataFrame, config: dict) -> list[SplitFold]: ...
