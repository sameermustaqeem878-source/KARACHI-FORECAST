import traceback
from pandas.core.indexes.base import Index
_orig = Index._validate_can_reindex
def _patched(self, indexer):
    try:
        return _orig(self, indexer)
    except ValueError:
        print("=== DUPLICATE LABELS FOUND ===")
        print("index values that repeat:", self[self.duplicated(keep=False)].unique()[:10].tolist())
        print("index length:", len(self))
        traceback.print_stack(limit=10)
        raise
Index._validate_can_reindex = _patched
from src import run_hourly
run_hourly.main()
