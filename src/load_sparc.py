import pandas as pd
from pathlib import Path

def load_mass_models(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def load_galaxy_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
