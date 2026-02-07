import numpy as np
import pandas as pd

def compute_rar_fit(accel_df: pd.DataFrame, deep_cut_gbar_ms2: float = 1e-11) -> pd.DataFrame:
    df = accel_df.copy()
    deep = df[df["g_bar_ms2"] < deep_cut_gbar_ms2].copy()
    deep["a0_point_ms2"] = (deep["g_obs_ms2"]**2) / deep["g_bar_ms2"]
    a0_global = float(np.median(deep["a0_point_ms2"]))

    out = deep.groupby("Galaxy")["a0_point_ms2"].median().reset_index()
    out = out.rename(columns={"a0_point_ms2":"a0_local_ms2"})
    out["N_deep_points"] = deep.groupby("Galaxy")["a0_point_ms2"].size().values
    out["a0_global_ms2"] = a0_global
    out["deep_cut_gbar_ms2"] = deep_cut_gbar_ms2
    return out
