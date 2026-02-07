import math
import numpy as np
import pandas as pd

KPC_TO_M = 3.0856775814913673e19
KMS_TO_MS = 1000.0

def accel_from_v_r(v_kms: np.ndarray, r_kpc: np.ndarray) -> np.ndarray:
    v = v_kms * KMS_TO_MS
    r = r_kpc * KPC_TO_M
    return (v*v)/r

def compute_accelerations(mass_models: pd.DataFrame, ml_disk: float = 0.5, ml_bulge: float = 0.5) -> pd.DataFrame:
    df = mass_models.copy()
    df["Galaxy"] = df["ID"]
    df["r_kpc"] = df["R"]
    df["V_obs_kms"] = df["Vobs"]
    df["e_V_obs_kms"] = df["e_Vobs"]
    df["V_gas_kms"] = df["Vgas"]
    df["V_disk_kms"] = df["Vdisk"] * math.sqrt(ml_disk)
    df["V_bul_kms"] = df["Vbul"] * math.sqrt(ml_bulge)

    df["g_obs_ms2"] = accel_from_v_r(df["V_obs_kms"].to_numpy(), df["r_kpc"].to_numpy())
    vbar2 = (df["V_gas_kms"]**2 + df["V_disk_kms"]**2 + df["V_bul_kms"]**2).to_numpy()
    df["g_bar_ms2"] = accel_from_v_r(np.sqrt(vbar2), df["r_kpc"].to_numpy())
    df["log10_g_obs"] = np.log10(df["g_obs_ms2"])
    df["log10_g_bar"] = np.log10(df["g_bar_ms2"])

    keep = ["Galaxy","r_kpc","V_obs_kms","e_V_obs_kms","V_gas_kms","V_disk_kms","V_bul_kms",
            "g_obs_ms2","g_bar_ms2","log10_g_obs","log10_g_bar"]
    return df[keep]
