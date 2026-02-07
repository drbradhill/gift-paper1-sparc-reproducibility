import pandas as pd

def compute_btfr_table(galaxy_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["Galaxy","M_bary_Msun","M_star_Msun","M_gas_Msun","Vflat_kms","e_Vflat_kms","Q","Inc_deg","D_Mpc","e_D_Mpc"]
    return galaxy_df[cols].copy()
