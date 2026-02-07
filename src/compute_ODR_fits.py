import math
import numpy as np
import pandas as pd
from scipy import odr

LN10 = math.log(10.0)
G_SI = 6.67430e-11
MSUN_SI = 1.98847e30

def fit_rar_odr(accel_df: pd.DataFrame, deep_cut_gbar_ms2: float, a0_seed_ms2: float, odr_maxit: int = 1000):
    deep = accel_df[accel_df["g_bar_ms2"] < deep_cut_gbar_ms2].copy()
    x = deep["log10_g_bar"].to_numpy()
    y = deep["log10_g_obs"].to_numpy()
    sx = deep["sigma_log10_g_bar"].to_numpy()
    sy = deep["sigma_log10_g_obs"].to_numpy()

    def f_free(B, x): return B[0]*x + B[1]
    out_free = odr.ODR(odr.RealData(x,y,sx=sx,sy=sy), odr.Model(f_free),
                       beta0=[0.5, 0.5*np.log10(a0_seed_ms2)], maxit=odr_maxit).run()

    def f_fix(B, x): return 0.5*x + B[0]
    out_fix = odr.ODR(odr.RealData(x,y,sx=sx,sy=sy), odr.Model(f_fix),
                      beta0=[0.5*np.log10(a0_seed_ms2)], maxit=odr_maxit).run()

    b_fix = float(out_fix.beta[0])
    b_fix_sd = float(out_fix.sd_beta[0])
    a0 = 10**(2*b_fix)
    a0_lo = 10**(2*(b_fix - 1.96*b_fix_sd))
    a0_hi = 10**(2*(b_fix + 1.96*b_fix_sd))

    summary = {
        "deep_cut_gbar_ms2": float(deep_cut_gbar_ms2),
        "N_deep_points": int(len(deep)),
        "ODR_free_slope_m": float(out_free.beta[0]),
        "ODR_free_slope_m_sd": float(out_free.sd_beta[0]),
        "ODR_free_intercept_b": float(out_free.beta[1]),
        "ODR_free_intercept_b_sd": float(out_free.sd_beta[1]),
        "ODR_fixed_slope_m": 0.5,
        "ODR_fixed_intercept_b": float(b_fix),
        "ODR_fixed_intercept_b_sd": float(b_fix_sd),
        "a0_from_RAR_fixed_ms2": float(a0),
        "a0_from_RAR_fixed_95CI_ms2": [float(a0_lo), float(a0_hi)],
    }
    return summary, deep

def fit_btfr_odr(bt_df: pd.DataFrame, sigma_logM: np.ndarray, sigma_logV: np.ndarray, odr_maxit: int = 1000):
    x = bt_df["log10_Mbary"].to_numpy()
    y = bt_df["log10_Vflat"].to_numpy()

    def f_free(B, x): return B[0]*x + B[1]
    out_free = odr.ODR(odr.RealData(x,y,sx=sigma_logM,sy=sigma_logV), odr.Model(f_free),
                       beta0=[0.25, -0.3], maxit=odr_maxit).run()

    def f_fix(B, x): return 0.25*x + B[0]
    out_fix = odr.ODR(odr.RealData(x,y,sx=sigma_logM,sy=sigma_logV), odr.Model(f_fix),
                      beta0=[-0.3], maxit=odr_maxit).run()

    c_fix = float(out_fix.beta[0])
    c_fix_sd = float(out_fix.sd_beta[0])

    log10_a0 = 4*c_fix + 12 - math.log10(G_SI) - math.log10(MSUN_SI)
    a0 = 10**(log10_a0)
    a0_lo = 10**(4*(c_fix - 1.96*c_fix_sd) + 12 - math.log10(G_SI) - math.log10(MSUN_SI))
    a0_hi = 10**(4*(c_fix + 1.96*c_fix_sd) + 12 - math.log10(G_SI) - math.log10(MSUN_SI))

    summary = {
        "N_galaxies": int(len(bt_df)),
        "ODR_free_slope_a": float(out_free.beta[0]),
        "ODR_free_slope_a_sd": float(out_free.sd_beta[0]),
        "ODR_free_intercept_c": float(out_free.beta[1]),
        "ODR_free_intercept_c_sd": float(out_free.sd_beta[1]),
        "ODR_fixed_slope_a": 0.25,
        "ODR_fixed_intercept_c": float(c_fix),
        "ODR_fixed_intercept_c_sd": float(c_fix_sd),
        "a0_from_BTFR_fixed_ms2": float(a0),
        "a0_from_BTFR_fixed_95CI_ms2": [float(a0_lo), float(a0_hi)],
        "ODR_fixed_intercept_c": float(c_fix)
    }
    return summary
