import numpy as np
import matplotlib.pyplot as plt

def plot_rar(accel_df, b_fix, out_path):
    plt.figure()
    plt.scatter(accel_df["log10_g_bar"], accel_df["log10_g_obs"], s=8, alpha=0.6)
    xline = np.linspace(accel_df["log10_g_bar"].min(), accel_df["log10_g_bar"].max(), 200)
    plt.plot(xline, 0.5*xline + b_fix, linewidth=2)
    plt.xlabel("log10 g_bar (m/s^2)")
    plt.ylabel("log10 g_obs (m/s^2)")
    plt.title("RAR: SPARC points with ODR fixed-slope fit")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_rar_residuals(x, y, b_fix, out_path):
    plt.figure()
    resid = y - (0.5*x + b_fix)
    plt.hist(resid, bins=40)
    plt.xlabel("Residual: log10 g_obs - (0.5 log10 g_bar + b)")
    plt.ylabel("Count (deep points)")
    plt.title("RAR deep-regime residuals (fixed slope)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_btfr(bt_df, c_fix, out_path):
    plt.figure()
    plt.scatter(bt_df["log10_Mbary"], bt_df["log10_Vflat"], s=18, alpha=0.7)
    xline = np.linspace(bt_df["log10_Mbary"].min(), bt_df["log10_Mbary"].max(), 200)
    plt.plot(xline, 0.25*xline + c_fix, linewidth=2)
    plt.xlabel("log10 M_bary (M_sun)")
    plt.ylabel("log10 V_flat (km/s)")
    plt.title("BTFR: ODR fixed-slope (1/4) fit")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
