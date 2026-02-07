from pathlib import Path
import json, hashlib, math
import numpy as np
import pandas as pd

from load_sparc import load_mass_models, load_galaxy_table
from compute_accelerations import compute_accelerations
from compute_ODR_fits import fit_rar_odr, fit_btfr_odr
from plot_figures import plot_rar, plot_rar_residuals, plot_btfr

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    root = Path(__file__).resolve().parents[1]
    raw = root/'data/raw'
    out = root/'data/derived'
    figs = root/'figures'

    cfg = json.loads((root/'fit_config.json').read_text())

    mm = load_mass_models(raw/'SPARC_mass_models_csv.txt')
    gal = load_galaxy_table(out/'SPARC_galaxies_with_masses_csv.txt')

    accel = compute_accelerations(mm, ml_disk=cfg["ml_disk"], ml_bulge=cfg["ml_bulge"])

    # Attach log-error columns
    LN10 = math.log(10.0)
    rel_sig_vobs = (mm["e_Vobs"].to_numpy() / np.maximum(mm["Vobs"].to_numpy(), 1e-9))
    sigma_log_gobs = (1.0/LN10) * (2.0*rel_sig_vobs)
    sigma_log_gobs = np.maximum(sigma_log_gobs, cfg["sigma_log_gobs_floor"])
    sigma_log_gbar = np.full_like(sigma_log_gobs, cfg["sigma_log_gbar_floor"], dtype=float)

    accel["sigma_log10_g_obs"] = sigma_log_gobs
    accel["sigma_log10_g_bar"] = sigma_log_gbar
    accel.to_csv(out/'accelerations_gobs_gbar.csv', index=False)

    # RAR ODR
    deep_cut = cfg["f_deep"] * cfg["a0_seed_ms2"]
    rar_summary, deep = fit_rar_odr(accel, deep_cut_gbar_ms2=deep_cut, a0_seed_ms2=cfg["a0_seed_ms2"], odr_maxit=cfg["odr_maxit"])
    (out/'RAR_ODR_fit_summary.json').write_text(json.dumps(rar_summary, indent=2))

    deep["a0_point_ms2"] = (deep["g_obs_ms2"]**2) / deep["g_bar_ms2"]
    per_gal = deep.groupby("Galaxy")["a0_point_ms2"].median().reset_index().rename(columns={"a0_point_ms2":"a0_local_ms2"})
    counts = deep.groupby("Galaxy")["a0_point_ms2"].size().reset_index().rename(columns={"a0_point_ms2":"N_deep_points"})
    per_gal = per_gal.merge(counts, on="Galaxy", how="left")
    per_gal.to_csv(out/'RAR_ODR_fit_results_per_galaxy.csv', index=False)

    # BTFR selection
    bt = gal.copy()
    sel = (bt["Q"] <= cfg["BTFR_selection"]["Q_max"]) & (bt["Inc_deg"] >= cfg["BTFR_selection"]["Inc_min_deg"])
    if cfg["BTFR_selection"]["require_Vflat_gt0"]:
        sel &= (bt["Vflat_kms"] > 0)
    bt = bt[sel].copy()
    bt["log10_Vflat"] = np.log10(bt["Vflat_kms"])
    bt["log10_Mbary"] = np.log10(bt["M_bary_Msun"])

    sigma_logV = (1.0/LN10) * (bt["e_Vflat_kms"].to_numpy() / np.maximum(bt["Vflat_kms"].to_numpy(), 1e-9))
    sigma_logV = np.maximum(sigma_logV, 0.01)
    sigma_logM = np.full_like(sigma_logV, cfg["sigma_log_Mbary_floor"], dtype=float)

    bt["sigma_log10_Vflat"] = sigma_logV
    bt["sigma_log10_Mbary"] = sigma_logM
    bt.to_csv(out/'BTFR_ODR_table_used.csv', index=False)

    bt_summary = fit_btfr_odr(bt, sigma_logM=sigma_logM, sigma_logV=sigma_logV, odr_maxit=cfg["odr_maxit"])
    bt_summary["selection"] = cfg["BTFR_selection"]
    (out/'BTFR_ODR_fit_summary.json').write_text(json.dumps(bt_summary, indent=2))

    # Figures
    b_fix = rar_summary["ODR_fixed_intercept_b"]
    plot_rar(accel, b_fix=b_fix, out_path=figs/'RAR_main.pdf')
    plot_rar_residuals(deep["log10_g_bar"].to_numpy(), deep["log10_g_obs"].to_numpy(), b_fix=b_fix, out_path=figs/'RAR_residuals.pdf')

    c_fix = bt_summary["ODR_fixed_intercept_c"]
    plot_btfr(bt, c_fix=c_fix, out_path=figs/'BTFR.pdf')

    # checksums for raw
    checksums = {p.name: sha256_file(p) for p in sorted(raw.glob('*'))}
    (root/'checksums.json').write_text(json.dumps(checksums, indent=2))

    print("OK: regenerated derived tables, ODR fits, figures, and checksums.json")

if __name__ == '__main__':
    main()
