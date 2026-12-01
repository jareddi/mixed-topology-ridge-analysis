import os
from pathlib import Path
import ovf2io as ovf
import cv2
import numpy as np
import matplotlib.pyplot as plt
import ltempy as lp
from emd_viewer import *
from scipy.stats import rice
from scipy.optimize import curve_fit
from ridge_detector import RidgeDetector

def residual_std(x, r, mu=None):
    x = np.asarray(x)
    r = np.asarray(r)

    w = r**2

    w_sum = np.sum(w)
    if w_sum == 0:
        return np.nan

    if mu is None:
        mu = np.sum(w * x) / w_sum
    var = np.sum(w * (x - mu)**2) / w_sum

    return mu, np.sqrt(var)

def fit_rice_to_peak(img, fit_region, sel=None, bins=100, plot=True):
    if isinstance(img, dict):
        data = np.sqrt(img['sitie'].Bx**2 + img['sitie'].By**2)
    else:
        data = img
    if sel:
        data = data[sel[0],sel[1]]
    data = np.asarray(data)
    data = data[np.isfinite(data)]

    # --- histogram ---
    counts, bin_edges = np.histogram(data, bins=bins, density=True)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # --- find peak (noise peak) ---
    idx_peak = np.argmax(counts)
    peak_x = centers[idx_peak]

    # --- fit region: ONLY left side of peak (clean noise) ---
    mask = centers <= fit_region*peak_x
    x_fit = centers[mask]
    y_fit = counts[mask]

    # --- Rice PDF with amplitude ---
    def rice_pdf(x, nu, scale, A):
        return A * rice.pdf(x, nu / scale, loc=0, scale=scale)

    # --- initial guesses ---
    nu0 = peak_x
    scale0 = peak_x / 2 if peak_x > 0 else np.std(data)
    A0 = np.max(counts)

    # --- fit ---
    popt, _ = curve_fit(
        rice_pdf,
        x_fit,
        y_fit,
        p0=[nu0, scale0, A0],
    )

    nu, scale, A = popt

    # --- evaluate full Rice fit ---
    rice_fit = rice_pdf(centers, nu, scale, A)

    # --- residual (your signal) ---
    residual = counts - rice_fit

    # --- plot ---
    if plot:
        plt.figure(figsize=(6, 4))
        plt.plot(centers, counts, label='Histogram', lw=2)
        plt.plot(centers, rice_fit, 'r--', label='Rice fit (noise)', lw=2)
        plt.plot(centers, residual, 'k-', label='Residual (signal)', lw=2)

        plt.axvline(peak_x, color='gray', ls=':', label='Peak (noise)')
        plt.axvspan(centers[0], fit_region*peak_x, color='gray', alpha=0.1, label='Fit region')

        plt.legend()
        plt.xlabel('|B|')
        plt.ylabel('Density')
        plt.title('Rice Fit to Noise Peak (Left-Side Fit)')
        plt.tight_layout()
        plt.show()

    return centers, counts, rice_fit, residual, (nu, scale, A)