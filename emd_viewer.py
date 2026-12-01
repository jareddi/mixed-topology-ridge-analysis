import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import ltempy as lp
import h5py as h5
import json
from matplotlib_scalebar.scalebar import ScaleBar

def get_structure(fname):
    with h5.File(fname, "r") as f:
        def print_tree(name, obj):
            print(name, type(obj))
        f.visititems(print_tree)

def get_metadata(fname):
    with h5.File(fname, "r") as f:
        text_group = f["/Data/Image"]
        key = list(text_group.keys())[0]
        metadata_bytes = f[f"/Data/Image/{key}/Metadata"][()]
        metadata_str = metadata_bytes.flatten().tobytes().decode("utf-8")
        metadata_dict, _ = json.JSONDecoder().raw_decode(metadata_str)
    return metadata_dict

def get_data(fname):
    with h5.File(fname, "r") as f:
        text_group = f["/Data/Image"]
        key = list(text_group.keys())[0]
        data = f[f"/Data/Image/{key}/Data"][()].squeeze()
    return data

def electron_wavelength(vAccel):
    """
    Electron wavelength in meters for accelerating voltage V_kV (kilovolts)
    """
    h = 6.62607015e-34      # Planck constant, J·s
    m0 = 9.10938356e-31     # electron mass, kg
    e = 1.602176634e-19     # elementary charge, C
    c = 2.99792458e8        # speed of light, m/s

    lam = h / np.sqrt(2 * m0 * e * vAccel * (1 + e * vAccel / (2 * m0 * c**2)))
    return lam

def pack_img(data, metadata):
    # Create and fill img dictionary
    img = {}
    img['data'] = data
    img['pixelSize'] = [float(metadata['BinaryResult']['PixelSize']['width']),
                        float(metadata['BinaryResult']['PixelSize']['height'])]
    img['pixelUnit'] = [metadata['BinaryResult']['PixelUnitX'],
                        metadata['BinaryResult']['PixelUnitY']]
    img['vAccel'] = int(metadata['Optics']['AccelerationVoltage'])
    img['wavelength'] = electron_wavelength(img['vAccel'])
    img['BeamConvergence'] = float(metadata['Optics']['BeamConvergence'])
    img['defocus'] = float(metadata['Optics']['Defocus'])
    img['obj'] = float(metadata['Optics']['ObjectiveLensIntensity'])
    img['alpha'] = np.rad2deg(float(metadata['Stage']['AlphaTilt']))
    img['beta'] = np.rad2deg(float(metadata['Stage']['BetaTilt']))
    print(f"Electron energy: {img['vAccel']/1000:.0f} keV")
    print(f"Illumination mode: {metadata['Optics']['IlluminationMode']}")
    print(f"Objective mode: {metadata['Optics']['ObjectiveLensMode']}")
    print(f"Convergence angle: {1e3*img['BeamConvergence']:.3f} mrad")
    print(f"Defocus: {10**6*img['defocus']:.3f} um")
    print(f"Objective lens strength: {img['obj']:.3f}")
    print(f"Image size: {img['data'].shape}")
    print(f"Image resolution: {img['pixelSize'][0]:.3f} {img['pixelUnit'][0]} x {img['pixelSize'][1]:.3f} {img['pixelUnit'][1]}")
    print(f"Sample tilt: alpha = {img['alpha']:.3f}, beta = {img['beta']:.3f}")
    return img

def get_img(fname):
    data = get_data(fname)
    metadata = get_metadata(fname)
    img = pack_img(data, metadata)
    return img

def clean_data(sitie, n_clip, blur, blur_bg, bg_method):
    """
    SITIEimage: SITIEimage object
    n_clip: how many std. dev. above average pixel count to clip down to
    blur: sigma for noise smoothing
    blur_bg: sigma for background removal
    bg_method: method for background removal (divide or subtract by blurred image)
    b_clip: how many std. dev. above average bmag to clip down to
    thickness: sample thickness for magnetic induction calculation
    """
    # bg subtract and clip outlier pixel counts
    blur = lp.gaussian_blur(lp.clip_data(sitie.data, n_clip), blur)
    bg = lp.gaussian_blur(lp.clip_data(sitie.data, n_clip), blur_bg)
    if bg_method == 'subtract':
        nobg = lp.shift_pos(np.real(blur-bg))
    else:
        nobg = lp.shift_pos(np.real(bg.mean()*blur/bg))
    
    return nobg

def process_img(fname, n_clip = 2, blur = 2, blur_bg = 50, bg_method = 'divide', b_clip = 2, thickness=80e-9):
    """
    fname: emd file path
    n_clip: how many std. dev. above average pixel count to clip down to
    blur: sigma for noise smoothing
    blur_bg: sigma for background removal
    bg_method: method for background removal (divide or subtract by blurred image)
    b_clip: how many std. dev. above average bmag to clip down to
    thickness: sample thickness for magnetic induction calculation
    """

    # generate SITIE object from emd file
    img = get_img(fname)
    sitie = lp.SITIEImage(img)

    # validate
    qmax = sitie.validate(divangle = img['BeamConvergence'], defocus = img['defocus'])
    fp = int(np.round(1/(img['pixelSize'][0]*qmax)))
    print(f'Highest valid spatial frequency: 1/{fp} px')

    sitie.data = clean_data(sitie, n_clip, blur, blur_bg, bg_method)

    # Perform SITIE    
    img['sitie'] = sitie.reconstruct(df=img['defocus'], thickness=thickness, wavelength=img['wavelength'])
    img['phase'] = img['sitie'].phase

    # Calculate mag. ind.
    bmag = np.sqrt(img['sitie'].Bx**2 + img['sitie'].By**2)
    img['bx'] = img['sitie'].Bx / bmag
    img['by'] = img['sitie'].By / bmag
    img['bmag'] = lp.clip_data(bmag, b_clip)
    img['bx'] = img['bx'] * img['bmag']
    img['by'] = img['by'] * img['bmag']

    return img
