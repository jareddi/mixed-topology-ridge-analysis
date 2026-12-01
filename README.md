# Type III magnetic bubbles

Analysis and visualization tools for experimental and simulated magnetic bubble domains. The repository contains magnetic induction data, domain annotations, ridge-analysis results, and notebooks used to explore the results and prepare figures.

## Recreate Figures 2, 3, and 4

The main figure workflow is in [`ridge_analysis.ipynb`](ridge_analysis.ipynb). Run the commands below from the repository root so the notebook's relative paths resolve correctly.

1. Obtain the simulation inputs from the [`data/` directory of domain-tracker](https://github.com/jareddi/domain-tracker/tree/main/data). Clone it alongside this repository and extract the chronology:

   ```bash
   git clone https://github.com/jareddi/domain-tracker.git ../domain-tracker
   unzip ../domain-tracker/data/chron_with_bl_orientations.h5.zip 'chron_with_bl_orientations.h5' -d ../domain-tracker/data
   ```

   The extracted HDF5 file is approximately 5.4 GB. The OVF frames are in `../domain-tracker/data/ovf_dir/dw_collapse_0K/`. The data files use Git LFS; install Git LFS and run `git lfs pull` in the domain-tracker checkout if the files are only LFS pointers.

   In the **Paths** cell near the beginning of `ridge_analysis.ipynb`, set the two simulation paths to:

   ```python
   h5_path = "../domain-tracker/data/chron_with_bl_orientations.h5"
   ovf_dir = Path("../domain-tracker/data/ovf_dir/dw_collapse_0K")
   ```

   Leave the other paths in that cell unchanged. Adjust these two paths if the repositories are not siblings. The notebook also uses the existing analysis files in `ridges/`, `simulation/`, and `simulation_best/`.

2. Open the notebook in a Python environment with Jupyter, NumPy, SciPy, Matplotlib, h5py, and scikit-image installed. For example:

   ```bash
   python -m pip install jupyter numpy scipy matplotlib h5py scikit-image
   jupyter notebook ridge_analysis.ipynb
   ```

   Select that environment as the notebook kernel. If representative simulation files must be regenerated, the simulation workflow also needs `ovf2io` and `ltempy`.

3. Run the setup and plotting cells in order, through the call to `ra.plot_experimental_simulation_histograms`. The three main plots are produced by:

   - Figure 2: `ra.plot_json_object_evolution_summary`
   - Figure 3: `ra.plot_magnetic_induction_type_comparison`
   - Figure 4: `ra.plot_experimental_simulation_histograms`

   The plots appear in the notebook. Existing figure images are available in [`output/`](output/); the plotting calls do not automatically overwrite them. Save the displayed plots from the notebook if image files are needed.

The later **Simulation** and **Experiment** sections contain exploratory cells, including paths specific to the original machine, and are not required for these figures. The setup cell that builds `simulation_best/` reuses existing representative NPZ files where available and can generate missing ones. Some older selections are ordered by file modification time, so changing those timestamps may change the selected examples.

## Repository guide

- [`ridge_analysis.py`](ridge_analysis.py) and [`simulation_ridge_analysis.py`](simulation_ridge_analysis.py): analysis, selection, and plotting utilities used by the main notebook.
- [`ridge_editor.ipynb`](ridge_editor.ipynb) and [`ridge_editor.py`](ridge_editor.py): ridge editing and analysis tools.
- [`annotator.ipynb`](annotator.ipynb) and [`annotator.py`](annotator.py): domain annotation tools.
- [`magind_analysis.ipynb`](magind_analysis.ipynb) and [`emd_viewer.ipynb`](emd_viewer.ipynb): magnetic induction analysis and microscopy data viewing.
- [`data/`](data/): experimental magnetic induction arrays, phase arrays, JSON annotations, and raw data. Simulation inputs are available in [domain-tracker](https://github.com/jareddi/domain-tracker/tree/main/data).
- [`ridges/`](ridges/), [`simulation/`](simulation/), and [`simulation_best/`](simulation_best/): saved experimental and simulated ridge-analysis results.
- [`output/`](output/): existing figure images.
