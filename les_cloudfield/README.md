# Example LES cloudfields
- small test case (test\_input.nc \& test.ini): example cloudfield from a 2560 x 2560 x 4000 m3 (dx=dy=dz=20m) large-eddy simulation based on the Rain In Cumulus over the Ocean (RICO) campaign (Van Zanten et al., 2011).
- large test case (test\_large\_input.nc \& test\_large.ini): example cloudfield from a 102400 x 102400 x 32250 m3 (dx=dy=200m, dz varying from 40m to 500m) large-eddy simulation based on the radiative-convective equilibrium model intercomparision project (RCEMIP; Wing et al., 2018)

Both input netcdf files and output netcdf files are stored on Zenodo: https://doi.org/10.5281/zenodo.18757088

How to run:

1. `Compile code (following the basic instructions) with -DUSECUDA`
2. `ln -s {BUILD_DIRECTORY}/{EXECUTABLE_NAME} rte3d` (link the executables)
3. `./make_links.sh`                                 (link the coefficients)
4. `download input output files from https://doi.org/10.5281/zenodo.18757088`
5. `run "./rte3d test" or "rte3d test_large"`
