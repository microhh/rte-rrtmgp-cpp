#! /bin/sh
ln -sf ../rrtmgp-data/rrtmgp-clouds-sw-bnd.nc cloud_coefficients_sw.nc
ln -sf ../rrtmgp-data/rrtmgp-clouds-lw-bnd.nc cloud_coefficients_lw.nc
ln -sf ../rrtmgp-data/rrtmgp-gas-sw-g112.nc coefficients_sw.nc
ln -sf ../rrtmgp-data/rrtmgp-gas-lw-g128.nc coefficients_lw.nc
ln -sf ../data/aerosol_optics_sw.nc
ln -sf ../data/aerosol_optics_lw.nc

echo "Don't forget to link the raytracer executables 'test_rte_rrtmgp_rt'"
