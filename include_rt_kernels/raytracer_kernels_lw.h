#ifndef RAYTRACER_KERNELS_LW_H
#define RAYTRACER_KERNELS_LW_H

#include "raytracer_functions.h"
#include "raytracer_definitions.h"

using Raytracer_definitions::Vector;
using Raytracer_definitions::Optics_scat;


#ifdef RTE_USE_SP
constexpr int rt_lw_kernel_block = 512;
constexpr int rt_lw_kernel_grid = 1024;
#else
constexpr int rt_lw_kernel_block = 256;
constexpr int rt_lw_kernel_grid = 256;
#endif

constexpr Float k_null_gas_min = Float(1.e-3);

// Host-side launcher for the templated ray_tracer_lw_kernel
void launch_ray_tracer_lw_kernel(
        const bool independent_column,
        const bool dz_constant,
        const dim3 grid,
        const dim3 block,
        const Int rng_offset,
        const Int photons_to_shoot,
        const double* __restrict__ alias_prob,
        const int* __restrict__ alias_idx,
        const int alias_n,
        const Int qrng_gpt_offset,
        const Float* __restrict__ k_null_grid,
        Float* __restrict__ tod_net_count,
        Float* __restrict__ surface_net_count,
        Float* __restrict__ atmos_count,
        const Float* __restrict__ k_ext,
        const Optics_scat* __restrict__ scat_asy,
        const Float* __restrict__ surface_emis,
        const Float* __restrict__ lev_source,
        const Float* __restrict__ sfc_source,
        const Float tod_source,
        const Vector<Float> grid_size,
        const Vector<Float> grid_d,
        const Vector<int> grid_cells,
        const Vector<int> kn_grid,
        const Float* __restrict__ z_lev,
        const Float* __restrict__ kn_z_lev,
        const int* __restrict__ z_lut,
        const int* __restrict__ kn_z_lut,
        const Float lut_dz,
        const int lut_size,
        curandDirectionVectors32_t* qrng_vectors,
        unsigned int* qrng_constants);
#endif
