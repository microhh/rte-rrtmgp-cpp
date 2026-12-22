#ifndef RAYTRACER_LW_RT_H
#define RAYTRACER_LW_RT_H

#include <memory>
#ifdef USECUDA
#include <curand_kernel.h>
#endif

#include "types.h"
#include "optical_props_rt.h"
#include "raytracer_definitions.h"

// Forward declarations.
template<typename, int> class Array_gpu;
class Optical_props_rt;
class Optical_props_arry_rt;

#ifdef USECUDA
class Raytracer_lw
{
    public:
        Raytracer_lw();
        ~Raytracer_lw();
        Raytracer_lw(const Raytracer_lw&) = delete;
        Raytracer_lw& operator=(const Raytracer_lw&) = delete;

        void trace_rays(
                const int igpt,
                const bool switch_independent_column,
                const Int lw_photon_count,
                const Raytracer_definitions::Vector<int> grid_cells,
                const Raytracer_definitions::Vector<Float> grid_d,
                const Raytracer_definitions::Vector<int> kn_grid,
                const Array_gpu<Float,1>& z_lev,
                const Array_gpu<Float,1>& kn_z_lev,
                const Array_gpu<int,1>& z_lut,
                const Array_gpu<int,1>& kn_z_lut,
                const Float lut_dz,
                const Float zsize,
                const Array_gpu<Float,2>& tau_total,
                const Array_gpu<Float,2>& ssa_total,
                const Array_gpu<Float,2>& tau_cloud,
                const Array_gpu<Float,2>& ssa_cloud,
                const Array_gpu<Float,2>& asy_cloud,
                const Array_gpu<Float,2>& tau_aeros,
                const Array_gpu<Float,2>& ssa_aeros,
                const Array_gpu<Float,2>& asy_aeros,
                const Array_gpu<Float,2>& lay_source,
                const Array_gpu<Float,2>& lev_source,
                const Array_gpu<Float,1>& sfc_source,
                const Array_gpu<Float,2>& emis_sfc,
                const Float tod_inc_flux,
                Array_gpu<Float,2>& flux_tod_dn,
                Array_gpu<Float,2>& flux_tod_up,
                Array_gpu<Float,2>& flux_sfc_dn,
                Array_gpu<Float,2>& flux_sfc_up,
                Array_gpu<Float,3>& flux_abs);

        void set_rng_seed(const Int seed);

    private:
        curandDirectionVectors32_t* qrng_vectors_gpu;
        unsigned int* qrng_constants_gpu;

        Int qrng_igpt = 0;
        Int rng_seed = 0;
};
#endif

#endif
