#ifndef RAYTRACER_RT_H
#define RAYTRACER_RT_H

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
class Raytracer
{
    public:
        Raytracer();
        ~Raytracer();
        Raytracer(const Raytracer&) = delete;
        Raytracer& operator=(const Raytracer&) = delete;

        void trace_rays(
                const int qrng_gpt_offset,
                const bool switch_independent_column,
                const Int photons_per_pixel,
                const Raytracer_definitions::Vector<int> grid_cells,
                const Raytracer_definitions::Vector<Float> grid_d,
                const Raytracer_definitions::Vector<int> kn_grid,
                const Array_gpu<Float,1>& z_lev,
                const Array_gpu<Float,1>& kn_z_lev,
                const Array_gpu<int,1>& z_lut,
                const Array_gpu<int,1>& kn_z_lut,
                const Float lut_dz,
                const Float zsize,
                const Array_gpu<Float,2>& mie_cdf,
                const Array_gpu<Float,3>& mie_ang,
                const Array_gpu<Float,2>& tau_total,
                const Array_gpu<Float,2>& ssa_total,
                const Array_gpu<Float,2>& tau_cloud,
                const Array_gpu<Float,2>& ssa_cloud,
                const Array_gpu<Float,2>& asy_cloud,
                const Array_gpu<Float,2>& tau_aeros,
                const Array_gpu<Float,2>& ssa_aeros,
                const Array_gpu<Float,2>& asy_aeros,
                const Array_gpu<Float,2>& r_eff,
                const Array_gpu<Float,2>& surface_albedo,
                const Array_gpu<int,1>& surface_scattering_type,
                const Array_gpu<Float,1>& surface_sigma2,
                const Float zenith_angle,
                const Float azimuth_angle,
                const Float tod_inc_direct,
                const Float tod_inc_diffuse,
                Array_gpu<Float,2>& flux_tod_dn,
                Array_gpu<Float,2>& flux_tod_up,
                Array_gpu<Float,2>& flux_sfc_dir,
                Array_gpu<Float,2>& flux_sfc_dif,
                Array_gpu<Float,2>& flux_sfc_up,
                Array_gpu<Float,3>& flux_abs_dir,
                Array_gpu<Float,3>& flux_abs_dif);

        void set_rng_seed(const Int seed);

    private:
        curandDirectionVectors32_t* qrng_vectors_gpu;
        unsigned int* qrng_constants_gpu;

        Int rng_seed = 0;
};
#endif

#endif
