#include <curand_kernel.h>
#include <iostream>

#include "raytracer_kernels_lw.h"
#include "raytracer_definitions.h"
#include "alias_table.h"

namespace
{
    using namespace Raytracer_functions;

    constexpr Float w_thres = 0.5;

    struct Quasi_random_number_generator_2d
    {
        __device__ Quasi_random_number_generator_2d(
                curandDirectionVectors32_t* vectors, unsigned int* constants, unsigned int offset)
        {
            curand_init(vectors[0], constants[0], offset, &state_0);
            curand_init(vectors[1], constants[1], offset, &state_1);
        }

        __device__ double operator()()
        {
            if (use_first)
            {
                use_first = false;
                return curand_uniform_double(&state_0);
            }
            else
            {
                use_first = true;
                return curand_uniform_double(&state_1);
            }
        }

        bool use_first = true;
        curandStateScrambledSobol32_t state_0;
        curandStateScrambledSobol32_t state_1;
    };

    // Net exchange factor between emitting and absorbing cell with balance heuristic over both directions between emitting and absorbing cell for power-based sampling.
    // see e.g. De Lataillade et al. (2002); Veach & Guibas (1995).
    __device__
    inline Float net_exchange_factor(const Float emitter_planck, const Float absorber_planck)
    {
        return (emitter_planck - absorber_planck) / (emitter_planck + absorber_planck);
    }

    __device__
    inline void write_emission(
            Photon& photon,
            const int src_type,
            const Float total_emission_weight,
            Float* __restrict__ const tod_net_count,
            Float* __restrict__ const surface_net_count,
            Float* __restrict__ const atmos_count)
    {
        if (src_type == 0)
        {
            atomicAdd(&atmos_count[photon.starting_idx], Float(-1.)*total_emission_weight);
        }
        else if (src_type == 1)
        {
            atomicAdd(&surface_net_count[photon.starting_idx], Float(-1.)*total_emission_weight);
        }
        else // if (src_type == 2)
        {
            atomicAdd(&tod_net_count[photon.starting_idx], Float(-1.)*total_emission_weight);
        }
    }

    template<Bool dz_constant> __device__
    inline void reset_photon(
            Photon& photon,
            Int& photons_shot, const Int photons_to_shoot,
            const double* __restrict__ alias_prob,
            const int* __restrict__ alias_idx,
            const int alias_n,
            Random_number_generator<Float>& rng,
            Quasi_random_number_generator_2d& alias_qrng,
            const Vector<Float> grid_size,
            const Vector<Float> grid_d,
            const Vector<int> grid_cells,
            const Float* __restrict__ z_lev,
            const Float* __restrict__ lev_source,
            const Float* __restrict__ sfc_source,
            const Float* __restrict__ tod_source,
            Float* __restrict__ const tod_net_count,
            Float* __restrict__ const surface_net_count,
            Float* __restrict__ const atmos_count,
            Float& photon_weight,
            Float& total_emission_weight,
            Float& emitter_planck,
            int& src_type)
    {
        __syncwarp();

        ++photons_shot;

        if (photons_shot < photons_to_shoot)
        {
            Float mu, azi;

            const int idx = sample_alias_table(
                    alias_prob, alias_idx, alias_n,
                    alias_qrng(), alias_qrng());

            const int i = (idx%(grid_cells.x * grid_cells.y)) % grid_cells.x ;
            const int j = (idx%(grid_cells.x * grid_cells.y)) / grid_cells.x ;
            const int k =  idx / (grid_cells.x * grid_cells.y) ;

            const int ij = i + j * grid_cells.x;

            photon.position.x = (i + rng()) * grid_d.x;
            photon.position.y = (j + rng()) * grid_d.y;

            if (k == 0) // surface
            {
                src_type = 1;

                photon.position.z = Float(0.);

                mu = sqrt(rng());
                azi = Float(2.*M_PI)*rng();

                photon.starting_idx = ij;
                emitter_planck = sfc_source[ij];
            }
            else if (k == grid_cells.z+1) // top-of-domain
            {
                src_type = 2;
                photon.position.z = grid_size.z - Float_epsilon;

                mu = Float(-1.)*sqrt(rng());
                azi = Float(2.*M_PI)*rng();

                photon.starting_idx = ij;
                emitter_planck = tod_source[ij];

            }
            else
            {
                src_type = 0;

                const int n_col = grid_cells.x*grid_cells.y;

                const int km = k - 1;
                const int ijkm = ij + km*n_col;

                const Float src_bot = lev_source[ijkm];
                const Float src_top = lev_source[ijkm + n_col];
                const Float r = rng();
                const Float f_z = r * (src_bot + src_top) / (src_bot + sqrt(src_bot*src_bot + r*(src_top*src_top - src_bot*src_bot)));

                photon.position.z = z_lev[km] + f_z * (z_lev[km+1] - z_lev[km]);
                emitter_planck = src_bot + f_z * (src_top - src_bot);

                mu = rng()*Float(2.) - Float(1.);
                azi = Float(2.*M_PI)*rng();

                photon.starting_idx = ijkm;
            }

            const Float s = sqrt(Float(1.) - mu*mu + Float_epsilon);
            photon.direction.x = s*sin(azi);
            photon.direction.y = s*cos(azi);
            photon.direction.z = mu;

            photon_weight = Float(1.);
            total_emission_weight = Float(0.);

        }
    }

}


template<Bool independent_column, Bool dz_constant>
__global__ void ray_tracer_lw_kernel(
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
        const Float* __restrict__ tod_source,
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
        unsigned int* qrng_constants)
{
    const Vector<Float> kn_grid_d = grid_size / kn_grid;

    const int n = blockDim.x * blockIdx.x + threadIdx.x;


    Photon photon;

    // todo, different random seed per g-point
    Random_number_generator<Float> rng(n + rng_offset);
    Quasi_random_number_generator_2d alias_qrng(qrng_vectors, qrng_constants, n*photons_to_shoot + qrng_gpt_offset);

    const Float s_min = max(grid_size.z, max(grid_size.y, grid_size.x)) * Float_epsilon;

    const int n_col = grid_cells.x*grid_cells.y;

    // Set up the initial photons.
    Int photons_shot = Atomic_reduce_const;
    Float photon_weight;
    Float total_emission_weight;
    Float emitter_planck;
    int src_type;

    reset_photon<dz_constant>(
            photon, photons_shot, photons_to_shoot,
            alias_prob, alias_idx, alias_n, rng, alias_qrng,
            grid_size, grid_d, grid_cells, z_lev, lev_source, sfc_source, tod_source,
            tod_net_count, surface_net_count, atmos_count,
            photon_weight, total_emission_weight, emitter_planck, src_type);

    Float tau = Float(0.);
    Float d_max = Float(0.);
    Float k_ext_null;
    bool transition = false;
    int i_n,j_n, k_n;

    while (photons_shot < photons_to_shoot)
    {
        // if d_max is zero, find current grid and maximum distance
        if (d_max == Float(0.))
        {
            i_n = float_to_int(photon.position.x, kn_grid_d.x, kn_grid.x);
            j_n = float_to_int(photon.position.y, kn_grid_d.y, kn_grid.y);
            k_n = grid_z_index<dz_constant>(photon.position.z, kn_grid_d.z, kn_z_lev, kn_z_lut, lut_dz, lut_size, kn_grid.z);
            const Float sx = abs((photon.direction.x > 0) ? ((i_n+1) * kn_grid_d.x - photon.position.x)/photon.direction.x : (i_n*kn_grid_d.x - photon.position.x)/photon.direction.x);
            const Float sy = abs((photon.direction.y > 0) ? ((j_n+1) * kn_grid_d.y - photon.position.y)/photon.direction.y : (j_n*kn_grid_d.y - photon.position.y)/photon.direction.y);
            const Float sz = abs((photon.direction.z > 0) ? (grid_z_bound<dz_constant>(k_n+1, kn_grid_d.z, kn_z_lev) - photon.position.z)/photon.direction.z : (grid_z_bound<dz_constant>(k_n, kn_grid_d.z, kn_z_lev) - photon.position.z)/photon.direction.z);
            d_max = independent_column ? sz : min(sx, min(sy, sz));
            const int ijk_n = i_n + j_n*kn_grid.x + k_n*kn_grid.x*kn_grid.y;
            k_ext_null = k_null_grid[ijk_n];
        }

        if (!transition)
        {
            tau = sample_tau(rng());
        }
        transition = false;
        const Float dn = max(Float_epsilon, tau / k_ext_null);

        if (dn >= d_max)
        {
            if (!independent_column)
            {
                const Float dx = photon.direction.x * (s_min + d_max);
                const Float dy = photon.direction.y * (s_min + d_max);

                photon.position.x += dx;
                photon.position.y += dy;
            }

            const Float dz = photon.direction.z * (s_min + d_max);
            photon.position.z += dz;

            // surface hit
            if (photon.position.z < Float_epsilon)
            {
                photon.position.z = Float_epsilon;
                const int i = float_to_int(photon.position.x, grid_d.x, grid_cells.x);
                const int j = float_to_int(photon.position.y, grid_d.y, grid_cells.y);
                const int ij = i + j*grid_cells.x;
                d_max = Float(0.);

                #ifndef NDEBUG
                if (ij < 0 || ij >=grid_cells.x*grid_cells.y)
                {
                    printf("outofbounds 1 \n");
                }
                #endif

                const Float net_surface_exchange = surface_emis[ij] * photon_weight * net_exchange_factor(emitter_planck, sfc_source[ij]);

                write_photon_out(&surface_net_count[ij], net_surface_exchange);

                total_emission_weight += net_surface_exchange;

                photon_weight *= Float(1.) - surface_emis[ij];

                if (photon_weight < w_thres)
                {
                    if (rng() > photon_weight)
                    {
                        write_emission(photon, src_type, total_emission_weight, tod_net_count, surface_net_count, atmos_count);

                        reset_photon<dz_constant>(
                             photon, photons_shot, photons_to_shoot,
                             alias_prob, alias_idx, alias_n, rng, alias_qrng,
                             grid_size, grid_d, grid_cells, z_lev, lev_source, sfc_source, tod_source,
                             tod_net_count, surface_net_count, atmos_count,
                             photon_weight, total_emission_weight, emitter_planck, src_type);

                        // Cycle the while loop, this photon is done.
                        continue;
                    }
                    else
                    {
                        photon_weight = Float(1.0);
                    }

                }

                const Float mu_surface = sqrt(rng());
                const Float azimuth_surface = Float(2.*M_PI)*rng();
                const Float sin_theta = sqrt(Float(1.) - mu_surface*mu_surface + Float_epsilon);

                photon.direction.x = sin_theta*sin(azimuth_surface);
                photon.direction.y = sin_theta*cos(azimuth_surface);
                photon.direction.z = mu_surface;
            }

            // TOD exit
            else if (photon.position.z >= grid_size.z)
            {
                d_max = Float(0.);

                const int i = float_to_int(photon.position.x, grid_d.x, grid_cells.x);
                const int j = float_to_int(photon.position.y, grid_d.y, grid_cells.y);
                const int ij = i + j*grid_cells.x;

                #ifndef NDEBUG
                if (ij < 0 || ij >=grid_cells.x*grid_cells.y) printf("Out of bounds at TOD \n");
                #endif

                const Float net_tod_exchange = photon_weight * net_exchange_factor(emitter_planck, tod_source[ij]);
                total_emission_weight += net_tod_exchange;

                write_emission(photon, src_type, total_emission_weight, tod_net_count, surface_net_count, atmos_count);

                write_photon_out(&tod_net_count[ij], net_tod_exchange);

                reset_photon<dz_constant>(
                       photon,
                       photons_shot, photons_to_shoot,
                       alias_prob, alias_idx, alias_n, rng, alias_qrng,
                       grid_size, grid_d, grid_cells, z_lev, lev_source, sfc_source, tod_source,
                       tod_net_count, surface_net_count, atmos_count,
                       photon_weight, total_emission_weight, emitter_planck, src_type);

                // Cycle the while loop, this photon is done.
                continue;
            }
            // regular cell crossing: adjust tau and apply periodic BC
            else
            {
                photon.position.z += photon.direction.z>0 ? s_min : -s_min;
                if (!independent_column)
                {
                    photon.position.x += photon.direction.x>0 ? s_min : -s_min;
                    photon.position.y += photon.direction.y>0 ? s_min : -s_min;

                    // Cyclic boundary condition in x.
                    photon.position.x = fmod(photon.position.x, grid_size.x);
                    if (photon.position.x < Float(0.))
                        photon.position.x += grid_size.x;

                    // Cyclic boundary condition in y.
                    photon.position.y = fmod(photon.position.y, grid_size.y);
                    if (photon.position.y < Float(0.))
                        photon.position.y += grid_size.y;
                }
                tau -= d_max * k_ext_null;
                d_max = Float(0.);
                transition = true;
            }
        }
        else
        {
            Float dz = photon.direction.z * dn;
            photon.position.z = (dz > 0) ? min(photon.position.z + dz, grid_z_bound<dz_constant>(k_n+1, kn_grid_d.z, kn_z_lev) - s_min) : max(photon.position.z + dz, grid_z_bound<dz_constant>(k_n, kn_grid_d.z, kn_z_lev) + s_min);

            if (!independent_column)
            {
                Float dx = photon.direction.x * dn;
                Float dy = photon.direction.y * dn;

                photon.position.x = (dx > 0) ? min(photon.position.x + dx, (i_n+1) * kn_grid_d.x - s_min) : max(photon.position.x + dx, (i_n) * kn_grid_d.x + s_min);
                photon.position.y = (dy > 0) ? min(photon.position.y + dy, (j_n+1) * kn_grid_d.y - s_min) : max(photon.position.y + dy, (j_n) * kn_grid_d.y + s_min);
            }

            // Calculate the 3D index.
            const int i = float_to_int(photon.position.x, grid_d.x, grid_cells.x);
            const int j = float_to_int(photon.position.y, grid_d.y, grid_cells.y);
            const int k = grid_z_index<dz_constant>(photon.position.z, grid_d.z, z_lev, z_lut, lut_dz, lut_size, grid_cells.z);
            const int ijk = i + j*grid_cells.x + k*n_col;

            // Compute probability being absorbed and store weighted absorption probability
            const Float k_sca_tot = scat_asy[ijk].k_sca_gas + scat_asy[ijk].k_sca_cld + scat_asy[ijk].k_sca_aer;
            const Float k_abs = max(Float(0.), k_ext[ijk] - k_sca_tot);
            const Float f_abs = min(Float(1.), k_abs / k_ext_null);

            #ifndef NDEBUG
            if (ijk < 0 || ijk >= grid_cells.x*grid_cells.y*grid_cells.z) printf("Out of Bounds at Heating Rates %d %d %d %f %f %f  \n",i,j,k,photon.position.x,photon.position.y, photon.position.z);
            #endif

            const Float src_bot = lev_source[ijk];
            const Float src_top = lev_source[ijk + n_col];
            const Float f_z = (photon.position.z - z_lev[k]) / (z_lev[k+1] - z_lev[k]);
            const Float absorber_planck = src_bot + f_z * (src_top - src_bot);

            const Float net_abs_exchange = photon_weight * f_abs * net_exchange_factor(emitter_planck, absorber_planck);

            write_photon_out(&atmos_count[ijk], net_abs_exchange);

            total_emission_weight += net_abs_exchange;

            // Update weights (see Iwabuchi 2006: https://doi.org/10.1175/JAS3755.1)
            photon_weight *= Float(1.) - f_abs;
            if (photon_weight < w_thres)
                photon_weight = (rng() > photon_weight) ? Float(0.) : Float(1.);

            // only with nonzero weight continue ray tracing, else start new ray
            if (photon_weight > Float(0.))
            {
                // Null collision.
                if (rng()*(k_ext_null - k_abs) >= k_sca_tot)
                {
                    d_max -= dn;
                }
                // Scattering.
                else
                {
                    d_max = Float(0.);
                    // find scatter type: 0 = gas, 1 = cloud, 2 = aerosol
                    const Float scatter_rng = rng();
                    const int scatter_type = scatter_rng < (scat_asy[ijk].k_sca_aer/k_sca_tot) ? 2 :
                                             scatter_rng < ((scat_asy[ijk].k_sca_aer+scat_asy[ijk].k_sca_cld)/k_sca_tot) ? 1 : 0;
                    Float g;
                    switch (scatter_type)
                    {
                        case 0:
                            g = Float(0.);
                            break;
                        case 1:
                            g = min(Float(1.) - Float_epsilon, scat_asy[ijk].asy_cld);
                            break;
                        case 2:
                            g = min(Float(1.) - Float_epsilon, scat_asy[ijk].asy_aer);
                            break;
                    }

                    // 0 (gas): rayleigh, 1 (cloud): mie if mie_table_size>0 else HG, 2 (aerosols) HG
                    const Float cos_scat = scatter_type == 0 ? rayleigh(rng()) : henyey(g, rng());
                    const Float sin_scat = max(Float(0.), sqrt(Float(1.) - cos_scat*cos_scat + Float_epsilon));

                    Vector<Float> t1{Float(0.), Float(0.), Float(0.)};
                    if (fabs(photon.direction.x) < fabs(photon.direction.y))
                    {
                        if (fabs(photon.direction.x) < fabs(photon.direction.z))
                            t1.x = Float(1.);
                        else
                            t1.z = Float(1.);
                    }
                    else
                    {
                        if (fabs(photon.direction.y) < fabs(photon.direction.z))
                            t1.y = Float(1.);
                        else
                            t1.z = Float(1.);
                    }
                    t1 = normalize(t1 - photon.direction*dot(t1, photon.direction));
                    Vector<Float> t2 = cross(photon.direction, t1);

                    const Float phi = Float(2.*M_PI)*rng();

                    photon.direction = cos_scat*photon.direction
                            + sin_scat*(sin(phi)*t1 + cos(phi)*t2);
                }
            }
            else
            {
                d_max = Float(0.);
                write_emission(photon, src_type, total_emission_weight, tod_net_count, surface_net_count, atmos_count);

                reset_photon<dz_constant>(
                       photon,
                       photons_shot, photons_to_shoot,
                       alias_prob, alias_idx, alias_n, rng, alias_qrng,
                       grid_size, grid_d, grid_cells, z_lev, lev_source, sfc_source, tod_source,
                       tod_net_count, surface_net_count, atmos_count,
                       photon_weight, total_emission_weight, emitter_planck, src_type);

            }
        }
    }
}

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
        const Float* __restrict__ tod_source,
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
        unsigned int* qrng_constants)
{
    auto launch = [&](auto kernel)
    {
        kernel<<<grid, block>>>(
                rng_offset,
                photons_to_shoot,
                alias_prob,
                alias_idx,
                alias_n,
                qrng_gpt_offset,
                k_null_grid,
                tod_net_count,
                surface_net_count,
                atmos_count,
                k_ext, scat_asy,
                surface_emis,
                lev_source, sfc_source, tod_source,
                grid_size, grid_d, grid_cells, kn_grid,
                z_lev, kn_z_lev, z_lut, kn_z_lut,
                lut_dz, lut_size,
                qrng_vectors, qrng_constants);
    };

    if (independent_column)
        dz_constant ? launch(ray_tracer_lw_kernel<true, true>) : launch(ray_tracer_lw_kernel<true, false>);
    else
        dz_constant ? launch(ray_tracer_lw_kernel<false, true>) : launch(ray_tracer_lw_kernel<false, false>);
}
