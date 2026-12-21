#include <curand_kernel.h>
#include <limits>
#include <random>

#include "raytracer_lw.h"
#include "array.h"
#include "optical_props_rt.h"

#include "raytracer_definitions.h"
#include "raytracer_functions.h"
#include "raytracer_kernels_lw.h"
#include "alias_table.h"

#include "gas_optics_rrtmgp_kernels_cuda_rt.h"


namespace
{
    using namespace Raytracer_functions;

    template<typename T>
    T* allocate_gpu(const int length)
    {
        T* data_ptr = Tools_gpu::allocate_gpu<T>(length);
        return data_ptr;
    }


    template<typename T>
    void copy_to_gpu(T* gpu_data, const T* cpu_data, const int length)
    {
        cuda_safe_call(cudaMemcpy(gpu_data, cpu_data, length*sizeof(T), cudaMemcpyHostToDevice));
    }


    template<typename T>
    void copy_from_gpu(T* cpu_data, const T* gpu_data, const int length)
    {
        cuda_safe_call(cudaMemcpy(cpu_data, gpu_data, length*sizeof(T), cudaMemcpyDeviceToHost));
    }


    __global__
    void get_emitted_power(
            const Vector<int> grid_cells,
            const Float* __restrict__ tau_tot, const Float* __restrict__ ssa_tot,
            const Float* __restrict__ lev_source,
            const Float* __restrict__ sfc_source,
            const Float* __restrict__ emis_sfc, const Float* __restrict__ tod_source,
            Float* __restrict__ emitted_power)
    {
        const int ix = blockIdx.x*blockDim.x + threadIdx.x;
        const int iy = blockIdx.y*blockDim.y + threadIdx.y;
        const int iz = blockIdx.z*blockDim.z + threadIdx.z;

        if ( (ix < grid_cells.x) && (iy < grid_cells.y) && (iz < (grid_cells.z)) )
        {
            const int idx_3d_in = ix + iy*grid_cells.x + iz*grid_cells.x*grid_cells.y;
            const int idx_3d_out = idx_3d_in + grid_cells.x*grid_cells.y;

            const int n_col = grid_cells.x*grid_cells.y;
            const Float mean_source = Float(0.5) * (lev_source[idx_3d_in] + lev_source[idx_3d_in + n_col]);
            emitted_power[idx_3d_out] = Float(4. * M_PI) * tau_tot[idx_3d_in] * mean_source * (Float(1.) - ssa_tot[idx_3d_in]);

            if (iz == 0)
            {
                const int idx_2d = ix + iy*grid_cells.x;
                emitted_power[idx_2d] = M_PI * emis_sfc[idx_2d] * sfc_source[idx_2d];
            }
            if (iz == grid_cells.z-1)
            {
                const int idx_2d = ix + iy*grid_cells.x + (iz+2)*grid_cells.x*grid_cells.y;
                emitted_power[idx_2d] = M_PI * tod_source[ix + iy*grid_cells.x];
            }

        }
    }


    __global__
    void create_knull_grid(
            const Vector<int> grid_cells, const Float k_ext_null_min,
            const Vector<int> kn_grid,
            const Float* __restrict__ k_ext, Float* __restrict__ k_null_grid)
    {
        const int grid_x = blockIdx.x*blockDim.x + threadIdx.x;
        const int grid_y = blockIdx.y*blockDim.y + threadIdx.y;
        const int grid_z = blockIdx.z*blockDim.z + threadIdx.z;
        if ( ( grid_x < kn_grid.x) && ( grid_y < kn_grid.y) && ( grid_z < kn_grid.z))
        {
            const Float fx = Float(grid_cells.x) / Float(kn_grid.x);
            const Float fy = Float(grid_cells.y) / Float(kn_grid.y);
            const Float fz = Float(grid_cells.z) / Float(kn_grid.z);

            const int x0 = grid_x*fx;
            const int x1 = min(grid_cells.x-1, int(ceil((grid_x+1)*fx)) - 1);
            const int y0 = grid_y*fy;
            const int y1 = min(grid_cells.y-1, int(ceil((grid_y+1)*fy)) - 1);
            const int z0 = grid_z*fz;
            const int z1 = min(grid_cells.z-1, int(ceil((grid_z+1)*fz)) - 1);

            const int ijk_grid = grid_x + grid_y*kn_grid.x + grid_z*kn_grid.y*kn_grid.x;
            Float k_null = k_ext_null_min;

            for (int k=z0; k<=z1; ++k)
                for (int j=y0; j<=y1; ++j)
                    for (int i=x0; i<=x1; ++i)
                    {
                        const int ijk_in = i + j*grid_cells.x + k*grid_cells.x*grid_cells.y;
                        k_null = max(k_null, k_ext[ijk_in]);
                    }

            k_null_grid[ijk_grid] = k_null;
        }
    }


    __global__
    void bundle_optical_props(
            const Vector<int> grid_cells, const Float* __restrict__ z_lev,
            const Float* __restrict__ tau_tot, const Float* __restrict__ ssa_tot,
            const Float* __restrict__ tau_cld, const Float* __restrict__ ssa_cld, const Float* __restrict__ asy_cld,
            const Float* __restrict__ tau_aer, const Float* __restrict__ ssa_aer, const Float* __restrict__ asy_aer,
            Float* __restrict__ k_ext, Optics_scat* __restrict__ scat_asy)
    {
        const int icol_x = blockIdx.x*blockDim.x + threadIdx.x;
        const int icol_y = blockIdx.y*blockDim.y + threadIdx.y;
        const int iz = blockIdx.z*blockDim.z + threadIdx.z;

        if ( (icol_x < grid_cells.x) && (icol_y < grid_cells.y) && (iz < (grid_cells.z)) )
        {
            const int idx = icol_x + icol_y*grid_cells.x + iz*grid_cells.y*grid_cells.x;
            const Float dz = z_lev[iz+1] - z_lev[iz];
            const Float kext_tot = tau_tot[idx] / dz;
            const Float kext_cld = tau_cld[idx] / dz;
            const Float kext_aer = tau_aer[idx] / dz;
            const Float ksca_cld = kext_cld * ssa_cld[idx];
            const Float ksca_aer = kext_aer * ssa_aer[idx];
            const Float ksca_gas = kext_tot * ssa_tot[idx] - ksca_cld - ksca_aer;

            k_ext[idx] = kext_tot;

            scat_asy[idx].k_sca_gas = ksca_gas;
            scat_asy[idx].k_sca_cld = ksca_cld;
            scat_asy[idx].k_sca_aer = ksca_aer;
            scat_asy[idx].asy_cld = asy_cld[idx];
            scat_asy[idx].asy_aer = asy_aer[idx];
        }
    }

    __global__
    void count_to_flux_tod(
            const Vector<int> grid_cells,
            const Float power_per_photon, const Float* __restrict__ tod_source,
            const Float* __restrict__ count,
            Float* __restrict__ flux_dn, Float* __restrict__ flux_up)
    {
        const int icol_x = blockIdx.x*blockDim.x + threadIdx.x;
        const int icol_y = blockIdx.y*blockDim.y + threadIdx.y;

        if ( (icol_x < grid_cells.x) && (icol_y < grid_cells.y) )
        {
            const int idx = icol_x + icol_y*grid_cells.x;

            const Float tod_flux = M_PI * tod_source[idx];

            flux_dn[idx] += tod_flux;
            flux_up[idx] += tod_flux + count[idx] * power_per_photon;
        }
    }

    __global__
    void count_to_flux_sfc(
            const Vector<int> grid_cells, const Float power_per_photon,
            const Float* __restrict__ count,
            const Float* __restrict__ sfc_source, const Float* __restrict__ emis_sfc,
            Float* __restrict__ flux_dn, Float* __restrict__ flux_up)
    {
        const int icol_x = blockIdx.x*blockDim.x + threadIdx.x;
        const int icol_y = blockIdx.y*blockDim.y + threadIdx.y;

        if ( (icol_x < grid_cells.x) && (icol_y < grid_cells.y) )
        {
            const int idx = icol_x + icol_y*grid_cells.x;

            const Float emis = emis_sfc[idx];

            const Float flux_dn_tmp = M_PI * sfc_source[idx] + count[idx] * power_per_photon / emis;
            flux_dn[idx] += flux_dn_tmp;
            flux_up[idx] += emis * M_PI * sfc_source[idx] + (Float(1.) - emis) * flux_dn_tmp;
        }
    }


    __global__
    void count_to_flux_3d(
            const Vector<int> grid_cells, const Float* __restrict__ z_lev,
            const Float power_per_photon,
            const Float* __restrict__ count,
            Float* __restrict__ flux)
    {
        const int icol_x = blockIdx.x*blockDim.x + threadIdx.x;
        const int icol_y = blockIdx.y*blockDim.y + threadIdx.y;
        const int iz = blockIdx.z*blockDim.z + threadIdx.z;

        if ( ( icol_x < grid_cells.x) && ( icol_y < grid_cells.y) && ( iz < grid_cells.z))
        {
            const int idx = icol_x + icol_y*grid_cells.x + iz*grid_cells.x*grid_cells.y;

            flux[idx] += count[idx] * power_per_photon / (z_lev[iz+1] - z_lev[iz]);
        }
    }

    // No scat LW flux formulation from RTE based on source Clough et al. 1992 (doi:10.1029/92JD01419) Eq 13,
    // 3 Gauss-Jacobi-5 angles from Hogan 2023 (doi:10.1002/qj.4598) Table 1.
    __global__
    void tod_source_bg_noscat(
            const int n_col, const int n_lay, const int n_domain_top,
            const Float eps, const Float tod_inc_flx,
            const Float* __restrict__ tau_tot,
            const Float* __restrict__ lay_source,
            const Float* __restrict__ lev_source,
            Float* __restrict__ tod_source)
    {
        const int icol = blockIdx.x*blockDim.x + threadIdx.x;

        if (icol < n_col)
        {
            constexpr int n_ang = 3;
            const Float Ds[n_ang] = {Float(1./0.1024922169), Float(1./0.4417960320), Float(1./0.8633751621) };
            const Float weights[n_ang] = {Float(0.0437820218), Float(0.3875796738), Float(0.5686383044) };

            Float flux_dn = Float(0.);

            for (int iang=0; iang<n_ang; ++iang)
            {
                const Float D = Ds[iang];
                Float rad_dn = tod_inc_flx / Float(M_PI);

                for (int ilay=n_lay-1; ilay>=n_domain_top; --ilay)
                {
                    const int idx = icol + ilay*n_col;

                    const Float tau_loc = tau_tot[idx] * D;
                    const Float trans = exp(-tau_loc);

                    const Float fact = (tau_loc > Float(0.) && (tau_loc*tau_loc) > eps) ?
                                       (Float(1.) - trans) / tau_loc - trans :
                                       tau_loc * (Float(.5) - Float(1.)/Float(3.)*tau_loc);

                    const Float lev_source_bot = lev_source[idx];

                    const Float source_dn = (Float(1.) - trans) * lev_source_bot + Float(2.) * fact * (lay_source[idx] - lev_source_bot);

                    rad_dn = trans * rad_dn + source_dn;
                }

                flux_dn += weights[iang] * rad_dn;
            }

            tod_source[icol] = flux_dn;
        }
    }

    __global__
    void tod_source_uniform(
            const int n_col, const Float tod_inc_flx,
            Float* __restrict__ tod_source)
    {
        const int icol = blockIdx.x*blockDim.x + threadIdx.x;

        if (icol < n_col)
        {
            tod_source[icol] = tod_inc_flx / Float(M_PI);
        }
    }
}

static bool vertical_spacing_is_constant(const Array_gpu<Float,1>& z_lev_gpu, const int nz)
{
    const Array<Float,1> z_lev(z_lev_gpu);
    const Float dz0 = (z_lev({nz+1}) - z_lev({1})) / Float(nz);
    const Float tol = Float(4.) * std::numeric_limits<Float>::epsilon() * Float(nz) * std::abs(dz0);
    for (int k=1; k<=nz; ++k)
        if (std::abs((z_lev({k+1}) - z_lev({k})) - dz0) > tol)
            return false;
    return true;
}


void Raytracer_lw::trace_rays(
        const int igpt,
        const bool switch_independent_column,
        const Int lw_photon_count,
        const Vector<int> grid_cells,
        const Vector<Float> grid_d,
        const Vector<int> kn_grid,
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
        const Float tod_inc_flx,
        Array_gpu<Float,2>& flux_tod_dn,
        Array_gpu<Float,2>& flux_tod_up,
        Array_gpu<Float,2>& flux_sfc_dn,
        Array_gpu<Float,2>& flux_sfc_up,
        Array_gpu<Float,3>& flux_abs)
{
    const int n_lay = tau_total.dim(2);

    // set of block and grid dimensions used in data processing kernels - requires some proper tuning later
    const int block_col_x = 8;
    const int block_col_y = 8;
    const int block_z = 4;

    const int grid_col_x = grid_cells.x/block_col_x + (grid_cells.x%block_col_x > 0);
    const int grid_col_y = grid_cells.y/block_col_y + (grid_cells.y%block_col_y > 0);
    const int grid_z = grid_cells.z/block_z + (grid_cells.z%block_z > 0);

    dim3 grid_2d(grid_col_x, grid_col_y);
    dim3 block_2d(block_col_x, block_col_y);
    dim3 grid_3d(grid_col_x, grid_col_y, grid_z);
    dim3 block_3d(block_col_x, block_col_y, block_z);

    // Bundle optical properties in struct
    Array_gpu<Float,3> k_ext({grid_cells.x, grid_cells.y, grid_cells.z});
    Array_gpu<Optics_scat,3> scat_asy({grid_cells.x, grid_cells.y, grid_cells.z});

    // first on the whole grid expect the extra layer
    bundle_optical_props<<<grid_3d, block_3d>>>(
            grid_cells, z_lev.ptr(),
            tau_total.ptr(), ssa_total.ptr(),
            tau_cloud.ptr(), ssa_cloud.ptr(), asy_cloud.ptr(),
            tau_aeros.ptr(), ssa_aeros.ptr(), asy_aeros.ptr(),
            k_ext.ptr(), scat_asy.ptr());

    // TOD flux per column: from the bg profile with tod_inc_flx at TOA, or tod_inc_flx itself without bg profile.
    const int n_col = grid_cells.x*grid_cells.y;
    Array_gpu<Float,1> tod_source({n_col});

    const int block_col = 64;
    const int grid_col = n_col/block_col + (n_col%block_col > 0);

    if (n_lay > grid_cells.z)
        tod_source_bg_noscat<<<grid_col, block_col>>>(
                n_col, n_lay, grid_cells.z,
                std::numeric_limits<Float>::epsilon(), tod_inc_flx,
                tau_total.ptr(), lay_source.ptr(), lev_source.ptr(),
                tod_source.ptr());
    else
        tod_source_uniform<<<grid_col, block_col>>>(
                n_col, tod_inc_flx,
                tod_source.ptr());

    Array_gpu<Float,3> emitted_power({grid_cells.x, grid_cells.y, grid_cells.z+2});

    const int block_pwr_x = 64;
    const int grid_pwr_x = grid_cells.x/block_pwr_x +  (grid_cells.x%block_pwr_x > 0);

    dim3 grid_pwr(grid_pwr_x, grid_cells.y, grid_cells.z+2);
    dim3 block_pwr(block_pwr_x, 1, 1);

    get_emitted_power<<<grid_pwr, block_pwr>>>(
            grid_cells,
            tau_total.ptr(), ssa_total.ptr(), lev_source.ptr(),
            sfc_source.ptr(), emis_sfc.ptr(), tod_source.ptr(),
            emitted_power.ptr());

    // Build alias tables for emission source sampling.
    const int n_alias = grid_cells.x*grid_cells.y*(grid_cells.z+2);

    Array_gpu<double,1> alias_prob({n_alias});
    Array_gpu<int,1> alias_idx({n_alias});

    double total_power;

    build_alias_table(emitted_power.ptr(), n_alias, alias_prob.ptr(), alias_idx.ptr(), total_power);

    if (total_power == double(0.))
        return;

    const int block_kn_x = 8;
    const int block_kn_y = 8;
    const int block_kn_z = 4;

    const int grid_kn_x = kn_grid.x/block_kn_x + (kn_grid.x%block_kn_x > 0);
    const int grid_kn_y = kn_grid.y/block_kn_y + (kn_grid.y%block_kn_y > 0);
    const int grid_kn_z = kn_grid.z/block_kn_z + (kn_grid.z%block_kn_z > 0);

    dim3 grid_kn(grid_kn_x, grid_kn_y, grid_kn_z);
    dim3 block_kn(block_kn_x, block_kn_y, block_kn_z);

    Array_gpu<Float,3> k_null_grid({kn_grid.x, kn_grid.y, kn_grid.z});
    const Float k_ext_null_min = Float(1e-3);

    create_knull_grid<<<grid_kn, block_kn>>>(
            grid_cells, k_ext_null_min,
            kn_grid,
            k_ext.ptr(), k_null_grid.ptr());

    // initialise output arrays and set to 0
    Array_gpu<Float,2> tod_net_count({grid_cells.x, grid_cells.y});
    Array_gpu<Float,2> surface_net_count({grid_cells.x, grid_cells.y});
    Array_gpu<Float,3> atmos_count({grid_cells.x, grid_cells.y, grid_cells.z});

    Gas_optics_rrtmgp_kernels_cuda_rt::zero_array(grid_cells.x, grid_cells.y, tod_net_count.ptr());
    Gas_optics_rrtmgp_kernels_cuda_rt::zero_array(grid_cells.x, grid_cells.y, surface_net_count.ptr());
    Gas_optics_rrtmgp_kernels_cuda_rt::zero_array(grid_cells.x, grid_cells.y, grid_cells.z, atmos_count.ptr());

    // domain sizes
    const Vector<Float> grid_size = {grid_d.x * grid_cells.x, grid_d.y * grid_cells.y, zsize};

    Int photons_per_thread;
    Int rt_kernel_grid_size = rt_lw_kernel_grid;
    Int rt_kernel_block_size = rt_lw_kernel_block;

    if (rt_lw_kernel_grid*rt_lw_kernel_block < lw_photon_count)
    {
        photons_per_thread = lw_photon_count / (rt_lw_kernel_grid*rt_lw_kernel_block);
    }
    else if (lw_photon_count > rt_lw_kernel_block)
    {
        photons_per_thread = 1;
        rt_kernel_grid_size = lw_photon_count / rt_lw_kernel_block;
    }
    else
    {
        photons_per_thread = 1;
        rt_kernel_grid_size = 1;
        rt_kernel_block_size = lw_photon_count;
    }

    dim3 grid(rt_kernel_grid_size);
    dim3 block(rt_kernel_block_size);

    const Int rng_offset = igpt*rt_lw_kernel_grid*rt_lw_kernel_block + (this->rng_seed << 32);
    const Int qrng_gpt_offset = this->qrng_igpt * rt_kernel_grid_size * rt_kernel_block_size * photons_per_thread;
    ++this->qrng_igpt;

    // Constant dz implies the old uniform null-cell walls, valid for any kn_grid.
    const bool dz_constant = vertical_spacing_is_constant(z_lev, grid_cells.z);

    launch_ray_tracer_lw_kernel(
                switch_independent_column, dz_constant,
                grid, block,
                rng_offset,
                photons_per_thread,
                alias_prob.ptr(),
                alias_idx.ptr(),
                n_alias,
                qrng_gpt_offset,
                k_null_grid.ptr(),
                tod_net_count.ptr(),
                surface_net_count.ptr(),
                atmos_count.ptr(),
                k_ext.ptr(), scat_asy.ptr(),
                emis_sfc.ptr(),
                lev_source.ptr(), sfc_source.ptr(), tod_source.ptr(),
                grid_size, grid_d, grid_cells, kn_grid,
                z_lev.ptr(), kn_z_lev.ptr(), z_lut.ptr(), kn_z_lut.ptr(),
                lut_dz, int(z_lut.size()),
                this->qrng_vectors_gpu, this->qrng_constants_gpu);

    const Float power_per_photon = Float(total_power / (photons_per_thread * rt_kernel_grid_size * rt_kernel_block_size));

    count_to_flux_sfc<<<grid_2d, block_2d>>>(
            grid_cells,
            power_per_photon,
            surface_net_count.ptr(),
            sfc_source.ptr(),
            emis_sfc.ptr(),
            flux_sfc_dn.ptr(),
            flux_sfc_up.ptr());

    count_to_flux_tod<<<grid_2d, block_2d>>>(
            grid_cells,
            power_per_photon,
            tod_source.ptr(),
            tod_net_count.ptr(),
            flux_tod_dn.ptr(),
            flux_tod_up.ptr());

    count_to_flux_3d<<<grid_3d, block_3d>>>(
            grid_cells, z_lev.ptr(),
            power_per_photon,
            atmos_count.ptr(),
            flux_abs.ptr());
}

Raytracer_lw::Raytracer_lw()
{
    curandDirectionVectors32_t* qrng_vectors;
    curandGetDirectionVectors32(
                &qrng_vectors,
                CURAND_SCRAMBLED_DIRECTION_VECTORS_32_JOEKUO6);
    unsigned int* qrng_constants;
    curandGetScrambleConstants32(&qrng_constants);

    this->qrng_vectors_gpu = allocate_gpu<curandDirectionVectors32_t>(2);
    this->qrng_constants_gpu = allocate_gpu<unsigned int>(2);

    copy_to_gpu(qrng_vectors_gpu, qrng_vectors, 2);
    copy_to_gpu(qrng_constants_gpu, qrng_constants, 2);
}

Raytracer_lw::~Raytracer_lw()
{
    Tools_gpu::free_gpu(qrng_vectors_gpu);
    Tools_gpu::free_gpu(qrng_constants_gpu);
}

void Raytracer_lw::set_rng_seed(const Int seed)
{
    this->rng_seed = seed;

    if (seed != 0)
    {
        // Random digital shift of Sobol emission positions if seed != 0 (see e.g. Kollig & Keller, 2002)
        unsigned int* qrng_constants;
        curandGetScrambleConstants32(&qrng_constants);

        std::mt19937_64 rng(seed);

        unsigned int qrng_constants_0 = qrng_constants[0] ^ static_cast<unsigned int>(rng());
        unsigned int qrng_constants_1 = qrng_constants[1] ^ static_cast<unsigned int>(rng());

        unsigned int new_qrng_constants[2] = {qrng_constants_0, qrng_constants_1};

        copy_to_gpu(this->qrng_constants_gpu, new_qrng_constants, 2);
    }
}
