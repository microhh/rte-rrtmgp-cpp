#include <float.h>


#ifndef kernel_tuner
const int loop_unroll_factor_nlay = 4;
#endif

template<typename Float> __device__ constexpr Float k_min();
template<> __device__ constexpr double k_min() { return 1.e-12; }
template<> __device__ constexpr float k_min() { return 1.e-4f; }

__device__
void lw_transport_noscat_kernel(
        const int icol, const int ncol, const int nlay, const bool top_at_1,
        const Float* __restrict__ tau, const Float* __restrict__ trans, const Float* __restrict__ sfc_albedo,
        const Float* __restrict__ source_dn, const Float* __restrict__ source_up, const Float* __restrict__ source_sfc,
        Float* __restrict__ radn_up, Float* __restrict__ radn_dn, const Float* __restrict__ source_sfc_jac, Float* __restrict__ radn_up_jac)
{
    if (top_at_1)
    {
        #pragma unroll loop_unroll_factor_nlay
        for (int ilev=1; ilev<(nlay+1); ++ilev)
        {
            const int idx1 = icol + ilev*ncol;
            const int idx2 = icol + (ilev-1)*ncol;
            const int idx3 = icol + (ilev-1)*ncol;
            radn_dn[idx1] = trans[idx3] * radn_dn[idx2] + source_dn[idx3];
        }

        const int idx_bot = icol + nlay*ncol;
        const int idx2d = icol;
        radn_up[idx_bot] = radn_dn[idx_bot] * sfc_albedo[idx2d] + source_sfc[idx2d];
        radn_up_jac[idx_bot] = source_sfc_jac[idx2d];

        #pragma unroll loop_unroll_factor_nlay
        for (int ilev=nlay-1; ilev>=0; --ilev)
        {
            const int idx1 = icol + ilev*ncol;
            const int idx2 = icol + (ilev+1)*ncol;
            const int idx3 = icol + ilev*ncol;
            radn_up[idx1] = trans[idx3] * radn_up[idx2] + source_up[idx3];
            radn_up_jac[idx1] = trans[idx3] * radn_up_jac[idx2];
        }
    }
    else
    {
        #pragma unroll loop_unroll_factor_nlay
        for (int ilev=(nlay-1); ilev>=0; --ilev)
        {
            const int idx1 = icol + ilev*ncol;
            const int idx2 = icol + (ilev+1)*ncol;
            const int idx3 = icol + ilev*ncol;
            radn_dn[idx1] = trans[idx3] * radn_dn[idx2] + source_dn[idx3];
        }

        const int idx_bot = icol;
        const int idx2d = icol;
        radn_up[idx_bot] = radn_dn[idx_bot] * sfc_albedo[idx2d] + source_sfc[idx2d];
        radn_up_jac[idx_bot] = source_sfc_jac[idx2d];

        #pragma unroll loop_unroll_factor_nlay
        for (int ilev=1; ilev<(nlay+1); ++ilev)
        {
            const int idx1 = icol + ilev*ncol;
            const int idx2 = icol + (ilev-1)*ncol;
            const int idx3 = icol + (ilev-1)*ncol;
            radn_up[idx1] = trans[idx3] * radn_up[idx2] + source_up[idx3];
            radn_up_jac[idx1] = trans[idx3] * radn_up_jac[idx2];;
        }
    }
}


__global__
void lw_solver_noscat_step_1_kernel(
        const int ncol, const int nlay, const Float eps, const bool top_at_1,
        const Float* __restrict__ D, const Float* __restrict__ weight, const Float* __restrict__ tau, const Float* __restrict__ lay_source,
        const Float* __restrict__ lev_source, const Float* __restrict__ sfc_emis,
        const Float* __restrict__ sfc_src, Float* __restrict__ radn_up, Float* __restrict__ radn_dn,
        const Float* __restrict__ sfc_src_jac, Float* __restrict__ radn_up_jac, Float* __restrict__ tau_loc,
        Float* __restrict__ trans, Float* __restrict__ source_dn, Float* __restrict__ source_up,
        Float* __restrict__ source_sfc, Float* __restrict__ sfc_albedo, Float* __restrict__ source_sfc_jac)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;
    const int ilay = blockIdx.y*blockDim.y + threadIdx.y;

    if ( (icol < ncol) && (ilay < nlay) )
    {
        const int idx = icol + ilay*ncol;
        const int idx_p = icol + (ilay+1)*ncol;

        tau_loc[idx] = tau[idx] * D[0];
        trans[idx] = exp(-tau_loc[idx]);

        const Float fact = (tau_loc[idx]>0. && (tau_loc[idx]*tau_loc[idx])>eps) ? (Float(1.) - trans[idx]) / tau_loc[idx] - trans[idx] : tau_loc[idx] * (Float(.5) - Float(1.)/Float(3.)*tau_loc[idx]);

        Float src_inc = (Float(1.) - trans[idx]) * lev_source[idx_p] + Float(2.) * fact * (lay_source[idx]-lev_source[idx_p]);
        Float src_dec = (Float(1.) - trans[idx]) * lev_source[idx] + Float(2.) * fact * (lay_source[idx]-lev_source[idx]);

        source_dn[idx] = top_at_1 ? src_inc : src_dec;
        source_up[idx] = top_at_1 ? src_dec : src_inc;
    }
}


__global__
void lw_solver_noscat_step_2_kernel(
        const int ncol, const int nlay, const Float eps, const bool top_at_1,
        const Float* __restrict__ D, const Float* __restrict__ weight, const Float* __restrict__ tau, const Float* __restrict__ lay_source,
        const Float* __restrict__ lev_source, const Float* __restrict__ sfc_emis,
        const Float* __restrict__ sfc_src, Float* __restrict__ radn_up, Float* __restrict__ radn_dn,
        const Float* __restrict__ sfc_src_jac, Float* __restrict__ radn_up_jac, Float* __restrict__ tau_loc,
        Float* __restrict__ trans, Float* __restrict__ source_dn, Float* __restrict__ source_up,
        Float* __restrict__ source_sfc, Float* __restrict__ sfc_albedo, Float* __restrict__ source_sfc_jac)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;

    if ( (icol < ncol) )
    {
        const int idx = icol;
        sfc_albedo[idx] = Float(1.) - sfc_emis[idx];
        source_sfc[idx] = sfc_emis[idx] * sfc_src[idx];
        source_sfc_jac[idx] = sfc_emis[idx] * sfc_src_jac[idx];

        const Float pi = acos(Float(-1.));
        const int idx_top = icol + (top_at_1 ? 0 : nlay)*ncol;
        radn_dn[idx_top] = radn_dn[idx_top] / (pi * weight[0]);


        lw_transport_noscat_kernel(
                icol, ncol, nlay, top_at_1, tau, trans, sfc_albedo, source_dn,
                source_up, source_sfc, radn_up, radn_dn, source_sfc_jac, radn_up_jac);
    }
}


__global__
void lw_solver_noscat_step_3_kernel(
        const int ncol, const int nlay, const Float eps, const bool top_at_1,
        const Float* __restrict__ D, const Float* __restrict__ weight, const Float* __restrict__ tau, const Float* __restrict__ lay_source,
        const Float* __restrict__ lev_source, const Float* __restrict__ sfc_emis,
        const Float* __restrict__ sfc_src, Float* __restrict__ radn_up, Float* __restrict__ radn_dn,
        const Float* __restrict__ sfc_src_jac, Float* __restrict__ radn_up_jac, Float* __restrict__ tau_loc,
        Float* __restrict__ trans, Float* __restrict__ source_dn, Float* __restrict__ source_up,
        Float* __restrict__ source_sfc, Float* __restrict__ sfc_albedo, Float* __restrict__ source_sfc_jac)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;
    const int ilev = blockIdx.y*blockDim.y + threadIdx.y;

    if ( (icol < ncol) && (ilev < (nlay+1)))
    {
        const Float pi = acos(Float(-1.));

        const int idx = icol + ilev*ncol;
        radn_up[idx] *= pi * weight[0];
        radn_dn[idx] *= pi * weight[0];
        radn_up_jac[idx] *= pi * weight[0];
    }
}

template<bool top_at_1, bool direct_flux> __global__
void adding_kernel(
        const int ncol, const int nlay, const bool _top_at_1,
        const Float* __restrict__ sfc_alb_dif, const Float* __restrict__ r_dif, const Float* __restrict__ t_dif,
        const Float* __restrict__ source_dn, const Float* __restrict__ source_up, const Float* __restrict__ source_sfc,
        Float* __restrict__ flux_up, Float* __restrict__ flux_dn, const Float* __restrict__ flux_dir,
        Float* __restrict__ albedo, Float* __restrict__ src, Float* __restrict__ denom)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;

    if ( (icol < ncol) )
    {
        if (top_at_1)
        {
            const int sfc_idx_3d = icol + nlay*ncol;
            const int sfc_idx_2d = icol;
            albedo[sfc_idx_3d] = sfc_alb_dif[sfc_idx_2d];
            src[sfc_idx_3d] = source_sfc[sfc_idx_2d];

            #pragma unroll loop_unroll_factor_nlay
            for (int ilay=nlay-1; ilay >= 0; --ilay)
            {
                const int lay_idx  = icol + ilay*ncol;
                const int lev_idx1 = icol + ilay*ncol;
                const int lev_idx2 = icol + (ilay+1)*ncol;
                denom[lay_idx] = Float(1.)/(Float(1.) - r_dif[lay_idx] * albedo[lev_idx2]);
                albedo[lev_idx1] = r_dif[lay_idx] + t_dif[lay_idx] * t_dif[lay_idx]
                                                  * albedo[lev_idx2] * denom[lay_idx];
                src[lev_idx1] = source_up[lay_idx] + t_dif[lay_idx] * denom[lay_idx] *
                                (src[lev_idx2] + albedo[lev_idx2] * source_dn[lay_idx]);
            }
            const int top_idx = icol;
            flux_up[top_idx] = flux_dn[top_idx]*albedo[top_idx] + src[top_idx];

            for (int ilay=1; ilay < (nlay+2); ++ilay)
            {
                const int lev_idx1 = icol + ilay*ncol;
                const int lev_idx2 = icol + (ilay-1)*ncol;
                const int lay_idx = icol + (ilay-1)*ncol;
                if (ilay < (nlay+1)) {
                    flux_dn[lev_idx1] = (t_dif[lay_idx]*flux_dn[lev_idx2] +
                                         r_dif[lay_idx]*src[lev_idx1] +
                                         source_dn[lay_idx]) * denom[lay_idx];
                    flux_up[lev_idx1] = flux_dn[lev_idx1] * albedo[lev_idx1] + src[lev_idx1];
                }
                if (direct_flux)
                    flux_dn[lev_idx2] += flux_dir[lev_idx2];
            }
        }
        else
        {
            const int sfc_idx_3d = icol;
            const int sfc_idx_2d = icol;
            albedo[sfc_idx_3d] = sfc_alb_dif[sfc_idx_2d];
            src[sfc_idx_3d] = source_sfc[sfc_idx_2d];

            #pragma unroll loop_unroll_factor_nlay
            for (int ilay=0; ilay<nlay; ++ilay)
            {
                const int lay_idx  = icol + ilay*ncol;
                const int lev_idx1 = icol + ilay*ncol;
                const int lev_idx2 = icol + (ilay+1)*ncol;
                denom[lay_idx] = Float(1.)/(Float(1.) - r_dif[lay_idx] * albedo[lev_idx1]);
                albedo[lev_idx2] = r_dif[lay_idx] + (t_dif[lay_idx] * t_dif[lay_idx] *
                                                     albedo[lev_idx1] * denom[lay_idx]);
                src[lev_idx2] = source_up[lay_idx] + t_dif[lay_idx]*denom[lay_idx]*
                                                     (src[lev_idx1]+albedo[lev_idx1]*source_dn[lay_idx]);
            }

            const int top_idx = icol + nlay*ncol;
            flux_up[top_idx] = flux_dn[top_idx] *albedo[top_idx] + src[top_idx];

            for (int ilay=nlay-1; ilay >= -1; --ilay)
            {
                const int lay_idx  = icol + ilay*ncol;
                const int lev_idx1 = icol + ilay*ncol;
                const int lev_idx2 = icol + (ilay+1)*ncol;

                    if (ilay >= 0) {
                        flux_dn[lev_idx1] = (t_dif[lay_idx]*flux_dn[lev_idx2] +
                                             r_dif[lay_idx]*src[lev_idx1] +
                                             source_dn[lay_idx]) * denom[lay_idx];
                        flux_up[lev_idx1] = flux_dn[lev_idx1] * albedo[lev_idx1] + src[lev_idx1];
                    }
                    if (direct_flux)
                        flux_dn[lev_idx2] += flux_dir[lev_idx2];
            }

        }
    }
}

__global__
void apply_BC_kernel_lw(const int isfc, int ncol, const int nlay, const bool top_at_1, const Float* __restrict__ inc_flux, Float* __restrict__ flux_dn)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;

    if ( (icol < ncol) )
    {
        const int idx_in  = icol + isfc*ncol;
        const int idx_out = (top_at_1) ? icol : icol + nlay*ncol ;
        flux_dn[idx_out] = inc_flux[idx_in];
    }
}

__global__
void apply_BC_kernel(const int ncol, const int nlay, const bool top_at_1, const Float inc_flux, Float* __restrict__ flux_dn)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;
    if ( (icol < ncol) )
    {
        const int idx_out = icol + ((top_at_1 ? 0 : (nlay * ncol)));
        const int idx_in = icol;
        flux_dn[idx_out] = inc_flux;
    }
}

__global__
void apply_BC_kernel(const int ncol, const int nlay, const bool top_at_1, const Float* __restrict__ inc_flux, Float* __restrict__ flux_dn)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;
    if ( (icol < ncol) )
    {
        const int idx_out = icol + ((top_at_1 ? 0 : (nlay * ncol)));
        const int idx_in = icol;
        flux_dn[idx_out] = inc_flux[idx_in];
    }
}

__global__
void apply_BC_kernel(const int ncol, const int nlay, const bool top_at_1, const Float* __restrict__ inc_flux, const Float* __restrict__ factor, Float* __restrict__ flux_dn)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;
    if ( (icol < ncol) )
    {
        const int idx_out = icol + ((top_at_1 ? 0 : (nlay * ncol)));
        flux_dn[idx_out] = inc_flux[icol] * factor[icol];
    }
}

__global__
void apply_BC_kernel(const int ncol, const int nlay, const bool top_at_1, Float* __restrict__ flux_dn)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;
    if ( (icol < ncol) )
    {
        const int idx_out = icol + (top_at_1 ? 0 : (nlay * ncol));
        flux_dn[idx_out] = Float(0.);
    }
}

__global__
void sw_2stream_kernel(
        const int ncol, const int nlay, const Float tmin,
        const Float* __restrict__ tau, const Float* __restrict__ ssa,
        const Float* __restrict__ g, const Float* __restrict__ mu0,
        Float* __restrict__ r_dif, Float* __restrict__ t_dif,
        Float* __restrict__ r_dir, Float* __restrict__ t_dir,
        Float* __restrict__ t_noscat)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;
    const int ilay = blockIdx.y*blockDim.y + threadIdx.y;

    if ( (icol < ncol) && (ilay < nlay) )
    {
        const int idx = icol + ilay*ncol;
        const Float mu0_inv = Float(1.)/mu0[icol];
        const Float gamma1 = (Float(8.) - ssa[idx] * (Float(5.) + Float(3.) * g[idx])) * Float(.25);
        const Float gamma2 = Float(3.) * (ssa[idx] * (Float(1.) -          g[idx])) * Float(.25);
        const Float gamma3 = (Float(2.) - Float(3.) * mu0[icol] *          g[idx])  * Float(.25);
        const Float gamma4 = Float(1.) - gamma3;

        const Float alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
        const Float alpha2 = gamma1 * gamma3 + gamma2 * gamma4;

        const Float k = sqrt(max((gamma1 - gamma2) * (gamma1 + gamma2), k_min<Float>()));
        const Float exp_minusktau = exp(-tau[idx] * k);
        const Float exp_minus2ktau = exp_minusktau * exp_minusktau;

        const Float rt_term = Float(1.) / (k      * (Float(1.) + exp_minus2ktau) +
                                     gamma1 * (Float(1.) - exp_minus2ktau));
        r_dif[idx] = rt_term * gamma2 * (Float(1.) - exp_minus2ktau);
        t_dif[idx] = rt_term * Float(2.) * k * exp_minusktau;
        t_noscat[idx] = exp(-tau[idx] * mu0_inv);

        const Float k_mu     = k * mu0[icol];
        const Float k_gamma3 = k * gamma3;
        const Float k_gamma4 = k * gamma4;

        const Float fact = (abs(Float(1.) - k_mu*k_mu) > tmin) ? Float(1.) - k_mu*k_mu : tmin;
        const Float rt_term2 = ssa[idx] * rt_term / fact;

        r_dir[idx] = rt_term2  * ((Float(1.) - k_mu) * (alpha2 + k_gamma3)   -
                                  (Float(1.) + k_mu) * (alpha2 - k_gamma3) * exp_minus2ktau -
                                   Float(2.) * (k_gamma3 - alpha2 * k_mu)  * exp_minusktau * t_noscat[idx]);

        t_dir[idx] = -rt_term2 * ((Float(1.) + k_mu) * (alpha1 + k_gamma4) * t_noscat[idx]   -
                                  (Float(1.) - k_mu) * (alpha1 - k_gamma4) * exp_minus2ktau * t_noscat[idx] -
                                   Float(2.) * (k_gamma4 + alpha1 * k_mu)  * exp_minusktau);
    }
}


__global__
void add_fluxes_kernel(
        const int ncol, const int nlev,
        const Float* __restrict__ radn_up, const Float* __restrict__ radn_dn, const Float* __restrict__ radn_up_jac,
        Float* __restrict__ flux_up, Float* __restrict__ flux_dn, Float* __restrict__ flux_up_jac)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;
    const int ilev = blockIdx.y*blockDim.y + threadIdx.y;

    if ( (icol < ncol) && (ilev < nlev))
    {
        const int idx = icol + ilev*ncol;

        flux_up[idx] += radn_up[idx];
        flux_dn[idx] += radn_dn[idx];
        flux_up_jac[idx] += radn_up_jac[idx];
    }
}

template<typename Float> __device__ constexpr Float tmin();
template<> __forceinline__ __device__ constexpr double tmin() { return DBL_EPSILON; }
template<> __forceinline__ __device__ constexpr float tmin() { return FLT_EPSILON; }

template<typename Float> __device__ constexpr Float tkmin();
template<> __forceinline__ __device__ constexpr double tkmin() { return double(1000.) * DBL_EPSILON; }
template<> __forceinline__ __device__ constexpr float tkmin() { return float(1000.) * FLT_EPSILON; }


__device__
void sw_2stream_function(
        const int icol, const int ilay,
        const int ncol, const int nlay,
        const Float* __restrict__ tau, const Float* __restrict__ ssa,
        const Float* __restrict__ g, const Float* __restrict__ mu0,
        Float* __restrict__ r_dif, Float* __restrict__ t_dif,
        Float* __restrict__ r_dir, Float* __restrict__ t_dir,
        Float* __restrict__ t_noscat)
{
        const int idx = icol + ilay*ncol;
        const Float mu0_inv = Float(1.)/mu0[icol];
        const Float gamma1 = (Float(8.) - ssa[idx] * (Float(5.) + Float(3.) * g[idx])) * Float(.25);
        const Float gamma2 = Float(3.) * (ssa[idx] * (Float(1.) -          g[idx])) * Float(.25);
        const Float gamma3 = (Float(2.) - Float(3.) * mu0[icol] *          g[idx])  * Float(.25);
        const Float gamma4 = Float(1.) - gamma3;

        const Float alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
        const Float alpha2 = gamma1 * gamma3 + gamma2 * gamma4;

        const Float k = sqrt(max((gamma1 - gamma2) * (gamma1 + gamma2), k_min<Float>()));
        const Float exp_minusktau = exp(-tau[idx] * k);
        const Float exp_minus2ktau = exp_minusktau * exp_minusktau;

        const Float rt_term = Float(1.) / (k      * (Float(1.) + exp_minus2ktau) +
                                     gamma1 * (Float(1.) - exp_minus2ktau));
        r_dif[idx] = rt_term * gamma2 * (Float(1.) - exp_minus2ktau);
        t_dif[idx] = rt_term * Float(2.) * k * exp_minusktau;
        *t_noscat = exp(-tau[idx] * mu0_inv);

        const Float k_mu = k * mu0[icol];

        const Float k_gamma3 = k * gamma3;
        const Float k_gamma4 = k * gamma4;

        const Float fact = (abs(Float(1.) - k_mu*k_mu) > tmin<Float>()) ? Float(1.) - k_mu*k_mu : tmin<Float>();
        const Float rt_term2 = ssa[idx] * rt_term / fact;

        *r_dir = rt_term2  * ((Float(1.) - k_mu) * (alpha2 + k_gamma3)   -
                                  (Float(1.) + k_mu) * (alpha2 - k_gamma3) * exp_minus2ktau -
                                   Float(2.) * (k_gamma3 - alpha2 * k_mu)  * exp_minusktau * t_noscat[0]);

        *t_dir = -rt_term2 * ((Float(1.) + k_mu) * (alpha1 + k_gamma4) * t_noscat[0]   -
                                  (Float(1.) - k_mu) * (alpha1 - k_gamma4) * exp_minus2ktau * t_noscat[0] -
                                   Float(2.) * (k_gamma4 + alpha1 * k_mu)  * exp_minusktau);

        // fix thanks to peter ukkonen (see https://github.com/earth-system-radiation/rte-rrtmgp/pull/39#issuecomment-1026698541)
        *r_dir = max(tmin<Float>(), min(*r_dir, Float(1.0) - *t_noscat));
        *t_dir = max(tmin<Float>(), min(*t_dir, Float(1.0) - *t_noscat - *r_dir));

}


template<bool top_at_1> __global__
void sw_source_2stream_kernel(
        const int ncol, const int nlay,
        const Float* __restrict__ tau, const Float* __restrict__ ssa,
        const Float* __restrict__ g, const Float* __restrict__ mu0,
        Float* __restrict__ r_dif, Float* __restrict__ t_dif,
        const Float* __restrict__ sfc_alb_dir, Float* __restrict__ source_up, Float* __restrict__ source_dn,
        Float* __restrict__ source_sfc, Float* __restrict__ flux_dir)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;

    if ( (icol < ncol) )
    {
        if (top_at_1)
        {
            for (int ilay=0; ilay<nlay; ++ilay)
            {

                Float r_dir, t_dir, t_noscat;
                sw_2stream_function(icol, ilay,
                        ncol, nlay,
                        tau, ssa, g, mu0,
                        r_dif, t_dif, &r_dir, &t_dir, &t_noscat);

                const int idx_lay  = icol + ilay*ncol;
                const int idx_lev1 = icol + ilay*ncol;
                const int idx_lev2 = icol + (ilay+1)*ncol;
                source_up[idx_lay] = r_dir * flux_dir[idx_lev1];
                source_dn[idx_lay] = t_dir * flux_dir[idx_lev1];
                flux_dir[idx_lev2] = t_noscat * flux_dir[idx_lev1];
            }
            const int sfc_idx = icol;
            const int flx_idx = icol + nlay*ncol;
            source_sfc[sfc_idx] = flux_dir[flx_idx] * sfc_alb_dir[icol];
        }
        else
        {
            for (int ilay=nlay-1; ilay>=0; --ilay)
            {
                Float r_dir, t_dir, t_noscat;
                sw_2stream_function(icol, ilay,
                        ncol, nlay,
                        tau, ssa, g, mu0,
                        r_dif, t_dif, &r_dir, &t_dir, &t_noscat);

                const int idx_lay  = icol + ilay*ncol;
                const int idx_lev1 = icol + (ilay)*ncol;
                const int idx_lev2 = icol + (ilay+1)*ncol;
                source_up[idx_lay] = r_dir * flux_dir[idx_lev2];
                source_dn[idx_lay] = t_dir * flux_dir[idx_lev2];
                flux_dir[idx_lev1] = t_noscat * flux_dir[idx_lev2];
            }

            const int sfc_idx = icol;
            const int flx_idx = icol;
            source_sfc[sfc_idx] = flux_dir[flx_idx] * sfc_alb_dir[icol];
        }
    }
}

__device__
void lw_2stream_function(
        const int icol, const int ilay,
        const int ncol, const int nlay,
        const Float* __restrict__ tau, const Float* __restrict__ ssa,
        const Float* __restrict__ g,
        Float* __restrict__ gamma1, Float* __restrict__ gamma2,
        Float* __restrict__ r_dif, Float* __restrict__ t_dif,
        Float* __restrict__ abs_frac, Float* __restrict__ source_fac)
{
        // Diffuse reflectance and transmittance of the layer, rewritten to avoid single precision issues in optically thin layers
        // r = gamma2*(1-e^2) / D and t = 2*k*e/D, where e=exp(-k*tau) and D = k*(1+e^2) + gamma1*(1-e^2)
        //   1 - r - t = u [k u + (gamma1 - gamma2) (1 + e)] / D
        //   1 + r - t = u [k u + (gamma1 + gamma2) (1 + e)] / D
        const int idx = icol + ilay*ncol;
        *gamma1 = Float(1.66) * (Float(1.) - Float(0.5) * ssa[idx] * (Float(1.) + g[idx]));
        *gamma2 = Float(1.66) * (            Float(0.5) * ssa[idx] * (Float(1.) - g[idx]));

        const Float gamma = *gamma1 + *gamma2;
        const Float k = sqrt(max((*gamma1 - *gamma2) * gamma, k_min<Float>()));

        const Float ktau = k * tau[idx];
        const Float u = -expm1(-ktau);
        const Float e = Float(1.) - u;
        const Float eplus1 = e + Float(1.);

        const Float u_over_ktau = (ktau > Float(0.)) ? u / ktau : Float(1.);

        const Float rt_term = Float(1.) / (k * (Float(1.) + e*e) + *gamma1 * u * eplus1);

        r_dif[idx] = rt_term * *gamma2 * u * eplus1;
        t_dif[idx] = rt_term * Float(2.) * k * e;

        *abs_frac = rt_term * u * (k*u + (*gamma1 - *gamma2) * eplus1);

        *source_fac = rt_term * k * u_over_ktau * (k*u + gamma * eplus1) / gamma;
}

__device__
void lw_source_2stream_function(
        const Float lev_source_top, const Float lev_source_bot,
        const Float t_dif, const Float abs_frac, const Float source_fac, const Float pi,
        Float* __restrict__ source_up, Float* __restrict__ source_dn)
{
        // Toon et al. (JGR 1989) Eqs 26-27, with Z = (B_bot - B_top) / (tau (gamma1 + gamma2)):
        //   source_up = pi (Zup_top - r Zdn_top - t Zup_bot),  source_dn = pi (Zdn_bot - r Zup_bot - t Zdn_top)
        // rewritten to prevent single precision issues:
        //   source_up = pi [B_top (1 - r - t) + (B_bot - B_top) (source_fac - t)]
        //   source_dn = pi [B_bot (1 - r - t) - (B_bot - B_top) (source_fac - t)]
        const Float dB_fac = (lev_source_bot - lev_source_top) * (source_fac - t_dif);
        *source_up = pi * (lev_source_top * abs_frac + dB_fac);
        *source_dn = pi * (lev_source_bot * abs_frac - dB_fac);
}



template<bool top_at_1> __global__
void lw_source_2stream_kernel(
        const int ncol, const int nlay,
        const Float* __restrict__ tau, const Float* __restrict__ ssa, const Float* __restrict__ g,
        const Float* __restrict__ sfc_emis, const Float* __restrict__ sfc_src,
        const Float* __restrict__ lay_source, const Float* __restrict__ lev_source,
        Float* __restrict__ r_dif, Float* __restrict__ t_dif,
        Float* __restrict__ source_up, Float* __restrict__ source_dn,
        Float* __restrict__ source_sfc, Float* __restrict__ albedo_sfc)
{
    const int icol = blockIdx.x*blockDim.x + threadIdx.x;

    if ( (icol < ncol) )
    {
        const Float pi = acos(Float(-1.));

        if (top_at_1)
        {
            for (int ilay=0; ilay<nlay; ++ilay)
            {

                Float gamma1, gamma2, abs_frac, source_fac;
                lw_2stream_function(icol, ilay,
                        ncol, nlay,
                        tau, ssa, g,
                        &gamma1, &gamma2,
                        r_dif, t_dif,
                        &abs_frac, &source_fac);

                const int idx_lay  = icol + ilay*ncol;
                const int idx_lev1 = icol + ilay*ncol;
                const int idx_lev2 = icol + (ilay+1)*ncol;

                // top_at_1: lev1 is the top of the layer, lev2 the bottom
                lw_source_2stream_function(
                        lev_source[idx_lev1], lev_source[idx_lev2],
                        t_dif[idx_lay], abs_frac, source_fac, pi,
                        &source_up[idx_lay], &source_dn[idx_lay]);
            }
        }
        else
        {
            for (int ilay=nlay-1; ilay>=0; --ilay)
            {
                Float gamma1, gamma2, abs_frac, source_fac;
                lw_2stream_function(icol, ilay,
                        ncol, nlay,
                        tau, ssa, g,
                        &gamma1, &gamma2,
                        r_dif, t_dif,
                        &abs_frac, &source_fac);

                const int idx_lay  = icol + ilay*ncol;
                const int idx_lev1 = icol + (ilay)*ncol;
                const int idx_lev2 = icol + (ilay+1)*ncol;

                // bottom-up: lev2 is the top of the layer, lev1 the bottom
                lw_source_2stream_function(
                        lev_source[idx_lev2], lev_source[idx_lev1],
                        t_dif[idx_lay], abs_frac, source_fac, pi,
                        &source_up[idx_lay], &source_dn[idx_lay]);
            }

        }
        source_sfc[icol] = pi * sfc_emis[icol] * sfc_src[icol];
        albedo_sfc[icol] = Float(1.) - sfc_emis[icol];
    }
}
