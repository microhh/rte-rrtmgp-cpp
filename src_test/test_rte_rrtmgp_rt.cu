/*
 * This file is a stand-alone executable developed for the
 * testing of the C++ interface to the RTE+RRTMGP radiation code.
 *
 * It is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This software is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this software.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <chrono>
#include <iomanip>
#include <sstream>
#include <cuda_profiler_api.h>

#include "toml.hpp"

#include "status.h"
#include "netcdf_interface.h"
#include "array.h"
#include "raytracer_kernels_sw.h"
#include "radiation_solver_rt.h"
#include "aerosol_optics_rt.h"
#include "raytracer_kernels_bw_sw.h"
#include "radiation_solver_bw.h"
#include "gas_concs.h"
#include "types.h"
#include "mem_pool_gpu.h"
#include "tilt_utils.h"


void read_and_set_vmr(
        const std::string& gas_name, const int n_col_x, const int n_col_y, const int n_lay,
        const Netcdf_handle& input_nc, Gas_concs& gas_concs)
{
    const std::string vmr_gas_name = "vmr_" + gas_name;

    if (input_nc.variable_exists(vmr_gas_name))
    {
        std::map<std::string, int> dims = input_nc.get_variable_dimensions(vmr_gas_name);
        const int n_dims = dims.size();

        if (n_dims == 0)
        {
            gas_concs.set_vmr(gas_name, input_nc.get_variable<Float>(vmr_gas_name));
        }
        else if (n_dims == 1)
        {
            if (dims.at("lay") == n_lay)
                gas_concs.set_vmr(gas_name,
                        Array<Float,1>(input_nc.get_variable<Float>(vmr_gas_name, {n_lay}), {n_lay}));
            else
                throw std::runtime_error("Illegal dimensions of gas \"" + gas_name + "\" in input");
        }
        else if (n_dims == 3)
        {
            if (dims.at("lay") == n_lay && dims.at("y") == n_col_y && dims.at("x") == n_col_x)
                gas_concs.set_vmr(gas_name,
                        Array<Float,2>(input_nc.get_variable<Float>(vmr_gas_name, {n_lay, n_col_y, n_col_x}), {n_col_x * n_col_y, n_lay}));
            else
                throw std::runtime_error("Illegal dimensions of gas \"" + gas_name + "\" in input");
        }
    }
    else
    {
        Status::print_warning("Gas \"" + gas_name + "\" not available in input file.");
    }
}

void read_and_set_aer(
        const std::string& aerosol_name, const int n_col_x, const int n_col_y, const int n_lay,
        const Netcdf_handle& input_nc, Aerosol_concs& aerosol_concs)
{
    if (input_nc.variable_exists(aerosol_name))
    {
        std::map<std::string, int> dims = input_nc.get_variable_dimensions(aerosol_name);
        const int n_dims = dims.size();

        if (n_dims == 1)
        {
            if (dims.at("lay") == n_lay)
                aerosol_concs.set_vmr(aerosol_name,
                        Array<Float,1>(input_nc.get_variable<Float>(aerosol_name, {n_lay}), {n_lay}));
            else
                throw std::runtime_error("Illegal dimensions of \"" + aerosol_name + "\" in input");
        }
        else if (n_dims == 3)
        {
            if (dims.at("lay") == n_lay && dims.at("y") == n_col_y && dims.at("x") == n_col_x)
                aerosol_concs.set_vmr(aerosol_name,
                        Array<Float,2>(input_nc.get_variable<Float>(aerosol_name, {n_lay, n_col_y, n_col_x}), {n_col_x * n_col_y, n_lay}));
            else
                throw std::runtime_error("Illegal dimensions of \"" + aerosol_name + "\" in input");
        }
        else
            throw std::runtime_error("Illegal dimensions of \"" + aerosol_name + "\" in input");
    }
    else
    {
        throw std::runtime_error("Aerosol type \"" + aerosol_name + "\" not available in input file.");
    }
}

void configure_memory_pool(int nlays, int ncols, int nchunks, int ngpts, int nbnds)
{
    /* Heuristic way to set up memory pool queues */
    std::map<std::size_t, std::size_t> pool_queues = {
        {64, 20},
        {128, 20},
        {256, 10},
        {512, 10},
        {1024, 5},
        {2048, 5},
        {nchunks * ngpts * sizeof(Float), 16},
        {nchunks * nbnds * sizeof(Float), 16},
        {(nlays + 1) * ncols * sizeof(Float), 14},
        {(nlays + 1) * nchunks * sizeof(Float), 10},
        {(nlays + 1) * nchunks * nbnds * sizeof(Float), 4},
        {(nlays + 1) * nchunks * ngpts * sizeof(int)/2, 6},
        {(nlays + 1) * nchunks * sizeof(Float), 18}
    };
    //outcomment, our own memory pool is not working yet for the RT version :(
    //#ifdef GPU_MEM_POOL
    //Memory_pool_gpu::init_instance(pool_queues);
    //#endif
}

struct nc_outvar
{
    std::string nc_name, long_name, units, solver;
    std::vector<std::string> dims;
    std::vector<int> offsets;
    const std::vector<Float>* data;

    nc_outvar(std::string nc_name, std::string long_name, std::string units, std::string solver,
           std::vector<std::string> dims, std::vector<int> offsets, const std::vector<Float>& data) :
           nc_name(nc_name), long_name(long_name), units(units), solver(solver),
           dims(dims), offsets(offsets), data(&data) {}
};

template<typename T>
T get_ini_value(const toml::value& ini_file, const std::string& group, const std::string& item)
{
    const T value = toml::find<T>(ini_file, group, item);
    std::cout << "[" << group << "]" << "[" << item << "] = " << value << std::endl;
    return value;
}


template<typename T>
T get_ini_value(const toml::value& ini_file, const std::string& group, const std::string& item, const T default_value)
{
    if (!ini_file.contains(group))
    {
        std::cout << "[" << group << "]" << "[" << item << "] = " << default_value << " (default, group not found)" << std::endl;
        return default_value;
    }
    auto ini_group = toml::find(ini_file, group);
    const T value = toml::find_or(ini_group, item, default_value);
    std::cout << "[" << group << "]" << "[" << item << "] = " << value << std::endl;
    return value;
}


void solve_radiation(int argc, char** argv)
{
    Status::print_message("###### Starting RTE+RRTMGP solver ######");

    // Read out the case name from the command line parameter.
    if (argc != 2)
    {
        const std::string error = "The solver takes exactly one argument, which is the case name";
        throw std::runtime_error(error);
    }
    const std::string case_name(argv[1]);

    const auto settings = toml::parse(case_name + ".ini");

    ////// READ INI FILE //////
    const bool switch_liquid_cloud_optics = get_ini_value<bool>(settings, "clouds", "liquid_cloud_optics", false);
    const bool switch_ice_cloud_optics    = get_ini_value<bool>(settings, "clouds", "ice_cloud_optics", false);
    const bool switch_delta_cloud         = get_ini_value<bool>(settings, "clouds", "delta_cloud", false);
    const bool switch_tilted_columns      = get_ini_value<bool>(settings, "clouds", "tilted_columns", false);

    // use mie scattering. Currently only for shortwave and only for liquid cloud droplets (requires ice_cloud_optics = false)
    const bool switch_cloud_mie           = get_ini_value<bool>(settings, "clouds", "cloud_mie", false);

    const bool switch_aerosol_optics      = get_ini_value<bool>(settings, "aerosols", "aerosol_optics", false);
    const bool switch_delta_aerosol       = get_ini_value<bool>(settings, "aerosols", "delta_aerosol", false);

    const bool switch_shortwave           = get_ini_value<bool>(settings, "shortwave", "shortwave", true);
    // compute and output ray tracer fluxes
    const bool switch_sw_raytracing       = get_ini_value<bool>(settings, "shortwave", "raytracing", true);
    // compute and output plane parallel 1D fluxes (two-stream)
    const bool switch_sw_plane_parallel   = get_ini_value<bool>(settings, "shortwave", "plane_parallel", true);
    // solve ray tracer in independent column mode
    bool switch_sw_independent_column     = get_ini_value<bool>(settings, "shortwave", "rt_independent_column", false);
    // only solve a single g-point and also output optical properties for that g-point. Defaults to -1 (broadband)
    const int sw_single_gpt               = get_ini_value<int>(settings, "shortwave", "single_gpt", 0);

    const bool switch_longwave            = get_ini_value<bool>(settings, "longwave", "longwave", true);
    // compute and output ray tracer fluxes
    const bool switch_lw_raytracing       = get_ini_value<bool>(settings, "longwave", "raytracing", true);
    // compute and output plane parallel 1D fluxes (two-stream or no-scattering solution)
    const bool switch_lw_plane_parallel   = get_ini_value<bool>(settings, "longwave", "plane_parallel", true);
    // enable scattering in longwave solver (only possible in ray tracer executable)
    const bool switch_lw_scattering       = get_ini_value<bool>(settings, "longwave", "scattering", false);
    // solve ray tracer in independent column mode
    bool switch_lw_independent_column     = get_ini_value<bool>(settings, "longwave", "rt_independent_column", false);
    // only solve a single g-point and also output optical properties for that g-point. Defaults to -1 (broadband)
    const int lw_single_gpt               = get_ini_value<int>(settings, "longwave", "single_gpt", 0);
    // minimum ratio between the lowest gaseous mean free path and the horizontal grid spacing at which ray tracer is still used. Set to 0. to use ray tracer for all g-points
    const Float min_mfp_grid_ratio        = get_ini_value<Float>(settings, "longwave", "min_mfp_grid_ratio", Float(1.0));

    const bool switch_bw_raytracing     = get_ini_value<bool>(settings, "backward", "bw_raytracing", true);
    // backward ray tracing of shortwave and/or longwave radiances (only if bw_raytracing is enabled)
    const bool switch_bw_shortwave      = switch_bw_raytracing && get_ini_value<bool>(settings, "backward", "shortwave", true);
    const bool switch_bw_longwave       = switch_bw_raytracing && get_ini_value<bool>(settings, "backward", "longwave", true);
    // read surface type from land_use_map variable and compute spectral albedo
    const bool switch_lu_albedo         = get_ini_value<bool>(settings, "backward", "lu_albedo", false);
    // solve visible bands and convert to XYZ tristimulus values
    const bool switch_image             = get_ini_value<bool>(settings, "backward", "image", true);
    // solve broadband radiances (shortwave, longwave always outputs broadband)
    const bool switch_broadband         = get_ini_value<bool>(settings, "backward", "broadband", false);
    // additionally output lw radiance in infrared 8-14 micron window
    const bool switch_window            = get_ini_value<bool>(settings, "backward", "infrared_window", false);
    // output additional cloud statistics for each camera pixel
    bool switch_cloud_cam         = get_ini_value<bool>(settings, "backward", "cloud_cam", false);

    // if >0, overwrite zenith angle from input netcdf file
    Float input_sza = get_ini_value<Float>(settings, "solar_angles", "sza", -1.0);
    // if >0, overwrite azimuth angle from input netcdf file
    Float input_azi = get_ini_value<Float>(settings, "solar_angles", "azi", -1.0);

    Camera camera;
    if (switch_bw_raytracing)
    {
        camera.fov = get_ini_value<Float>(settings, "camera", "cam_field_of_view", 80.);

        // camera type: (0) fish eye camera, (1) rectangular camera, (2) top-of-atmosphere upwelling radiances
        camera.cam_type = get_ini_value<int>(settings, "camera", "cam_type", 0);

        // x,y,z positions of virtual camera
        camera.position = {get_ini_value<Float>(settings, "camera", "cam_px", 0.),
                           get_ini_value<Float>(settings, "camera", "cam_py", 0.),
                           get_ini_value<Float>(settings, "camera", "cam_pz", 100.)};

        // width, height (pixels) of virtual camera or number of zenith and azimuth angles of fish camera
        camera.nx = get_ini_value<int>(settings, "camera", "cam_nx", 0);
        camera.ny = get_ini_value<int>(settings, "camera", "cam_ny", 0);

        // yaw, pitch and roll angles (degrees) of the virtual camera
        camera.setup_rotation_matrix(get_ini_value<Float>(settings, "camera", "cam_yaw", 0.),
                                     get_ini_value<Float>(settings, "camera", "cam_pitch", 0.),
                                     get_ini_value<Float>(settings, "camera", "cam_roll", 0.));
        camera.setup_normal_camera(camera);

        camera.npix = Int(camera.nx * camera.ny);
    }


    if (switch_shortwave && !(switch_sw_plane_parallel || switch_sw_raytracing))
    {
        std::string error = "With shortwave enabled, need to run shortwave plane parallel solver and/or ray tracer ";
        throw std::runtime_error(error);
    }

    if (switch_longwave && !(switch_lw_plane_parallel || switch_lw_raytracing))
    {
        std::string error = "With longwave enabled, need to run longwave plane parallel solver and/or ray tracer ";
        throw std::runtime_error(error);
    }

    if (switch_bw_raytracing && switch_tilted_columns)
    {
        std::string error = "Disable backward mode if tilted columns are switched on";
        throw std::runtime_error(error);
    }

    // read samples counts (if applicable)
    Int sw_photons_per_pixel;
    if (switch_sw_raytracing)
    {
        sw_photons_per_pixel = get_ini_value<Int>(settings, "shortwave", "samples", Int(256));
        if (Float(int(std::log2(Float(sw_photons_per_pixel)))) != std::log2(Float(sw_photons_per_pixel)))
        {
            std::string error = "number of photons per pixel should be a power of 2 ";
            throw std::runtime_error(error);
        }
    }

    Int bw_photons_per_pixel;
    if (switch_bw_raytracing)
        bw_photons_per_pixel = get_ini_value<Int>(settings, "backward", "samples", Int(1));

    Int lw_photon_power;
    Int lw_photon_count;
    if (switch_lw_raytracing)
    {
        lw_photon_power = get_ini_value<Int>(settings, "longwave", "samples", Int(22));
        lw_photon_count = Int(1) << lw_photon_power;
    }

    if (switch_bw_raytracing && !(switch_bw_shortwave || switch_bw_longwave))
    {
        Status::print_warning("Backward ray tracing enabled, but both backward shortwave and longwave are disabled");
    }

    if (switch_tilted_columns)
    {
        switch_sw_independent_column = true;
        switch_lw_independent_column = true;
    }

    if (switch_cloud_cam && !(switch_liquid_cloud_optics || switch_ice_cloud_optics))
        throw std::runtime_error("Enable cloud optics (liquid and/or ice) when cloud-cam is switch on!");

    if (switch_cloud_mie && switch_ice_cloud_optics)
    {
        std::string error = "Thou shall not use mie tables as long as ice optics are enabled";
        throw std::runtime_error(error);
    }

    if (switch_sw_raytracing)
        Status::print_message("Shortwave: using "+ std::to_string(sw_photons_per_pixel) + " rays per pixel per g-point");

    if (switch_lw_raytracing)
        Status::print_message("Longwave: using 2**"+std::to_string(lw_photon_power) + " ("+std::to_string(lw_photon_count) + ") rays per g-point");

    if (switch_bw_raytracing)
        Status::print_message("Backward: using "+ std::to_string(bw_photons_per_pixel) + " rays per pixel per g-point");

    ////// READ THE ATMOSPHERIC DATA //////
    Status::print_message("Reading atmospheric input data from NetCDF.");

    Netcdf_file input_nc(case_name + "_input.nc", Netcdf_mode::Read);

    const int n_col_x = input_nc.get_dimension_size("x");
    const int n_col_y = input_nc.get_dimension_size("y");
    const int n_col = n_col_x * n_col_y;
    const int n_lay = input_nc.get_dimension_size("lay");
    const int n_lev = input_nc.get_dimension_size("lev");

    const int n_z_in = input_nc.get_dimension_size("z");
    const int n_zh_in = input_nc.get_dimension_size("zh");

    // Number of vertical levels in the raytrace grid.
    // We add 1 layer on top, in which we add integrated optical properties between TOD and TOA,
    // unless the ray tracer extends until TOA.
    const int n_z = (n_z_in < n_lay) ? n_z_in+1 : n_z_in;

    Array<Float,1> grid_x(input_nc.get_variable<Float>("x", {n_col_x}), {n_col_x});
    Array<Float,1> grid_xh(input_nc.get_variable<Float>("xh", {n_col_x+1}), {n_col_x+1});
    Array<Float,1> grid_y(input_nc.get_variable<Float>("y", {n_col_y}), {n_col_y});
    Array<Float,1> grid_yh(input_nc.get_variable<Float>("yh", {n_col_y+1}), {n_col_y+1});
    Array<Float,1> grid_z(input_nc.get_variable<Float>("z", {n_z_in}), {n_z_in});
    Array<Float,1> z_lev(input_nc.get_variable<Float>("z_lev", {n_lev}), {n_lev});
    Array<Float,1> z_lay(input_nc.get_variable<Float>("z_lay", {n_lay}), {n_lay});

    const Vector<Float> grid_d = {grid_xh({2}) - grid_xh({1}), grid_yh({2}) - grid_yh({1}), grid_z({2}) - grid_z({1})};
    const Vector<int> kn_grid = {input_nc.get_variable<int>("ngrid_x"),
                                 input_nc.get_variable<int>("ngrid_y"),
                                 input_nc.get_variable<int>("ngrid_z")};


    // Read the atmospheric fields.
    Array<Float,2> p_lay(input_nc.get_variable<Float>("p_lay", {n_lay, n_col_y, n_col_x}), {n_col, n_lay});
    Array<Float,2> t_lay(input_nc.get_variable<Float>("t_lay", {n_lay, n_col_y, n_col_x}), {n_col, n_lay});
    Array<Float,2> p_lev(input_nc.get_variable<Float>("p_lev", {n_lev, n_col_y, n_col_x}), {n_col, n_lev});
    Array<Float,2> t_lev(input_nc.get_variable<Float>("t_lev", {n_lev, n_col_y, n_col_x}), {n_col, n_lev});

    if (input_nc.variable_exists("col_dry") && switch_tilted_columns)
    {
        std::string error = "col_dry is not supported in tica mode";
        throw std::runtime_error(error);

    }

    if (input_nc.variable_exists("tsi") && switch_tilted_columns)
    {
        std::string error = "tsi is overwritten in tica mode";
        throw std::runtime_error(error);

    }

    // read land use map if present, used for choosing between spectral and lambertian reflection and for spectral albedo
    // 0: water, 1: "grass", 2: "soil", 3: "concrete". Interpolating between 1 and 2 is currently possible
    Array<Float,1> land_use_map({n_col});
    if (input_nc.variable_exists("land_use_type") && switch_lu_albedo)
    {
        land_use_map = std::move(input_nc.get_variable<Float>("land_use_type", {n_col_y, n_col_x}));
    }
    else
    {
        // default to grass with some soil
        land_use_map.fill(Float(1.3));
    }

    // read surface scattering type if presents (0: lambertian, 1: purely specular, 2: specular with a small water-leaving lambertian fraction)
    // defaults to 0: lambertian
    Array<int,1> surface_scattering_type({n_col});
    if (input_nc.variable_exists("surface_scattering_type"))
    {
        surface_scattering_type = std::move(input_nc.get_variable<int>("surface_scattering_type", {n_col_y, n_col_x}));
    }
    else
    {
        surface_scattering_type.fill(0);
    }

    // read Cox-Munk mean square surface slope if present (sigma2 = 0.003 + 0.00512*U12, U12 in m/s);
    // only used for scattering types 1 and 2. Defaults to 0: flat surface
    Array<Float,1> surface_sigma2({n_col});
    if (input_nc.variable_exists("surface_sigma2"))
    {
        surface_sigma2 = std::move(input_nc.get_variable<Float>("surface_sigma2", {n_col_y, n_col_x}));
    }
    else
    {
        surface_sigma2.fill(Float(0.));
    }

    // Fetch the col_dry in case present.
    Array<Float,2> col_dry;
    if (input_nc.variable_exists("col_dry"))
    {
        col_dry.set_dims({n_col, n_lay});
        col_dry = std::move(input_nc.get_variable<Float>("col_dry", {n_lay, n_col_y, n_col_x}));
    }

    // Create container for the gas concentrations and read gases.
    Gas_concs gas_concs;

    read_and_set_vmr("h2o", n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("co2", n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("o3" , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("n2o", n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("co" , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("ch4", n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("o2" , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("n2" , n_col_x, n_col_y, n_lay, input_nc, gas_concs);

    read_and_set_vmr("ccl4"   , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("cfc11"  , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("cfc12"  , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("cfc22"  , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("hfc143a", n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("hfc125" , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("hfc23"  , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("hfc32"  , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("hfc134a", n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("cf4"    , n_col_x, n_col_y, n_lay, input_nc, gas_concs);
    read_and_set_vmr("no2"    , n_col_x, n_col_y, n_lay, input_nc, gas_concs);

    Array<Float,2> lwp;
    Array<Float,2> iwp;
    Array<Float,2> rel;
    Array<Float,2> dei;

    const bool switch_cloud_optics = switch_liquid_cloud_optics || switch_ice_cloud_optics;

    if (switch_liquid_cloud_optics)
    {
        lwp.set_dims({n_col, n_lay});
        lwp = std::move(input_nc.get_variable<Float>("lwp", {n_lay, n_col_y, n_col_x}));

        rel.set_dims({n_col, n_lay});
        rel = std::move(input_nc.get_variable<Float>("rel", {n_lay, n_col_y, n_col_x}));
    }

    if (switch_ice_cloud_optics)
    {
        iwp.set_dims({n_col, n_lay});
        iwp = std::move(input_nc.get_variable<Float>("iwp", {n_lay, n_col_y, n_col_x}));

        dei.set_dims({n_col, n_lay});
        dei = std::move(input_nc.get_variable<Float>("dei", {n_lay, n_col_y, n_col_x}));
    }

    Array<Float,2> rh;
    Aerosol_concs aerosol_concs;

    if (switch_aerosol_optics)
    {
        rh.set_dims({n_col, n_lay});
        rh = std::move(input_nc.get_variable<Float>("rh", {n_lay, n_col_y, n_col_x}));

        read_and_set_aer("aermr01", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr02", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr03", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr04", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr05", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr06", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr07", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr08", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr09", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr10", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
        read_and_set_aer("aermr11", n_col_x, n_col_y, n_lay, input_nc, aerosol_concs);
    }

    // Although mu0 and azi should be provided as arrays, ray tracer does not support variables solar angles yet. Currently, only first values of mu0 and azi are used.
    Array<Float,1> mu0({n_col});
    Array<Float,1> azi({n_col});

    mu0 = input_nc.get_variable<Float>("mu0", {n_col_y, n_col_x});
    azi = input_nc.get_variable<Float>("azi", {n_col_y, n_col_x});

    // overwrite mu0 and azi if solar angles are provided in ini
    if (input_sza >= 0)
        mu0.fill(cos(input_sza / Float(180.0) * M_PI));

    if (input_azi >= 0)
        azi.fill(input_azi / Float(180.0) * M_PI);

    // read spectral information
    int n_gpt_lw = 0;
    int n_bnd_lw = 0;
    int n_gpt_sw = 0;
    int n_bnd_sw = 0;
    if (switch_longwave || switch_bw_longwave)
    {
        Netcdf_file coef_nc_lw("coefficients_lw.nc", Netcdf_mode::Read);
        n_bnd_lw = std::max(coef_nc_lw.get_dimension_size("bnd"), n_bnd_lw);
        n_gpt_lw = std::max(coef_nc_lw.get_dimension_size("gpt"), n_gpt_lw);
    }
    if (switch_shortwave || switch_bw_shortwave)
    {
        Netcdf_file coef_nc_sw("coefficients_sw.nc", Netcdf_mode::Read);
        n_bnd_sw = std::max(coef_nc_sw.get_dimension_size("bnd"), n_bnd_sw);
        n_gpt_sw = std::max(coef_nc_sw.get_dimension_size("gpt"), n_gpt_sw);
    }

    // read boundary conditions
    Array<Float,2> alb_sfc;
    Array<Float,2> emis_sfc;
    Array<Float,1> t_sfc;

    if (switch_shortwave || switch_bw_shortwave)
    {
        alb_sfc.set_dims({n_bnd_sw, n_col});

        alb_sfc = input_nc.get_variable<Float>("alb_sfc", {n_col_y, n_col_x, n_bnd_sw});
    }

    if (switch_longwave || switch_bw_longwave)
    {
        emis_sfc.set_dims({n_bnd_lw, n_col});
        t_sfc.set_dims({n_col});

        emis_sfc = input_nc.get_variable<Float>("emis_sfc", {n_col_y, n_col_x, n_bnd_lw});
        t_sfc = input_nc.get_variable<Float>("t_sfc", {n_col_y, n_col_x});
    }

    ///// TILTED COLUMNS IF DESIRED /////
    Float tica_sza;
    Float tica_azi;
    if (switch_tilted_columns)
    {
        tica_sza = acos(mu0.v()[0]);
        tica_azi = azi.v()[0];

        std::vector<std::string> gas_names = {
            "h2o", "co2", "o3", "n2o", "co", "ch4", "o2", "n2", "ccl4", "cfc11",
            "cfc12", "cfc22", "hfc143a", "hfc125", "hfc23", "hfc32", "hfc134a",
            "cf4", "no2"
        };
        std::vector<std::string> aerosol_names = {
            "aermr01", "aermr02", "aermr03", "aermr04", "aermr05", "aermr06", "aermr07",
            "aermr08", "aermr09", "aermr10","aermr11"
        };

        for (const auto& aerosol_name : aerosol_names) {
            if (!aerosol_concs.exists(aerosol_name)) {
                continue;
            }
            const Array<Float,2>& gas = aerosol_concs.get_vmr(aerosol_name);
            if (gas.size() > 1) {
                if (gas.get_dims()[0] == 1){
                    aerosol_concs.set_vmr(aerosol_name, aerosol_concs.get_vmr(aerosol_name).subset({ {{1,n_col}, {1, n_lay}}} ));
                }
            }
        }

        Array<Float,1> xh;
        Array<Float,1> yh;
        Array<Float,1> zh;
        Array<Float,1> z;

        xh.set_dims({n_col_x+1});
        xh = std::move(input_nc.get_variable<Float>("xh", {n_col_x+1}));
        yh.set_dims({n_col_y+1});
        yh = std::move(input_nc.get_variable<Float>("yh", {n_col_y+1}));

        zh.set_dims({n_zh_in});
        zh = std::move(input_nc.get_variable<Float>("zh", {n_zh_in}));
        z.set_dims({n_z_in});
        z = std::move(input_nc.get_variable<Float>("z", {n_z_in}));

        Array<Float,2> t_lay_out = t_lay;
        Array<Float,2> t_lev_out = t_lev;
        Array<Float,2> p_lay_out = p_lay;
        Array<Float,2> p_lev_out = p_lev;
        Gas_concs gas_concs_out = gas_concs;
        Aerosol_concs aerosol_concs_out = aerosol_concs;
        Array<Float,2> rh_out = rh;

        Array<Float,2> lwp_out;
        lwp_out.set_dims({n_col, n_z_in});
        Array<Float,2> rel_out;
        rel_out.set_dims({n_col, n_z_in});
        Array<Float,2> iwp_out;
        iwp_out.set_dims({n_col, n_z_in});
        Array<Float,2> dei_out;
        dei_out.set_dims({n_col, n_z_in});

        tica_tilt(
            tica_sza, tica_azi,
            n_col_x, n_col_y, n_col,
            n_lay, n_lev, n_z_in, n_zh_in ,
            xh, yh, zh, z,
            p_lay, t_lay, p_lev, t_lev,
            lwp, iwp, rel, dei, rh,
            gas_concs, aerosol_concs,
            p_lay_out, t_lay_out, p_lev_out, t_lev_out,
            lwp_out, iwp_out, rel_out, dei_out, rh_out,
            gas_concs_out, aerosol_concs_out,
            gas_names, aerosol_names,
            switch_liquid_cloud_optics, switch_ice_cloud_optics, switch_aerosol_optics
        );

        lwp_out.expand_dims({n_col, n_lay});
        rel_out.expand_dims({n_col, n_lay});
        iwp_out.expand_dims({n_col, n_lay});
        dei_out.expand_dims({n_col, n_lay});

        lwp = lwp_out;
        rel = rel_out;
        iwp = iwp_out;
        dei = dei_out;

        if (switch_aerosol_optics)
        {
            rh_out.expand_dims({n_col, n_lay});
            rh  = rh_out;
            aerosol_concs = aerosol_concs_out;
        }

        p_lay = p_lay_out;
        p_lev = p_lev_out;
        t_lay = t_lay_out;
        t_lev = t_lev_out;
        gas_concs = gas_concs_out;

    }

    ////// CREATE THE OUTPUT FILE //////
    // Create the general dimensions and arrays.
    Status::print_message("Preparing NetCDF output file.");

    Netcdf_file output_nc(case_name + "_output.nc", Netcdf_mode::Create);

    output_nc.add_dimension("x", n_col_x);
    output_nc.add_dimension("y", n_col_y);
    output_nc.add_dimension("z", n_z_in);
    output_nc.add_dimension("lay", n_lay);
    output_nc.add_dimension("lev", n_lev);

    Netcdf_group nc_grp_forward;
    Netcdf_group nc_grp_backward;
    Netcdf_group nc_grp_planeparallel;
    Netcdf_group nc_grp_optics;

    if ((switch_shortwave && switch_sw_raytracing) || (switch_longwave && switch_lw_raytracing))
        nc_grp_forward = output_nc.add_group("rt_forward");

    if (switch_bw_raytracing)
        nc_grp_backward = output_nc.add_group("rt_backward");

    if ((switch_shortwave && switch_sw_plane_parallel) || (switch_longwave && switch_lw_plane_parallel))
        nc_grp_planeparallel = output_nc.add_group("plane_parallel");

    if ((switch_shortwave && (sw_single_gpt > 0)) || (switch_longwave && (lw_single_gpt > 0)))
        nc_grp_optics = output_nc.add_group("optical_properties");

    auto nc_x = output_nc.add_variable<Float>("x", {"x"});
    auto nc_y = output_nc.add_variable<Float>("y", {"y"});
    auto nc_z = output_nc.add_variable<Float>("z", {"z"});
    nc_x.insert(grid_x.v(), {0});
    nc_y.insert(grid_y.v(), {0});
    nc_z.insert(grid_z.v(), {0});

    auto nc_play = output_nc.add_variable<Float>("p_lay", {"lay", "y", "x"});
    auto nc_plev = output_nc.add_variable<Float>("p_lev", {"lev", "y", "x"});
    auto nc_zlev = output_nc.add_variable<Float>("lev", {"lev"});
    auto nc_zlay = output_nc.add_variable<Float>("lay", {"lay"});

    nc_play.insert(p_lay.v(), {0, 0, 0});
    nc_plev.insert(p_lev.v(), {0, 0, 0});
    nc_zlev.insert(z_lev.v(), {0});
    nc_zlay.insert(z_lay.v(), {0});

    auto nc_mu0 = output_nc.add_variable<Float>("sza");
    auto nc_azi = output_nc.add_variable<Float>("azi");

    nc_mu0.insert(acos(mu0({1}))/M_PI * Float(180.), {0});
    nc_azi.insert(azi({1})/M_PI * Float(180.), {0});

    if (switch_longwave || switch_bw_longwave)
        Netcdf_file coef_nc_lw("coefficients_lw.nc", Netcdf_mode::Read);

    if (switch_shortwave || switch_bw_shortwave)
        Netcdf_file coef_nc_sw("coefficients_sw.nc", Netcdf_mode::Read);

    ////// COPY MOST VARIABLES TO GPU //////
    Array_gpu<Float,2> p_lay_gpu(p_lay);
    Array_gpu<Float,2> p_lev_gpu(p_lev);
    Array_gpu<Float,2> t_lay_gpu(t_lay);
    Array_gpu<Float,2> t_lev_gpu(t_lev);
    Array_gpu<Float,2> col_dry_gpu(col_dry);
    Array_gpu<Float,1> t_sfc_gpu(t_sfc);
    Array_gpu<Float,2> emis_sfc_gpu(emis_sfc);
    Array_gpu<Float,2> lwp_gpu(lwp);
    Array_gpu<Float,2> iwp_gpu(iwp);
    Array_gpu<Float,2> rel_gpu(rel);
    Array_gpu<Float,2> dei_gpu(dei);
    Array_gpu<Float,2> rh_gpu(rh);

    Array_gpu<Float,2> alb_sfc_gpu(alb_sfc);
    Array_gpu<Float,1> mu0_gpu(mu0);
    Array_gpu<Float,1> azi_gpu(azi);

    Array_gpu<Float,1> z_lev_gpu(z_lev);
    Array_gpu<Float,1> land_use_map_gpu(land_use_map);
    Array_gpu<int,1> surface_scattering_type_gpu(surface_scattering_type);
    Array_gpu<Float,1> surface_sigma2_gpu(surface_sigma2);

    Gas_concs_gpu gas_concs_gpu(gas_concs);

    Aerosol_concs_gpu aerosol_concs_gpu(aerosol_concs);

    ////// RUN THE LONGWAVE SOLVER //////
    if (switch_longwave)
    {
        // Initialize the solver.
        Status::print_message("Initializing the longwave solver.");
        Radiation_solver_longwave rad_lw(gas_concs_gpu, "coefficients_lw.nc", "cloud_coefficients_lw.nc", "aerosol_optics_lw.nc");
        rad_lw.set_rng_seed(get_ini_value<Int>(settings, "longwave", "rng_seed", Int(0)));

        // Create output arrays.
        Array_gpu<Float,2> lw_tau_tot;
        Array_gpu<Float,2> lw_ssa_tot;
        Array_gpu<Float,2> lw_asy_tot;
        Array_gpu<Float,2> lw_tau_cld;
        Array_gpu<Float,2> lw_ssa_cld;
        Array_gpu<Float,2> lw_asy_cld;
        Array_gpu<Float,2> lw_tau_aer;
        Array_gpu<Float,2> lw_ssa_aer;
        Array_gpu<Float,2> lw_asy_aer;
        Array_gpu<Float,2> lay_source;
        Array_gpu<Float,2> lev_source;
        Array_gpu<Float,1> sfc_source;

        if (lw_single_gpt > 0)
        {
            lw_tau_tot    .set_dims({n_col, n_lay});
            lw_tau_cld    .set_dims({n_col, n_lay});
            lw_tau_aer    .set_dims({n_col, n_lay});
            if (switch_lw_scattering)
            {
                lw_ssa_tot    .set_dims({n_col, n_lay});
                lw_asy_tot    .set_dims({n_col, n_lay});
                lw_ssa_cld    .set_dims({n_col, n_lay});
                lw_asy_cld    .set_dims({n_col, n_lay});
                lw_ssa_aer    .set_dims({n_col, n_lay});
                lw_asy_aer    .set_dims({n_col, n_lay});
            }
            lay_source    .set_dims({n_col, n_lay});
            lev_source    .set_dims({n_col, n_lev});
            sfc_source    .set_dims({n_col});
        }

        Array_gpu<Float,2> lw_flux_up;
        Array_gpu<Float,2> lw_flux_dn;
        Array_gpu<Float,2> lw_flux_net;

        if (switch_lw_plane_parallel)
        {
            lw_flux_up .set_dims({n_col, n_lev});
            lw_flux_dn .set_dims({n_col, n_lev});
            lw_flux_net.set_dims({n_col, n_lev});
        }

        Array_gpu<Float,2> rt_flux_tod_up;
        Array_gpu<Float,2> rt_flux_tod_dn;
        Array_gpu<Float,2> rt_flux_sfc_up;
        Array_gpu<Float,2> rt_flux_sfc_dn;
        Array_gpu<Float,3> rt_flux_abs;

        if (switch_lw_raytracing)
        {
            rt_flux_tod_up.set_dims({n_col_x, n_col_y});
            rt_flux_tod_dn.set_dims({n_col_x, n_col_y});
            rt_flux_sfc_up.set_dims({n_col_x, n_col_y});
            rt_flux_sfc_dn.set_dims({n_col_x, n_col_y});
            rt_flux_abs   .set_dims({n_col_x, n_col_y, n_zh_in});
        }

        // Solve the radiation.
        Status::print_message("Solving the longwave radiation.");

        auto run_solver = [&]()
        {
            const Vector<int> grid_cells = {n_col_x, n_col_y, n_z_in};

            cudaDeviceSynchronize();
            cudaEvent_t start;
            cudaEvent_t stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);

            cudaEventRecord(start, 0);

            rad_lw.solve_gpu(
                    switch_lw_raytracing,
                    switch_lw_plane_parallel,
                    switch_cloud_optics,
                    switch_aerosol_optics,
                    switch_delta_cloud,
                    switch_delta_aerosol,
                    switch_lw_scattering,
                    switch_lw_independent_column,
                    lw_single_gpt,
                    min_mfp_grid_ratio,
                    lw_photon_count,
                    grid_cells,
                    grid_d,
                    kn_grid,
                    z_lev,
                    gas_concs_gpu,
                    aerosol_concs_gpu,
                    p_lay_gpu, p_lev_gpu,
                    t_lay_gpu, t_lev_gpu,
                    col_dry_gpu,
                    t_sfc_gpu, emis_sfc_gpu,
                    lwp_gpu, iwp_gpu,
                    rel_gpu, dei_gpu, rh_gpu,
                    lw_tau_tot, lw_ssa_tot, lw_asy_tot,
                    lw_tau_cld, lw_ssa_cld, lw_asy_cld,
                    lw_tau_aer, lw_ssa_aer, lw_asy_aer,
                    lay_source, lev_source, sfc_source,
                    lw_flux_up, lw_flux_dn, lw_flux_net,
                    rt_flux_tod_up, rt_flux_tod_dn, rt_flux_sfc_up,
                    rt_flux_sfc_dn, rt_flux_abs);

            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            float duration = 0.f;
            cudaEventElapsedTime(&duration, start, stop);

            cudaEventDestroy(start);
            cudaEventDestroy(stop);

            Status::print_message("Duration longwave solver: " + std::to_string(duration) + " (ms)");
        };

        // Tuning step;
        run_solver();

        //// Store the output.
        Status::print_message("Storing the longwave output.");
        Array<Float,2> lw_tau_tot_cpu(lw_tau_tot);
        Array<Float,2> lw_tau_cld_cpu(lw_tau_cld);
        Array<Float,2> lw_tau_aer_cpu(lw_tau_aer);
        Array<Float,2> lw_ssa_tot_cpu;
        Array<Float,2> lw_asy_tot_cpu;
        Array<Float,2> lw_ssa_cld_cpu;
        Array<Float,2> lw_asy_cld_cpu;
        Array<Float,2> lw_ssa_aer_cpu;
        Array<Float,2> lw_asy_aer_cpu;
        if (switch_lw_scattering)
        {
            lw_ssa_tot_cpu = lw_ssa_tot;
            lw_asy_tot_cpu = lw_asy_tot;
            lw_ssa_cld_cpu = lw_ssa_cld;
            lw_asy_cld_cpu = lw_asy_cld;
            lw_ssa_aer_cpu = lw_ssa_aer;
            lw_asy_aer_cpu = lw_asy_aer;
        }
        Array<Float,2> lay_source_cpu(lay_source);
        Array<Float,1> sfc_source_cpu(sfc_source);
        Array<Float,2> lev_source_cpu(lev_source);
        Array<Float,2> lw_flux_up_cpu(lw_flux_up);
        Array<Float,2> lw_flux_dn_cpu(lw_flux_dn);
        Array<Float,2> lw_flux_net_cpu(lw_flux_net);

        Array<Float,2> rt_flux_tod_up_cpu(rt_flux_tod_up);
        Array<Float,2> rt_flux_tod_dn_cpu(rt_flux_tod_dn);
        Array<Float,2> rt_flux_sfc_up_cpu(rt_flux_sfc_up);
        Array<Float,2> rt_flux_sfc_dn_cpu(rt_flux_sfc_dn);
        Array<Float,3> rt_flux_abs_cpu(rt_flux_abs);

        if (lw_single_gpt > 0)
        {
            const std::string gpt = std::to_string(lw_single_gpt);

            std::vector<nc_outvar> optics_vars;
            if (!switch_lw_scattering)
            {
                optics_vars =
                {
                    nc_outvar{"lw_tau_tot", "Total optical depth at g-point "                  + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_tau_tot_cpu.v()},
                    nc_outvar{"lw_tau_cld", "Cloud optical depth at g-point "                  + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_tau_cld_cpu.v()},
                    nc_outvar{"lw_tau_aer", "Aerosol optical depth at g-point "                + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_tau_aer_cpu.v()},
                    nc_outvar{"source_lay", "Layer source at g-point "                         + gpt, "W m-2 sr-1", "", {"lay","y","x"}, {0,0,0}, lay_source_cpu.v()},
                    nc_outvar{"source_lev", "Level source at g-point "                         + gpt, "W m-2 sr-1", "", {"lev","y","x"}, {0,0,0}, lev_source_cpu.v()},
                    nc_outvar{"source_sfc", "Surface source at at g-point "                    + gpt, "W m-2 sr-1", "", {"y","x"},       {0,0},   sfc_source_cpu.v()},
                };
            }
            else
            {
                optics_vars =
                {
                    nc_outvar{"lw_tau_tot", "Total optical depth at g-point "                  + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_tau_tot_cpu.v()},
                    nc_outvar{"lw_ssa_tot", "Total single scattering albedo at g-point "       + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_ssa_tot_cpu.v()},
                    nc_outvar{"lw_asy_tot", "Total asymmetry parameter at g-point"             + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_asy_tot_cpu.v()},
                    nc_outvar{"lw_tau_cld", "Cloud optical depth at g-point "                  + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_tau_cld_cpu.v()},
                    nc_outvar{"lw_ssa_cld", "Cloud single scattering albedo at g-point "       + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_ssa_cld_cpu.v()},
                    nc_outvar{"lw_asy_cld", "Cloud asymmetry parameter at g-point "            + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_asy_cld_cpu.v()},
                    nc_outvar{"lw_tau_aer", "Aerosol optical depth at g-point "                + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_tau_aer_cpu.v()},
                    nc_outvar{"lw_ssa_aer", "Aerosol single scattering albedo at g-point "     + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_ssa_aer_cpu.v()},
                    nc_outvar{"lw_asy_aer", "Aerosol asymmetry parameter at g-point "          + gpt, "-", "", {"lay","y","x"}, {0,0,0}, lw_asy_aer_cpu.v()},
                    nc_outvar{"source_lay", "Layer source at g-point "                         + gpt, "W m-2 sr-1", "", {"lay","y","x"}, {0,0,0}, lay_source_cpu.v()},
                    nc_outvar{"source_lev", "Level source at g-point "                         + gpt, "W m-2 sr-1", "", {"lev","y","x"}, {0,0,0}, lev_source_cpu.v()},
                    nc_outvar{"source_sfc", "Surface source at at g-point "                    + gpt, "W m-2 sr-1", "", {"y","x"},       {0,0},   sfc_source_cpu.v()},
                };
            }

            for (const auto& fv : optics_vars)
            {
                auto nc_var = nc_grp_optics.add_variable<Float>(fv.nc_name, fv.dims);
                nc_var.insert(*fv.data, fv.offsets);
                nc_var.add_attribute("long_name", fv.long_name);
                nc_var.add_attribute("units",     fv.units);
            }
        }

        std::string gpt_suffix = lw_single_gpt > 0 ? " (g-point "+std::to_string(lw_single_gpt)+")" : " (broadband)";

        if (switch_lw_plane_parallel)
        {
            std::string solver = switch_lw_scattering ? "Two-stream solver" : "No-scattering solver";

            const std::vector<nc_outvar> flux_vars =
            {
                nc_outvar{"lw_flux_up",  "Upwelling longwave fluxes" + gpt_suffix, "W m-2", solver, {"lev","y","x"}, {0,0,0}, lw_flux_up_cpu .v()},
                nc_outvar{"lw_flux_dn",  "Downwelling longwave fluxes" + gpt_suffix, "W m-2", solver, {"lev","y","x"}, {0,0,0}, lw_flux_dn_cpu .v()},
                nc_outvar{"lw_flux_net", "Net longwave fluxes" + gpt_suffix, "W m-2", solver, {"lev","y","x"}, {0,0,0}, lw_flux_net_cpu.v()},
            };

            for (const auto& fv : flux_vars)
            {
                auto nc_var = nc_grp_planeparallel.add_variable<Float>(fv.nc_name, fv.dims);
                nc_var.insert(*fv.data, fv.offsets);
                nc_var.add_attribute("long_name", fv.long_name);
                nc_var.add_attribute("units",     fv.units);
                nc_var.add_attribute("solver", fv.solver);
            }
        }
        if (switch_lw_raytracing)
        {
            const std::vector<nc_outvar> flux_vars =
            {
                nc_outvar{"lw_flux_tod_up", "Upwelling longwave top-of-domain fluxes" + gpt_suffix, "W m-2", "Monte Carlo ray tracer", {"y","x"},     {0,0},   rt_flux_tod_up_cpu.v()},
                nc_outvar{"lw_flux_tod_dn", "Downwelling longwave top-of-domain fluxes" + gpt_suffix, "W m-2", "Monte Carlo ray tracer", {"y","x"},     {0,0},   rt_flux_tod_dn_cpu.v()},
                nc_outvar{"lw_flux_sfc_up", "Upwelling longwave surface fluxes" + gpt_suffix, "W m-2", "Monte Carlo ray tracer", {"y","x"},     {0,0},   rt_flux_sfc_up_cpu.v()},
                nc_outvar{"lw_flux_sfc_dn", "Downwelling longwave surface fluxes" + gpt_suffix, "W m-2", "Monte Carlo ray tracer", {"y","x"},     {0,0},   rt_flux_sfc_dn_cpu.v()},
                nc_outvar{"lw_flux_abs",    "Absorbed longwave fluxes" + gpt_suffix, "W m-3", "Monte Carlo ray tracer", {"z","y","x"}, {0,0,0}, rt_flux_abs_cpu.v()},
            };
            for (const auto& fv : flux_vars)
            {
                auto nc_var = nc_grp_forward.add_variable<Float>(fv.nc_name, fv.dims);
                nc_var.insert(*fv.data, fv.offsets);
                nc_var.add_attribute("long_name", fv.long_name);
                nc_var.add_attribute("units",     fv.units);
                nc_var.add_attribute("solver", fv.solver);
            }
        }
    }

    ////// RUN THE SHORTWAVE SOLVER //////
    if (switch_shortwave)
    {
        // Initialize the solver.
        Status::print_message("Initializing the shortwave solver.");

        Radiation_solver_shortwave rad_sw(gas_concs_gpu, "coefficients_sw.nc", "cloud_coefficients_sw.nc", "aerosol_optics_sw.nc");
        rad_sw.set_rng_seed(get_ini_value<Int>(settings, "shortwave", "rng_seed", Int(0)));

        Array<Float,1> tsi_scaling({n_col});
        if (input_nc.variable_exists("tsi"))
        {
            Array<Float,1> tsi(input_nc.get_variable<Float>("tsi", {n_col_y, n_col_x}), {n_col});
            const Float tsi_ref = rad_sw.get_tsi_gpu();
            for (int icol=1; icol<=n_col; ++icol)
                tsi_scaling({icol}) = tsi({icol}) / tsi_ref;
        }
        else if (input_nc.variable_exists("tsi_scaling"))
        {
            Float tsi_scaling_in = input_nc.get_variable<Float>("tsi_scaling");
            tsi_scaling.fill(tsi_scaling_in);
        }
        else
        {
            tsi_scaling.fill(Float(1.));
        }

        //load Mie LUT first
        if (switch_cloud_mie)
        {
            rad_sw.load_mie_tables("mie_lut_broadband.nc");
        }

        if (switch_tilted_columns)
        {
            tsi_scaling.fill(std::cos(tica_sza));

            mu0.fill(1.0);
            azi.fill(0.0);
        }

        // Create output arrays.
        Array_gpu<Float,2> sw_tau_tot;
        Array_gpu<Float,2> sw_ssa_tot;
        Array_gpu<Float,2> sw_asy_tot;
        Array_gpu<Float,2> sw_tau_cld;
        Array_gpu<Float,2> sw_ssa_cld;
        Array_gpu<Float,2> sw_asy_cld;
        Array_gpu<Float,2> sw_tau_aer;
        Array_gpu<Float,2> sw_ssa_aer;
        Array_gpu<Float,2> sw_asy_aer;

        if (sw_single_gpt > 0)
        {
            sw_tau_tot    .set_dims({n_col, n_lay});
            sw_ssa_tot    .set_dims({n_col, n_lay});
            sw_asy_tot    .set_dims({n_col, n_lay});
            sw_tau_cld    .set_dims({n_col, n_lay});
            sw_ssa_cld    .set_dims({n_col, n_lay});
            sw_asy_cld    .set_dims({n_col, n_lay});
            sw_tau_aer    .set_dims({n_col, n_lay});
            sw_ssa_aer    .set_dims({n_col, n_lay});
            sw_asy_aer    .set_dims({n_col, n_lay});
        }

        Array_gpu<Float,2> sw_flux_up;
        Array_gpu<Float,2> sw_flux_dn;
        Array_gpu<Float,2> sw_flux_dn_dir;
        Array_gpu<Float,2> sw_flux_net;

        Array_gpu<Float,2> rt_flux_tod_up;
        Array_gpu<Float,2> rt_flux_sfc_dir;
        Array_gpu<Float,2> rt_flux_sfc_dif;
        Array_gpu<Float,2> rt_flux_sfc_up;
        Array_gpu<Float,3> rt_flux_abs_dir;
        Array_gpu<Float,3> rt_flux_abs_dif;


        if(switch_sw_plane_parallel)
        {
            sw_flux_up    .set_dims({n_col, n_lev});
            sw_flux_dn    .set_dims({n_col, n_lev});
            sw_flux_dn_dir.set_dims({n_col, n_lev});
            sw_flux_net   .set_dims({n_col, n_lev});
        }

        if (switch_sw_raytracing)
        {
            rt_flux_tod_up .set_dims({n_col_x, n_col_y});
            rt_flux_sfc_dir.set_dims({n_col_x, n_col_y});
            rt_flux_sfc_dif.set_dims({n_col_x, n_col_y});
            rt_flux_sfc_up .set_dims({n_col_x, n_col_y});
            rt_flux_abs_dir.set_dims({n_col_x, n_col_y, n_z});
            rt_flux_abs_dif.set_dims({n_col_x, n_col_y, n_z});
        }

        Array_gpu<Float,1> tsi_scaling_gpu(tsi_scaling);

        // Solve the radiation.
        Status::print_message("Solving the shortwave radiation.");

        auto run_solver = [&]()
        {
            const Vector<int> grid_cells = {n_col_x, n_col_y, n_z};

            cudaDeviceSynchronize();
            cudaEvent_t start;
            cudaEvent_t stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);

            cudaEventRecord(start, 0);

            rad_sw.solve_gpu(
                    switch_sw_raytracing,
                    switch_sw_plane_parallel,
                    switch_sw_independent_column,
                    switch_cloud_optics,
                    switch_cloud_mie,
                    switch_aerosol_optics,
                    switch_delta_cloud,
                    switch_delta_aerosol,
                    switch_tilted_columns,
                    sw_single_gpt,
                    sw_photons_per_pixel,
                    grid_cells,
                    grid_d,
                    kn_grid,
                    z_lev,
                    gas_concs_gpu,
                    p_lay_gpu, p_lev_gpu,
                    t_lay_gpu, t_lev_gpu,
                    col_dry_gpu,
                    alb_sfc_gpu,
                    surface_scattering_type_gpu,
                    surface_sigma2_gpu,
                    tsi_scaling_gpu, mu0_gpu, azi_gpu,
                    lwp_gpu, iwp_gpu,
                    rel_gpu, dei_gpu,
                    rh,
                    aerosol_concs_gpu,
                    sw_tau_tot, sw_ssa_tot, sw_asy_tot,
                    sw_tau_cld, sw_ssa_cld, sw_asy_cld,
                    sw_tau_aer, sw_ssa_aer, sw_asy_aer,
                    sw_flux_up, sw_flux_dn,
                    sw_flux_dn_dir, sw_flux_net,
                    rt_flux_tod_up,
                    rt_flux_sfc_dir,
                    rt_flux_sfc_dif,
                    rt_flux_sfc_up,
                    rt_flux_abs_dir,
                    rt_flux_abs_dif);

            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            float duration = 0.f;
            cudaEventElapsedTime(&duration, start, stop);

            cudaEventDestroy(start);
            cudaEventDestroy(stop);

            Status::print_message("Duration shortwave solver: " + std::to_string(duration) + " (ms)");
        };

        // Tuning step;
        run_solver();

        // Store the output.
        Status::print_message("Storing the shortwave output.");
        Array<Float,2> sw_tau_tot_cpu(sw_tau_tot);
        Array<Float,2> sw_ssa_tot_cpu(sw_ssa_tot);
        Array<Float,2> sw_asy_tot_cpu(sw_asy_tot);
        Array<Float,2> sw_tau_cld_cpu(sw_tau_cld);
        Array<Float,2> sw_ssa_cld_cpu(sw_ssa_cld);
        Array<Float,2> sw_asy_cld_cpu(sw_asy_cld);
        Array<Float,2> sw_tau_aer_cpu(sw_tau_aer);
        Array<Float,2> sw_ssa_aer_cpu(sw_ssa_aer);
        Array<Float,2> sw_asy_aer_cpu(sw_asy_aer);

        Array<Float,2> sw_flux_up_cpu(sw_flux_up);
        Array<Float,2> sw_flux_dn_cpu(sw_flux_dn);
        Array<Float,2> sw_flux_dn_dir_cpu(sw_flux_dn_dir);
        Array<Float,2> sw_flux_net_cpu(sw_flux_net);

        Array<Float,2> rt_flux_tod_up_cpu(rt_flux_tod_up);
        Array<Float,2> rt_flux_sfc_dir_cpu(rt_flux_sfc_dir);
        Array<Float,2> rt_flux_sfc_dif_cpu(rt_flux_sfc_dif);
        Array<Float,2> rt_flux_sfc_up_cpu(rt_flux_sfc_up);
        Array<Float,3> rt_flux_abs_dir_cpu(rt_flux_abs_dir);
        Array<Float,3> rt_flux_abs_dif_cpu(rt_flux_abs_dif);

        if (sw_single_gpt > 0)
        {
            const std::string gpt = std::to_string(sw_single_gpt);
            const std::vector<nc_outvar> optics_vars =
            {
                nc_outvar{"sw_tau_tot", "Total optical depth at g-point "                  + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_tau_tot_cpu.v()},
                nc_outvar{"sw_ssa_tot", "Total single scattering albedo at g-point "       + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_ssa_tot_cpu.v()},
                nc_outvar{"sw_asy_tot", "Total asymmetry parameter at g-point"             + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_asy_tot_cpu.v()},
                nc_outvar{"sw_tau_cld", "Cloud optical depth at g-point "                  + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_tau_cld_cpu.v()},
                nc_outvar{"sw_ssa_cld", "Cloud single scattering albedo at g-point "       + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_ssa_cld_cpu.v()},
                nc_outvar{"sw_asy_cld", "Cloud asymmetry parameter at g-point "            + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_asy_cld_cpu.v()},
                nc_outvar{"sw_tau_aer", "Aerosol optical depth at g-point "                + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_tau_aer_cpu.v()},
                nc_outvar{"sw_ssa_aer", "Aerosol single scattering albedo at g-point "     + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_ssa_aer_cpu.v()},
                nc_outvar{"sw_asy_aer", "Aerosol asymmetry parameter at g-point "          + gpt, "-", "", {"lay","y","x"}, {0,0,0}, sw_asy_aer_cpu.v()},
            };
            for (const auto& fv : optics_vars)
            {
                auto nc_var = nc_grp_optics.add_variable<Float>(fv.nc_name, fv.dims);
                nc_var.insert(*fv.data, fv.offsets);
                nc_var.add_attribute("long_name", fv.long_name);
                nc_var.add_attribute("units",     fv.units);
            }
        }

        if (switch_sw_plane_parallel)
        {
            std::string gpt_suffix = sw_single_gpt > 0 ? " (g-point "+std::to_string(sw_single_gpt)+")" : " (broadband)";

            const std::vector<nc_outvar> flux_vars =
            {
                nc_outvar{"sw_flux_up",     "Upwelling shortwave fluxes" + gpt_suffix, "W m-2", "Two-stream solver", {"lev","y","x"}, {0,0,0}, sw_flux_up_cpu    .v()},
                nc_outvar{"sw_flux_dn",     "Downwelling shortwave fluxes" + gpt_suffix, "W m-2", "Two-stream solver", {"lev","y","x"}, {0,0,0}, sw_flux_dn_cpu    .v()},
                nc_outvar{"sw_flux_dn_dir", "Downwelling direct shortwave fluxes" + gpt_suffix, "W m-2", "Two-stream solver", {"lev","y","x"}, {0,0,0}, sw_flux_dn_dir_cpu.v()},
                nc_outvar{"sw_flux_net",    "Net shortwave fluxes" + gpt_suffix,                "W m-2", "Two-stream solver", {"lev","y","x"}, {0,0,0}, sw_flux_net_cpu   .v()},
            };

            for (const auto& fv : flux_vars)
            {
                auto nc_var = nc_grp_planeparallel.add_variable<Float>(fv.nc_name, fv.dims);
                nc_var.insert(*fv.data, fv.offsets);
                nc_var.add_attribute("long_name", fv.long_name);
                nc_var.add_attribute("units",     fv.units);
                nc_var.add_attribute("solver", fv.solver);
            }
        }

        if (switch_sw_raytracing)
        {
            std::string gpt_suffix = sw_single_gpt > 0 ? " (g-point "+std::to_string(sw_single_gpt)+")" : " (broadband)";

            const std::vector<nc_outvar> flux_vars =
            {
                nc_outvar{"sw_flux_tod_up",  "Upwelling shortwave top-of-domain fluxes"     + gpt_suffix, "W m-2", "Monte Carlo ray tracer", {"y","x"}, {0,0},   rt_flux_tod_up_cpu .v()},
                nc_outvar{"sw_flux_sfc_dir", "Downwelling direct shortwave surface fluxes"  + gpt_suffix, "W m-2", "Monte Carlo ray tracer", {"y","x"}, {0,0},   rt_flux_sfc_dir_cpu.v()},
                nc_outvar{"sw_flux_sfc_dif", "Downwelling diffuse shortwave surface fluxes" + gpt_suffix, "W m-2", "Monte Carlo ray tracer", {"y","x"}, {0,0},   rt_flux_sfc_dif_cpu.v()},
                nc_outvar{"sw_flux_sfc_up",  "Upwelling shortwave surface fluxes"           + gpt_suffix, "W m-2", "Monte Carlo ray tracer", {"y","x"}, {0,0},   rt_flux_sfc_up_cpu .v()},
                nc_outvar{"sw_flux_abs_dir", "Absorbed direct shortwave fluxes"             + gpt_suffix, "W m-3", "Monte Carlo ray tracer", {"z","y","x"}, {0,0,0}, rt_flux_abs_dir_cpu.v()},
                nc_outvar{"sw_flux_abs_dif", "Absorbed diffuse shortwave fluxes"            + gpt_suffix, "W m-3", "Monte Carlo ray tracer", {"z","y","x"}, {0,0,0}, rt_flux_abs_dif_cpu.v()},
            };

            for (const auto& fv : flux_vars)
            {
                auto nc_var = nc_grp_forward.add_variable<Float>(fv.nc_name, fv.dims);
                nc_var.insert(*fv.data, fv.offsets);
                nc_var.add_attribute("long_name", fv.long_name);
                nc_var.add_attribute("units",     fv.units);
                nc_var.add_attribute("solver",    fv.solver);
            }
        }
    }

    ////// RUN THE BACKWARD SOLVER //////
    if (switch_bw_raytracing)
    {
        nc_grp_backward.add_dimension("px", camera.nx);
        nc_grp_backward.add_dimension("py", camera.ny);
    }

    if (switch_bw_shortwave)
    {
         // Initialize the solver.
        Status::print_message("Initializing the shortwave backward solver.");

        Radiation_solver_bw_shortwave rad_sw(gas_concs_gpu, "coefficients_sw.nc", "cloud_coefficients_sw.nc","aerosol_optics_sw.nc");
        rad_sw.set_rng_seed(get_ini_value<Int>(settings, "backward", "sw_rng_seed", Int(0)));

        // Read the boundary conditions.
        const int n_bnd_sw = rad_sw.get_n_bnd_gpu();
        const int n_gpt_sw = rad_sw.get_n_gpt_gpu();

        Array<Float,1> tsi_scaling({n_col});
        if (input_nc.variable_exists("tsi"))
        {
            Array<Float,1> tsi(input_nc.get_variable<Float>("tsi", {n_col_y, n_col_x}), {n_col});
            const Float tsi_ref = rad_sw.get_tsi_gpu();
            for (int icol=1; icol<=n_col; ++icol)
                tsi_scaling({icol}) = tsi({icol}) / tsi_ref;
        }
        else if (input_nc.variable_exists("tsi_scaling"))
        {
            Float tsi_scaling_in = input_nc.get_variable<Float>("tsi_scaling");
            for (int icol=1; icol<=n_col; ++icol)
                tsi_scaling({icol}) = tsi_scaling_in;
        }
        else
        {
            for (int icol=1; icol<=n_col; ++icol)
                tsi_scaling({icol}) = Float(1.);
        }

        Array_gpu<Float,3> XYZ;
        Array_gpu<Float,2> radiance;

        if (switch_broadband)
        {
            radiance.set_dims({camera.nx, camera.ny});
        }
        if (switch_image)
        {
            XYZ.set_dims({camera.nx, camera.ny, 3});
        }

        if (switch_cloud_mie)
            rad_sw.load_mie_tables("mie_lut_broadband.nc", "mie_lut_visualisation.nc", switch_broadband, switch_image);

        Array_gpu<Float,2> liwp_cam;
        Array_gpu<Float,2> tauc_cam;
        Array_gpu<Float,2> dist_cam;
        Array_gpu<Float,2> zen_cam;

        if (switch_cloud_cam)
        {
            liwp_cam.set_dims({camera.nx, camera.ny});
            tauc_cam.set_dims({camera.nx, camera.ny});
            dist_cam.set_dims({camera.nx, camera.ny});
            zen_cam.set_dims({camera.nx, camera.ny});

            if (!switch_liquid_cloud_optics)
            {
                lwp_gpu.set_dims({n_col, n_lay});
                lwp_gpu.fill(Float(0.));
            }
            if (!switch_ice_cloud_optics)
            {
                iwp_gpu.set_dims({n_col, n_lay});
                iwp_gpu.fill(Float(0.));
            }
        }

        const Vector<int> grid_cells = {n_col_x, n_col_y, n_z_in};

        Array_gpu<Float,1> tsi_scaling_gpu(tsi_scaling);

        auto run_solver = [&]()
        {
            cudaDeviceSynchronize();
            cudaEvent_t start;
            cudaEvent_t stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);

            cudaEventRecord(start, 0);

            rad_sw.solve_gpu(
                    switch_cloud_optics,
                    switch_cloud_mie,
                    switch_aerosol_optics,
                    switch_lu_albedo,
                    switch_delta_cloud,
                    switch_delta_aerosol,
                    switch_cloud_cam,
                    switch_bw_raytracing,
                    grid_cells,
                    grid_d,
                    kn_grid,
                    bw_photons_per_pixel,
                    gas_concs_gpu,
                    p_lay_gpu, p_lev_gpu,
                    t_lay_gpu, t_lev_gpu,
                    z_lev_gpu,
                    col_dry_gpu,
                    alb_sfc_gpu,
                    tsi_scaling_gpu,
                    mu0_gpu, azi_gpu,
                    lwp_gpu, iwp_gpu,
                    rel_gpu, dei_gpu,
                    land_use_map_gpu,
                    surface_scattering_type_gpu,
                    surface_sigma2_gpu,
                    rh_gpu,
                    aerosol_concs,
                    camera,
                    radiance,
                    liwp_cam,
                    tauc_cam,
                    dist_cam,
                    zen_cam);

            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            float duration = 0.f;
            cudaEventElapsedTime(&duration, start, stop);

            cudaEventDestroy(start);
            cudaEventDestroy(stop);

            Status::print_message("Duration shortwave backward solver (broadband version): " + std::to_string(duration) + " (ms)");
        };

        auto run_solver_xyz = [&]()
        {
            cudaDeviceSynchronize();
            cudaEvent_t start;
            cudaEvent_t stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);

            cudaEventRecord(start, 0);

            rad_sw.solve_gpu_xyz(
                    switch_cloud_optics,
                    switch_cloud_mie,
                    switch_aerosol_optics,
                    switch_lu_albedo,
                    switch_delta_cloud,
                    switch_delta_aerosol,
                    switch_broadband ? false : switch_cloud_cam,
                    switch_bw_raytracing,
                    grid_cells,
                    grid_d,
                    kn_grid,
                    bw_photons_per_pixel,
                    gas_concs_gpu,
                    p_lay_gpu, p_lev_gpu,
                    t_lay_gpu, t_lev_gpu,
                    z_lev_gpu,
                    col_dry_gpu,
                    alb_sfc_gpu,
                    tsi_scaling_gpu,
                    mu0_gpu, azi_gpu,
                    lwp_gpu, iwp_gpu,
                    rel_gpu, dei_gpu,
                    land_use_map_gpu,
                    surface_scattering_type_gpu,
                    surface_sigma2_gpu,
                    rh_gpu,
                    aerosol_concs,
                    camera,
                    XYZ,
                    liwp_cam,
                    tauc_cam,
                    dist_cam,
                    zen_cam);

            cudaEventRecord(stop, 0);
            cudaEventSynchronize(stop);
            float duration = 0.f;
            cudaEventElapsedTime(&duration, start, stop);

            cudaEventDestroy(start);
            cudaEventDestroy(stop);


            Status::print_message("Duration shortwave backward solver (image version): " + std::to_string(duration) + " (ms)");
        };

        if (switch_broadband)
        {
           run_solver();
        }
        if (switch_image)
        {
            run_solver_xyz();
        }

        // Store the output.
        Status::print_message("Storing the shortwave backward output.");

        if (switch_bw_raytracing)
        {

            if (switch_broadband)
            {
                Array<Float,2> radiance_cpu(radiance);

                auto nc_var = nc_grp_backward.add_variable<Float>("sw_radiance", {"py","px"});
                nc_var.insert(radiance_cpu.v(), {0, 0});
                nc_var.add_attribute("long_name", "shortwave radiance");
                nc_var.add_attribute("units", "W m-2 sr-1");
            }
            if (switch_image)
            {
                Array<Float,3> xyz_cpu(XYZ);
                nc_grp_backward.add_dimension("n",3);

                auto nc_xyz = nc_grp_backward.add_variable<Float>("XYZ", {"n","py","px"});
                nc_xyz.insert(xyz_cpu.v(), {0, 0, 0});

                nc_xyz.add_attribute("long_name", "X Y Z tristimulus values");
            }
        }

        if (switch_cloud_cam)
        {

            Array<Float,2> liwp_cam_cpu(liwp_cam);
            Array<Float,2> tauc_cam_cpu(tauc_cam);
            Array<Float,2> dist_cam_cpu(dist_cam);
            Array<Float,2> zen_cam_cpu(zen_cam);

            auto nc_var_liwp = nc_grp_backward.add_variable<Float>("liq_ice_wp_cam", {"py","px"});
            nc_var_liwp.insert(liwp_cam_cpu.v(), {0, 0});
            nc_var_liwp.add_attribute("long_name", "accumulated liquid+ice water path");

            auto nc_var_tauc = nc_grp_backward.add_variable<Float>("tau_cld_cam", {"py","px"});
            nc_var_tauc.insert(tauc_cam_cpu.v(), {0, 0});
            nc_var_tauc.add_attribute("long_name", "accumulated cloud optical depth (441-615nm band)");

            auto nc_var_dist = nc_grp_backward.add_variable<Float>("dist_cld_cam", {"py","px"});
            nc_var_dist.insert(dist_cam_cpu.v(), {0, 0});
            nc_var_dist.add_attribute("long_name", "distance to first cloudy cell");

            auto nc_var_csza = nc_grp_backward.add_variable<Float>("zen_cam", {"py","px"});
            nc_var_csza.insert(zen_cam_cpu.v(), {0, 0});
            nc_var_csza.add_attribute("long_name", "zenith angle of camera pixel");
        }
    }

    if (switch_bw_longwave)
    {
        // Initialize the solver.
        Status::print_message("Initializing the longwave backward solver.");

        Radiation_solver_bw_longwave rad_lw(gas_concs_gpu, "coefficients_lw.nc", "cloud_coefficients_lw.nc", "aerosol_optics_lw.nc");
        rad_lw.set_rng_seed(get_ini_value<Int>(settings, "backward", "lw_rng_seed", Int(0)));

        Array_gpu<Float,2> lw_radiance({camera.nx, camera.ny});
        Array_gpu<Float,2> lw_radiance_window;
        if (switch_window)
        {
            lw_radiance_window.set_dims({camera.nx, camera.ny});
        }

        const Vector<int> grid_cells = {n_col_x, n_col_y, n_z_in};

        cudaDeviceSynchronize();
        cudaEvent_t start;
        cudaEvent_t stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start, 0);

        rad_lw.solve_gpu(
                switch_cloud_optics,
                switch_aerosol_optics,
                switch_delta_cloud,
                switch_delta_aerosol,
                switch_lw_scattering,
                switch_bw_longwave,
                switch_window,
                grid_cells,
                grid_d,
                kn_grid,
                bw_photons_per_pixel,
                gas_concs_gpu,
                p_lay_gpu, p_lev_gpu,
                t_lay_gpu, t_lev_gpu,
                z_lev_gpu,
                col_dry_gpu,
                t_sfc_gpu, emis_sfc_gpu,
                lwp_gpu, iwp_gpu,
                rel_gpu, dei_gpu,
                rh_gpu,
                aerosol_concs_gpu,
                camera,
                lw_radiance,
                lw_radiance_window);

        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        float duration = 0.f;
        cudaEventElapsedTime(&duration, start, stop);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        Status::print_message("Duration longwave backward solver: " + std::to_string(duration) + " (ms)");

        // Store the output.
        Status::print_message("Storing the longwave backward output.");

        Array<Float,2> lw_radiance_cpu(lw_radiance);

        auto nc_var = nc_grp_backward.add_variable<Float>("lw_radiance", {"py","px"});
        nc_var.insert(lw_radiance_cpu.v(), {0, 0});
        nc_var.add_attribute("long_name", "longwave radiance");
        nc_var.add_attribute("units", "W m-2 sr-1");

        if (switch_window)
        {
            Array<Float,2> lw_radiance_window_cpu(lw_radiance_window);

            auto nc_var_win = nc_grp_backward.add_variable<Float>("lw_radiance_window", {"py","px"});
            nc_var_win.insert(lw_radiance_window_cpu.v(), {0, 0});
            nc_var_win.add_attribute("long_name", "longwave radiance, summed over bands within 8-14 micron");

            // limits of the summed bands, from the coefficient file (same selection as in the solver)
            const Array<Float,2> wvn = rad_lw.get_band_lims_wavenumber_gpu();
            std::ostringstream desc;
            for (int ibnd=1; ibnd<=rad_lw.get_n_bnd_gpu(); ++ibnd)
                if (wvn({1, ibnd}) >= Float(714.286) && wvn({2, ibnd}) <= Float(1250.))
                    desc << wvn({1, ibnd}) << "-" << wvn({2, ibnd}) << " ";
            desc << "cm-1";
            nc_var_win.add_attribute("summed_bands", desc.str());
            nc_var_win.add_attribute("units", "W m-2 sr-1");
        }
    }

    Status::print_message("###### Finished RTE+RRTMGP solver ######");
}


int main(int argc, char** argv)
{
    try
    {
        solve_radiation(argc, argv);
    }

    // Catch any exceptions and return 1.
    catch (const std::exception& e)
    {
        std::string error = "EXCEPTION: " + std::string(e.what());
        Status::print_message(error);
        return 1;
    }
    catch (...)
    {
        Status::print_message("UNHANDLED EXCEPTION!");
        return 1;
    }

    // Return 0 in case of normal exit.
    return 0;
}
