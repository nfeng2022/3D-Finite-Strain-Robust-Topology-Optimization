#pragma once

#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rto3d {

struct MaterialConfig3D {
    double E = 3.0;
    double nu = 0.4;
    double E_min_ratio = 1e-6;
    double p_simp = 4.0;
    double p_simpL = 7.0;
    double dminL = 1e-6;
    bool interp_flag = true;
    double c0 = 0.10;
    double dc = 0.02;
    double c_max = 1.05;
    double beta0 = 120.0;
    double tolj_gauss = 0.005;

    double E_min() const { return E_min_ratio * E; }
};

struct LoadUQConfig3D {
    bool enabled = false;
    std::array<double, 3> mu = {0.0, 0.0, -100.0};
    std::array<double, 3> std_dev = {0.0, 0.0, 0.0};
};

struct MaterialUQConfig3D {
    bool enabled = false;
    std::array<double, 3> lc = {400.0, 400.0, std::numeric_limits<double>::infinity()};
    double kl_threshold = 0.90;
    double field_mean = 3.0;
    double field_var = 0.5625;

    std::pair<double, double> get_lognormal_params() const {
        double sig = std::sqrt(std::log(1.0 + field_var / (field_mean * field_mean)));
        double mu = std::log(field_mean) - 0.5 * sig * sig;
        return {mu, sig};
    }
};

struct GeometricUQConfig3D {
    bool enabled = false;
    std::array<double, 3> lc = {400.0, 400.0, std::numeric_limits<double>::infinity()};
    double kl_threshold = 0.90;
    double lb = 0.3;
    double ub = 0.8;
};

struct UQConfig3D {
    bool enabled = false;
    double alpha = 1.0;
    LoadUQConfig3D loading;
    MaterialUQConfig3D material;
    GeometricUQConfig3D geometric;

    bool any_active() const {
        return enabled && (loading.enabled || material.enabled || geometric.enabled);
    }
};

struct NonlinearSolverConfig3D {
    int scheme_type = 2;       // 1: fixed steps, 2: adaptive load steps
    int num_fixed_steps = 10;
    double ini_incr = 0.25;
    double min_incr = 1e-3;
    double max_incr = 0.50;
    int iter_d = 5;
    int iter_buffer = 1;
    double incr_factor = 1.5;
    int max_iter = 10;
    double tol_cr = 1e-12;
    bool tol_rforce = false;
    int max_c_updates = 45;
    bool verbose = false;
    std::string solver_type = "direct";  // "direct" (MeTiS+Chol/LDLT) or "gmg" (3D Element-Galerkin Multigrid)
    double gmg_nr_tol = 1e-7;
    double gmg_uq_tol = 1e-6;
};

struct OptimizationConfig3D {
    double volfrac = 0.15;
    double filter_radius = 160.0;
    bool filter_enabled = true;
    bool filter_include_solid = false;

    bool continuation_enabled = true;
    int lp_conti = 15;
    double pE_ini = 1.8;
    double del_pE = 0.1;
    double pL_ini = 4.8;
    double del_pL = 0.1;

    bool projection_enabled = true;
    // If true, delay Heaviside projection until SIMP continuation completes (beta=0 during
    // continuation, then steps beta_ini -> beta_final). Automatically overridden to false
    // whenever geometric uncertainty (uq_geo_enabled) is active, since eta models geo UQ.
    bool projection_after_continuation = false;
    double eta = 0.5;
    double beta_ini = 1.0;
    double del_beta = 0.1;
    int lp_proj = 15;
    double beta_final = 4.0;

    bool symmetry_enabled = true;
    int symmetry_type = 1234;

    int max_loop = 500;
    double mma_move = 0.10;
    double mma_c = 1000.0;
    double tol_x = 1e-15;
    double tol_f = 1e-15;

    int save_interval = 5;
    int print_every = 10;
    int log_fea_every = 1;

    // Optional solid end-cap box selector (for pinned column: |x-Lx/2|<=hw, |y-Ly/2|<=hw, z<=h or Lz-z<=h)
    bool solid_end_caps = false;
    double solid_half_width = 120.0;
    double solid_height = 120.0;
    std::vector<int> solid_elements;
};

struct ProblemConfig3D {
    std::string name = "rto3d_cpp_problem";
    std::string mesh_file;
    std::array<int, 3> mesh_grid = {0, 0, 0};          // optional structured pinned-column grid (nelx nely nelz)
    std::array<double, 3> mesh_dims = {1200.0, 1200.0, 3600.0};
    double total_fz = -8500.0;
    double load_pad_hw = 120.0;
    std::string output_prefix;
    MaterialConfig3D material;
    UQConfig3D uq;
    NonlinearSolverConfig3D solver;
    OptimizationConfig3D opt;
};

inline double parse_double_or_inf(const std::string& val) {
    if (val == "inf" || val == "INF" || val == "infinity" || val == "Infinity") {
        return std::numeric_limits<double>::infinity();
    }
    return std::stod(val);
}

inline ProblemConfig3D load_config_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open config file: " + path);
    ProblemConfig3D cfg;
    std::string line;
    while (std::getline(ifs, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string s) {
            const char* ws = " \t\r\n";
            auto b = s.find_first_not_of(ws);
            if (b == std::string::npos) return std::string{};
            auto e = s.find_last_not_of(ws);
            return s.substr(b, e - b + 1);
        };
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));
        if (key.empty() || val.empty()) continue;

        auto to_bool = [](const std::string& v) {
            return v == "1" || v == "true" || v == "True" || v == "TRUE" || v == "yes";
        };

        if (key == "name") cfg.name = val;
        else if (key == "mesh_file") cfg.mesh_file = val;
        else if (key == "mesh_grid") { std::istringstream ss(val); ss >> cfg.mesh_grid[0] >> cfg.mesh_grid[1] >> cfg.mesh_grid[2]; }
        else if (key == "mesh_dims") { std::istringstream ss(val); ss >> cfg.mesh_dims[0] >> cfg.mesh_dims[1] >> cfg.mesh_dims[2]; }
        else if (key == "total_fz") cfg.total_fz = std::stod(val);
        else if (key == "load_pad_hw") cfg.load_pad_hw = std::stod(val);
        else if (key == "output_prefix") cfg.output_prefix = val;
        else if (key == "solver_type") cfg.solver.solver_type = val;
        else if (key == "gmg_nr_tol") cfg.solver.gmg_nr_tol = std::stod(val);
        else if (key == "gmg_uq_tol") cfg.solver.gmg_uq_tol = std::stod(val);
        else if (key == "E") cfg.material.E = std::stod(val);
        else if (key == "nu") cfg.material.nu = std::stod(val);
        else if (key == "E_min_ratio") cfg.material.E_min_ratio = std::stod(val);
        else if (key == "p_simp") cfg.material.p_simp = std::stod(val);
        else if (key == "p_simpL") cfg.material.p_simpL = std::stod(val);
        else if (key == "dminL") cfg.material.dminL = std::stod(val);
        else if (key == "interp_flag") cfg.material.interp_flag = to_bool(val);
        else if (key == "c0") cfg.material.c0 = std::stod(val);
        else if (key == "dc") cfg.material.dc = std::stod(val);
        else if (key == "c_max") cfg.material.c_max = std::stod(val);
        else if (key == "beta0") cfg.material.beta0 = std::stod(val);
        else if (key == "tolj_gauss") cfg.material.tolj_gauss = std::stod(val);
        else if (key == "uq_enabled") cfg.uq.enabled = to_bool(val);
        else if (key == "uq_alpha") cfg.uq.alpha = std::stod(val);
        else if (key == "uq_load_enabled") cfg.uq.loading.enabled = to_bool(val);
        else if (key == "uq_load_mu") { std::istringstream ss(val); ss >> cfg.uq.loading.mu[0] >> cfg.uq.loading.mu[1] >> cfg.uq.loading.mu[2]; }
        else if (key == "uq_load_std") { std::istringstream ss(val); ss >> cfg.uq.loading.std_dev[0] >> cfg.uq.loading.std_dev[1] >> cfg.uq.loading.std_dev[2]; }
        else if (key == "uq_mat_enabled") cfg.uq.material.enabled = to_bool(val);
        else if (key == "uq_mat_lc") { std::istringstream ss(val); std::string a, b, c; ss >> a >> b >> c; cfg.uq.material.lc = {parse_double_or_inf(a), parse_double_or_inf(b), parse_double_or_inf(c)}; }
        else if (key == "uq_mat_mean") cfg.uq.material.field_mean = std::stod(val);
        else if (key == "uq_mat_var") cfg.uq.material.field_var = std::stod(val);
        else if (key == "uq_mat_threshold") cfg.uq.material.kl_threshold = std::stod(val);
        else if (key == "uq_geo_enabled") cfg.uq.geometric.enabled = to_bool(val);
        else if (key == "uq_geo_lc") { std::istringstream ss(val); std::string a, b, c; ss >> a >> b >> c; cfg.uq.geometric.lc = {parse_double_or_inf(a), parse_double_or_inf(b), parse_double_or_inf(c)}; }
        else if (key == "uq_geo_lb") cfg.uq.geometric.lb = std::stod(val);
        else if (key == "uq_geo_ub") cfg.uq.geometric.ub = std::stod(val);
        else if (key == "uq_geo_threshold") cfg.uq.geometric.kl_threshold = std::stod(val);
        else if (key == "scheme_type") cfg.solver.scheme_type = std::stoi(val);
        else if (key == "ini_incr") cfg.solver.ini_incr = std::stod(val);
        else if (key == "min_incr") cfg.solver.min_incr = std::stod(val);
        else if (key == "max_incr") cfg.solver.max_incr = std::stod(val);
        else if (key == "max_iter") cfg.solver.max_iter = std::stoi(val);
        else if (key == "tol_cr") cfg.solver.tol_cr = std::stod(val);
        else if (key == "volfrac") cfg.opt.volfrac = std::stod(val);
        else if (key == "filter_radius") cfg.opt.filter_radius = std::stod(val);
        else if (key == "filter_enabled") cfg.opt.filter_enabled = to_bool(val);
        else if (key == "filter_include_solid") cfg.opt.filter_include_solid = to_bool(val);
        else if (key == "continuation_enabled") cfg.opt.continuation_enabled = to_bool(val);
        else if (key == "lp_conti") cfg.opt.lp_conti = std::stoi(val);
        else if (key == "pE_ini") cfg.opt.pE_ini = std::stod(val);
        else if (key == "del_pE") cfg.opt.del_pE = std::stod(val);
        else if (key == "pL_ini") cfg.opt.pL_ini = std::stod(val);
        else if (key == "del_pL") cfg.opt.del_pL = std::stod(val);
        else if (key == "projection_enabled") cfg.opt.projection_enabled = to_bool(val);
        else if (key == "projection_after_continuation") cfg.opt.projection_after_continuation = to_bool(val);
        else if (key == "eta") cfg.opt.eta = std::stod(val);
        else if (key == "beta_ini") cfg.opt.beta_ini = std::stod(val);
        else if (key == "del_beta") cfg.opt.del_beta = std::stod(val);
        else if (key == "lp_proj") cfg.opt.lp_proj = std::stoi(val);
        else if (key == "beta_final") cfg.opt.beta_final = std::stod(val);
        else if (key == "symmetry_enabled") cfg.opt.symmetry_enabled = to_bool(val);
        else if (key == "symmetry_type") cfg.opt.symmetry_type = std::stoi(val);
        else if (key == "max_loop") cfg.opt.max_loop = std::stoi(val);
        else if (key == "mma_move") cfg.opt.mma_move = std::stod(val);
        else if (key == "mma_c") cfg.opt.mma_c = std::stod(val);
        else if (key == "save_interval") cfg.opt.save_interval = std::stoi(val);
        else if (key == "print_every") cfg.opt.print_every = std::stoi(val);
        else if (key == "log_fea_every") cfg.opt.log_fea_every = std::stoi(val);
        else if (key == "solid_end_caps") cfg.opt.solid_end_caps = to_bool(val);
        else if (key == "solid_half_width") cfg.opt.solid_half_width = std::stod(val);
        else if (key == "solid_height") cfg.opt.solid_height = std::stod(val);
    }
    return cfg;
}

}  // namespace rto3d
