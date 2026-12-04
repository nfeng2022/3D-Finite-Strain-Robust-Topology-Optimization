#pragma once

// ============================================================================
// config.hpp — Configuration Structs and .cfg File Parser for 3D Finite-Strain
//              Robust Topology Optimization (rto3d)
// ============================================================================
// Defines all user-configurable problem, material, uncertainty quantification
// (UQ), nonlinear solver, and topology optimization parameters, plus the
// key=value configuration file loader (`load_config_file`).
//
// Units convention (consistent engineering units, e.g. N and mm):
//   - Length / coordinates / filter radius / correlation length: mm (or L)
//   - Force / nodal load: N (or F)
//   - Young's modulus / stress / stiffness density: MPa = N/mm^2 (or F/L^2)
//   - Dimensionless ratios / exponents / thresholds: [-]
// ============================================================================

#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rto3d {

// ============================================================================
// 1. MATERIAL & FINITE-STRAIN ENERGY INTERPOLATION CONFIGURATION
// ============================================================================
// Controls the compressible Neo-Hookean hyperelastic law, SIMP density
// penalization, and the Wang-Lazarov-Sigmund energy interpolation scheme that
// stabilizes low-density void elements against excessive finite-strain
// distortion / inverted Jacobians (det(F) <= 0).
struct MaterialConfig3D {
    // --- Base Hyperelastic Material Properties ---
    double E = 3.0;              // Nominal solid Young's modulus [MPa = N/mm^2]; typical > 0 (e.g. 3.0 for soft elastomer)
    double nu = 0.4;             // Poisson's ratio [-]; valid range: 0.0 <= nu < 0.5 (near 0.4-0.49 for rubber-like solids)
    double E_min_ratio = 1e-6;   // Void-to-solid stiffness ratio E_min / E [-]; prevents singular K_T in void elements (typical: 1e-9 .. 1e-5)

    // --- SIMP Density Penalization ---
    double p_simp = 4.0;         // Target SIMP exponent for stiffness E(rho) = E_min + rho^p_simp * (E - E_min) [-]; typical: 3.0 .. 5.0
    double p_simpL = 7.0;        // Target SIMP exponent for linear-strain energy interpolation blending [-]; typically p_simp + 3.0
    double dminL = 1e-6;         // Lower density floor used in linear-elastic energy interpolation term [-]; typical: 1e-6

    // --- Finite-Strain Energy Interpolation (Void Stabilization) ---
    bool interp_flag = true;     // Enable energy interpolation (true -> blend Neo-Hookean & small-strain linear in void | false -> pure Neo-Hookean)
    double c0 = 0.10;            // Initial density cutoff threshold c for Heaviside blending gamma(rho; c, beta0) [-]; typical: 0.01 .. 0.30
    double dc = 0.02;            // Adaptive increment added to cutoff c whenever Gauss-point J = det(F) <= tolj_gauss [-]; typical: 0.01 .. 0.05
    double c_max = 1.05;         // Maximum allowed adaptive cutoff c before aborting c-update loop [-]; values > 1.0 allow full linear fallback
    double beta0 = 120.0;        // Steepness parameter beta_0 of smooth Heaviside blending gamma(rho) = 1/(1 + exp(-beta0*(rho - c))) [-]; typical: 50 .. 500
    double tolj_gauss = 0.005;   // Minimum acceptable Gauss-point deformation gradient determinant J = det(F) [-]; triggers adaptive c increase if J <= tolj_gauss

    // Compute void-phase minimum Young's modulus E_min = E_min_ratio * E [MPa]
    double E_min() const { return E_min_ratio * E; }
};

// ============================================================================
// 2. UNCERTAINTY QUANTIFICATION (UQ) CONFIGURATIONS
// ============================================================================

// --- 2a. Uncertain External Loading Configuration ---
// Models independent Gaussian random nodal force components (Fx, Fy, Fz)
// applied uniformly across all loaded nodes in the mesh.
struct LoadUQConfig3D {
    bool enabled = false;                                 // Enable loading uncertainty (true -> 3 random load variables m1=3 | false -> deterministic load)
    std::array<double, 3> mu = {0.0, 0.0, -100.0};        // Mean nodal force vector {mu_fx, mu_fy, mu_fz} per loaded node [N]
    std::array<double, 3> std_dev = {0.0, 0.0, 0.0};      // Standard deviation {std_fx, std_fy, std_fz} per loaded node [N]; >= 0
};

// --- 2b. Spatially Varying Uncertain Young's Modulus (Log-Normal Random Field) ---
// Models E(x) = exp(mu_ln + sig_ln * G(x)), where G(x) is a unit-variance
// zero-mean Gaussian random field discretized via separable 3D Kronecker KL
// expansion with squared-exponential correlation kernel.
struct MaterialUQConfig3D {
    bool enabled = false;                                                     // Enable spatial material-stiffness uncertainty (true/false)
    std::array<double, 3> lc = {400.0, 400.0, std::numeric_limits<double>::infinity()}; // Correlation lengths {lc_x, lc_y, lc_z} [mm]; use "inf" for constant along that axis
    double kl_threshold = 0.90;                                               // Cumulative KL eigenvalue energy capture ratio [-]; valid: (0.0, 1.0], typical: 0.85 .. 0.99
    double field_mean = 3.0;                                                  // Mean of the log-normal Young's modulus field E[E(x)] [MPa]; > 0
    double field_var = 0.5625;                                                // Variance of the log-normal Young's modulus field Var[E(x)] [MPa^2]; >= 0 (e.g. (0.25*3)^2 = 0.5625)

    // Convert physical log-normal (mean, variance) to underlying normal parameters (mu_ln, sig_ln)
    std::pair<double, double> get_lognormal_params() const {
        double sig = std::sqrt(std::log(1.0 + field_var / (field_mean * field_mean)));
        double mu = std::log(field_mean) - 0.5 * sig * sig;
        return {mu, sig};
    }
};

// --- 2c. Spatially Varying Uncertain Geometry / Manufacturing Erosion-Dilation ---
// Models manufacturing boundary uncertainty as a spatially varying uniform-like
// random field on the Heaviside projection threshold eta(x) in [lb, ub],
// discretized via 3D Kronecker KL expansion.
struct GeometricUQConfig3D {
    bool enabled = false;                                                     // Enable spatial geometric/threshold uncertainty (overrides projection_after_continuation to false)
    std::array<double, 3> lc = {400.0, 400.0, std::numeric_limits<double>::infinity()}; // Correlation lengths {lc_x, lc_y, lc_z} [mm]; use "inf" for constant along that axis
    double kl_threshold = 0.90;                                               // Cumulative KL eigenvalue energy capture ratio [-]; valid: (0.0, 1.0], typical: 0.85 .. 0.99
    double lb = 0.3;                                                          // Lower bound of projection threshold eta (dilated manufacturing realization) [-]; valid: 0 < lb < ub < 1
    double ub = 0.8;                                                          // Upper bound of projection threshold eta (eroded manufacturing realization) [-]; valid: 0 < lb < ub < 1
};

// --- 2d. Master UQ Container ---
// Combines loading, material, and geometric uncertainty sources into the
// robust objective: J_robust = E[c] + alpha * Std[c] (computed via 2nd-order
// perturbation / FOSM-SOSM moment propagation).
struct UQConfig3D {
    bool enabled = false;             // Master switch for robust optimization (false -> purely deterministic compliance minimization)
    double alpha = 1.0;               // Robustness weighting factor on compliance standard deviation [-]; typical: 0.0 (mean only) .. 3.0
    LoadUQConfig3D loading;           // Sub-config for random external nodal loads
    MaterialUQConfig3D material;      // Sub-config for spatially varying random Young's modulus field
    GeometricUQConfig3D geometric;    // Sub-config for spatially varying random Heaviside projection threshold

    // Returns true if master UQ is enabled and at least one uncertainty source is active
    bool any_active() const {
        return enabled && (loading.enabled || material.enabled || geometric.enabled);
    }
};

// ============================================================================
// 3. NONLINEAR FINITE-STRAIN NEWTON-RAPHSON & LINEAR SOLVER CONFIGURATION
// ============================================================================
// Controls load-stepping strategy, Newton-Raphson convergence tolerances,
// adaptive energy-interpolation fallback, and the linear algebraic backend.
struct NonlinearSolverConfig3D {
    // --- Load-Stepping Control ---
    int scheme_type = 2;        // Load-stepping scheme code: 1 -> fixed uniform load steps | 2 -> adaptive variable load steps
    int num_fixed_steps = 10;   // Number of equal load increments when scheme_type == 1 [-]; typical: 5 .. 50
    double ini_incr = 0.25;     // Initial normalized load increment d_lambda when scheme_type == 2 [-]; valid: (0, 1], typical: 0.1 .. 0.5
    double min_incr = 1e-3;     // Minimum allowed adaptive load increment before declaring non-convergence [-]; typical: 1e-4 .. 1e-2
    double max_incr = 0.50;     // Maximum allowed adaptive load increment [-]; valid: (min_incr, 1.0], typical: 0.25 .. 1.0
    int iter_d = 5;             // Target ("desired") Newton-Raphson iteration count for step-size adaptation [-]; typical: 4 .. 6
    int iter_buffer = 1;        // Deadband buffer around iter_d before growing/shrinking step size [-]; typical: 1 .. 2
    double incr_factor = 1.5;   // Multiplicative factor for scaling load increment up/down [-]; > 1.0, typical: 1.25 .. 2.0

    // --- Newton-Raphson Convergence Criteria ---
    int max_iter = 10;          // Maximum Newton-Raphson iterations per load step before cutting step size [-]; typical: 8 .. 20
    double tol_cr = 1e-12;      // Relative energy/residual convergence tolerance [-]; typical: 1e-12 .. 1e-8
    bool tol_rforce = false;    // Residual check mode: false -> relative energy norm |du^T R| | true -> relative residual force norm ||R||/||P||
    int max_c_updates = 45;     // Maximum adaptive increases of energy-interpolation cutoff c per FE solve [-]; prevents infinite retry loops
    bool verbose = false;       // Print per-load-step Newton-Raphson convergence diagnostics to stdout (true/false)

    // --- Linear System Solver Backend ---
    std::string solver_type = "direct";  // Linear solver backend: "direct" (sparse MeTiS+Cholesky/LDLT) | "gmg" (3D Element-Galerkin Multigrid PCG)
    double gmg_nr_tol = 1e-7;            // Relative PCG residual tolerance for Newton-Raphson solves when solver_type == "gmg" [-]; typical: 1e-8 .. 1e-6
    double gmg_uq_tol = 1e-6;            // Relative PCG residual tolerance for UQ/adjoint RHS solves when solver_type == "gmg" [-]; typical: 1e-7 .. 1e-5
};

// ============================================================================
// 4. TOPOLOGY OPTIMIZATION, FILTERING, PROJECTION & MMA CONFIGURATION
// ============================================================================
// Controls volume constraint, density filtering, SIMP continuation, Heaviside
// projection, 3D symmetry reduction, MMA move limits, and output cadence.
struct OptimizationConfig3D {
    // --- Volume Constraint & Spatial Density Filter ---
    double volfrac = 0.15;             // Target solid volume fraction V / V_domain [-]; valid: (0.0, 1.0), typical: 0.05 .. 0.50
    double filter_radius = 160.0;      // Cone density filter radius r_min [mm]; > element edge length (typical: 1.5 .. 4.0 * h_e)
    bool filter_enabled = true;        // Enable conic density filter H*x (true -> mesh-independent features | false -> unfiltered raw densities)
    bool filter_include_solid = false; // Whether prescribed passive solid elements contribute to neighbors in filter H (true/false)

    // --- SIMP Penalization Continuation ---
    bool continuation_enabled = true;  // Gradually ramp SIMP exponents (pE_ini -> p_simp, pL_ini -> p_simpL) to avoid poor local minima (true/false)
    int lp_conti = 15;                 // Number of MMA iterations between each SIMP continuation step [-]; typical: 10 .. 30
    double pE_ini = 1.8;               // Starting SIMP exponent for stiffness E(rho) when continuation_enabled == true [-]; <= material.p_simp
    double del_pE = 0.1;               // Increment added to p_E every lp_conti iterations until reaching material.p_simp [-]; > 0
    double pL_ini = 4.8;               // Starting SIMP exponent for linear interpolation blending when continuation_enabled == true [-]; <= material.p_simpL
    double del_pL = 0.1;               // Increment added to p_L every lp_conti iterations until reaching material.p_simpL [-]; > 0

    // --- Smooth Heaviside Projection (0/1 Crispness & Geometric UQ) ---
    bool projection_enabled = true;    // Apply tanh Heaviside projection after density filtering (true/false)
    // If true, delay Heaviside projection until SIMP continuation completes (beta=0 during
    // continuation, then steps beta_ini -> beta_final). Automatically overridden to false
    // whenever geometric uncertainty (uq_geo_enabled) is active, since eta models geo UQ.
    bool projection_after_continuation = false;
    double eta = 0.5;                  // Nominal Heaviside projection threshold [-]; valid: (0, 1), typical: 0.5
    double beta_ini = 1.0;             // Initial Heaviside sharpness beta [-]; typical: 1.0 .. 2.0
    double del_beta = 0.1;             // Increment added to beta every lp_proj iterations until reaching beta_final [-]; > 0
    int lp_proj = 15;                  // Number of MMA iterations between each beta continuation increment [-]; typical: 10 .. 50
    double beta_final = 4.0;           // Maximum Heaviside sharpness beta [-]; higher values yield crisper 0/1 boundaries (typical: 4.0 .. 16.0)

    // --- 3D Domain Symmetry Reduction (Structured Grids Only) ---
    bool symmetry_enabled = true;      // Enforce design symmetry to reduce active MMA variables and ensure symmetric layouts (true/false)
    // Valid symmetry_type option codes (structured nelx x nely x nelz grids):
    //   0    -> no symmetry (full domain)
    //   1    -> mirror across X mid-plane (x <-> Lx - x)
    //   2    -> mirror across Y mid-plane (y <-> Ly - y)
    //   3    -> mirror across Z mid-plane (z <-> Lz - z)
    //   12   -> mirror across X and Y mid-planes (quarter-section)
    //   13   -> mirror across X and Z mid-planes
    //   23   -> mirror across Y and Z mid-planes
    //   123  -> mirror across X, Y, and Z mid-planes (octant symmetry)
    //   1234 -> X, Y, Z mirrors PLUS diagonal X<->Y reflection (1/16 column symmetry; requires nelx == nely)
    int symmetry_type = 1234;

    // --- MMA Optimizer Stopping Criteria & Tuning ---
    int max_loop = 500;                // Maximum outer topology optimization (MMA) iterations [-]; typical: 200 .. 1000
    double mma_move = 0.10;            // External move limit on design variable change |x_new - x_old| per MMA step [-]; typical: 0.05 .. 0.20
    double mma_c = 1000.0;             // MMA penalty weight on artificial slack variables y_i [-]; large positive value (typical: 1000.0)
    double tol_x = 1e-15;              // Stopping tolerance on max design change max(|x_new - x_old|) [-]; set very small to run full schedule
    double tol_f = 1e-15;              // Stopping tolerance on relative objective change |f_new - f_old|/|f_old| [-]

    // --- Logging & Checkpoint Cadence ---
    int save_interval = 5;             // Save intermediate density/state snapshots every N iterations [-]; <= 0 disables periodic saves
    int print_every = 10;              // Print optimization iteration summary line every N iterations [-]
    int log_fea_every = 1;             // Emit FEA/timing breakdown every N iterations [-]

    // --- Passive Solid Non-Design Regions ---
    // Optional solid end-cap box selector (for pinned column: |x-Lx/2|<=hw, |y-Ly/2|<=hw, z<=h or Lz-z<=h)
    bool solid_end_caps = false;       // Automatically freeze top/bottom loading-pad boxes as solid (rho = 1) (true/false)
    double solid_half_width = 120.0;   // Half-width of centered XY end-cap box [mm]; used when solid_end_caps == true
    double solid_height = 120.0;       // Vertical thickness of bottom/top end-cap boxes along Z [mm]; used when solid_end_caps == true
    std::vector<int> solid_elements;   // Explicit 0-based indices of passive solid elements (rho fixed to 1.0)
};

// ============================================================================
// 5. TOP-LEVEL PROBLEM CONFIGURATION CONTAINER
// ============================================================================
// Aggregates mesh specification, boundary loading, output path, and all four
// sub-configuration structs into a single problem descriptor.
struct ProblemConfig3D {
    std::string name = "rto3d_cpp_problem";               // Human-readable run identifier used in logs and output metadata
    std::string mesh_file;                                // Path to 3D FEAP mesh file (empty -> generate built-in structured column mesh if mesh_grid > 0)
    std::array<int, 3> mesh_grid = {0, 0, 0};             // Optional built-in structured pinned-column element counts {nelx, nely, nelz} [-]
    std::array<double, 3> mesh_dims = {1200.0, 1200.0, 3600.0}; // Physical bounding-box dimensions {Lx, Ly, Lz} [mm] for built-in structured mesh
    double total_fz = -8500.0;                            // Total vertical axial force applied across top load pad [N] (negative = compression along -Z)
    double load_pad_hw = 120.0;                           // Half-width of square top loading pad |x-Lx/2|<=hw, |y-Ly/2|<=hw [mm] for built-in mesh
    std::string output_prefix;                            // Directory/filename prefix for saved densities, VTK/CSV histories, and logs
    MaterialConfig3D material;                            // Material & finite-strain energy interpolation parameters
    UQConfig3D uq;                                        // Uncertainty quantification parameters (loading, material, geometric)
    NonlinearSolverConfig3D solver;                       // Nonlinear Newton-Raphson & linear solver parameters
    OptimizationConfig3D opt;                             // Topology optimization, filtering, projection, symmetry & MMA parameters
};

// ============================================================================
// 6. CONFIGURATION FILE PARSER HELPERS
// ============================================================================

// Parse a floating-point string, recognizing "inf" / "infinity" (case variants)
// as +infinity (used for infinite random-field correlation lengths lc).
inline double parse_double_or_inf(const std::string& val) {
    if (val == "inf" || val == "INF" || val == "infinity" || val == "Infinity") {
        return std::numeric_limits<double>::infinity();
    }
    return std::stod(val);
}

// Parse a plain-text `key = value` .cfg file into a ProblemConfig3D struct.
// Inline `#` comments and leading/trailing whitespace are stripped automatically;
// unspecified keys retain their default values from the struct definitions above.
inline ProblemConfig3D load_config_file(const std::string& path) {
    // --- Open configuration file ---
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open config file: " + path);
    ProblemConfig3D cfg;
    std::string line;

    // --- Line-by-line key=value parsing loop ---
    while (std::getline(ifs, line)) {
        // Strip inline `#` comments and skip lines without `=`
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;

        // Trim leading and trailing whitespace around key and value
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

        // Flexible boolean parser accepting 1/true/True/TRUE/yes
        auto to_bool = [](const std::string& v) {
            return v == "1" || v == "true" || v == "True" || v == "TRUE" || v == "yes";
        };

        // --- Problem geometry, mesh, and output settings ---
        if (key == "name") cfg.name = val;
        else if (key == "mesh_file") cfg.mesh_file = val;
        else if (key == "mesh_grid") { std::istringstream ss(val); ss >> cfg.mesh_grid[0] >> cfg.mesh_grid[1] >> cfg.mesh_grid[2]; }
        else if (key == "mesh_dims") { std::istringstream ss(val); ss >> cfg.mesh_dims[0] >> cfg.mesh_dims[1] >> cfg.mesh_dims[2]; }
        else if (key == "total_fz") cfg.total_fz = std::stod(val);
        else if (key == "load_pad_hw") cfg.load_pad_hw = std::stod(val);
        else if (key == "output_prefix") cfg.output_prefix = val;

        // --- Linear solver backend (Direct vs 3D Geometric Multigrid) ---
        else if (key == "solver_type") cfg.solver.solver_type = val;
        else if (key == "gmg_nr_tol") cfg.solver.gmg_nr_tol = std::stod(val);
        else if (key == "gmg_uq_tol") cfg.solver.gmg_uq_tol = std::stod(val);

        // --- Material properties & finite-strain energy interpolation ---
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

        // --- Uncertainty quantification (loading, material, geometric) ---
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

        // --- Nonlinear Newton-Raphson load-stepping parameters ---
        else if (key == "scheme_type") cfg.solver.scheme_type = std::stoi(val);
        else if (key == "ini_incr") cfg.solver.ini_incr = std::stod(val);
        else if (key == "min_incr") cfg.solver.min_incr = std::stod(val);
        else if (key == "max_incr") cfg.solver.max_incr = std::stod(val);
        else if (key == "max_iter") cfg.solver.max_iter = std::stoi(val);
        else if (key == "tol_cr") cfg.solver.tol_cr = std::stod(val);

        // --- Topology optimization: volume, filter, continuation, projection ---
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

        // --- Symmetry, MMA optimizer, logging, and passive solid end-caps ---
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
