#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "rto3d/config.hpp"
#include "rto3d/constitutive.hpp"
#include "rto3d/element.hpp"
#include "rto3d/filters.hpp"
#include "rto3d/mesh.hpp"
#include "rto3d/mma.hpp"
#include "rto3d/nonlinear_solver.hpp"
#include "rto3d/optimizer.hpp"
#include "rto3d/random_field.hpp"
#include "rto3d/sparse_solver.hpp"
#include "rto3d/uq_sensitivity.hpp"

using namespace rto3d;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "  [PASS] " << msg << "\n";
        ++g_passed;
    } else {
        std::cerr << "  [FAIL] " << msg << "\n";
        ++g_failed;
    }
}

static FEMesh3D make_mini_box(int nx, int ny, int nz, double Lx, double Ly, double Lz, double fz_total) {
    FEMesh3D m;
    m.nelx = nx; m.nely = ny; m.nelz = nz;
    int px = nx + 1, py = ny + 1, pz = nz + 1;
    m.coords.resize(px * py * pz);
    auto nid = [&](int ix, int iy, int iz) { return iz * (px * py) + iy * px + ix; };
    for (int iz = 0; iz < pz; ++iz)
        for (int iy = 0; iy < py; ++iy)
            for (int ix = 0; ix < px; ++ix)
                m.coords[nid(ix, iy, iz)] = {Lx * ix / nx, Ly * iy / ny, Lz * iz / nz};

    m.conn.resize(nx * ny * nz);
    int e = 0;
    for (int iz = 0; iz < nz; ++iz)
        for (int iy = 0; iy < ny; ++iy)
            for (int ix = 0; ix < nx; ++ix)
                m.conn[e++] = {
                    nid(ix, iy, iz),     nid(ix + 1, iy, iz),
                    nid(ix + 1, iy + 1, iz), nid(ix, iy + 1, iz),
                    nid(ix, iy, iz + 1), nid(ix + 1, iy, iz + 1),
                    nid(ix + 1, iy + 1, iz + 1), nid(ix, iy + 1, iz + 1)
                };

    // Fix bottom z=0 face completely
    for (int iy = 0; iy < py; ++iy)
        for (int ix = 0; ix < px; ++ix) {
            int n = nid(ix, iy, 0);
            m.supp_x.push_back(n);
            m.supp_y.push_back(n);
            m.supp_z.push_back(n);
        }
    // Load top z=nz face
    int n_top = px * py;
    for (int iy = 0; iy < py; ++iy)
        for (int ix = 0; ix < px; ++ix)
            m.nodal_loads.push_back({nid(ix, iy, nz), 0.1 * fz_total / n_top, 0.05 * fz_total / n_top, fz_total / n_top});

    m.finalize();
    return m;
}

static void test_constitutive_fd() {
    std::cout << "1. Testing 3D Neo-Hookean P, A4, contract_A6_3d, contract_A8_3d vs FD...\n";
    double F[9] = {1.12, 0.08, -0.04, -0.05, 0.93, 0.07, 0.03, -0.06, 1.09};
    double U[9] = {0.3, -0.2, 0.1, 0.15, -0.25, 0.4, -0.1, 0.35, -0.05};
    double V[9] = {-0.15, 0.25, 0.3, -0.2, 0.1, -0.35, 0.4, -0.05, 0.2};
    double W[9] = {0.2, 0.1, -0.3, 0.05, 0.4, -0.15, -0.25, 0.2, 0.35};
    const double E = 3.0, nu = 0.4, eps = 1e-6;

    double P[9], A4[9][9];
    neo_hookean_P_A4_3d(F, E, nu, P, A4);

    // P vs FD of psi
    double errP = 0.0, errA4 = 0.0;
    for (int j = 0; j < 9; ++j) {
        double Fp[9], Fm[9], Pp[9], Pm[9], Ap[9][9], Am[9][9];
        for (int k = 0; k < 9; ++k) { Fp[k] = Fm[k] = F[k]; }
        Fp[j] += eps; Fm[j] -= eps;
        double psip = neo_hookean_P_A4_3d(Fp, E, nu, Pp, Ap);
        double psim = neo_hookean_P_A4_3d(Fm, E, nu, Pm, Am);
        errP = std::max(errP, std::abs(P[j] - (psip - psim) / (2 * eps)));
        for (int i = 0; i < 9; ++i)
            errA4 = std::max(errA4, std::abs(A4[i][j] - (Pp[i] - Pm[i]) / (2 * eps)));
    }

    // contract_A6_3d vs directional FD of A4 * U along V
    double a6[9];
    contract_A6_3d(F, E, nu, U, V, a6);
    double Fp[9], Fm[9], Pp[9], Pm[9], Ap[9][9], Am[9][9];
    for (int k = 0; k < 9; ++k) { Fp[k] = F[k] + eps * V[k]; Fm[k] = F[k] - eps * V[k]; }
    neo_hookean_P_A4_3d(Fp, E, nu, Pp, Ap);
    neo_hookean_P_A4_3d(Fm, E, nu, Pm, Am);
    double errA6 = 0.0;
    for (int i = 0; i < 9; ++i) {
        double fd = 0.0;
        for (int j = 0; j < 9; ++j) fd += (Ap[i][j] - Am[i][j]) * U[j] / (2 * eps);
        errA6 = std::max(errA6, std::abs(a6[i] - fd));
    }

    // contract_A8_3d vs directional FD of contract_A6(U, V) along W
    double a8[9], a6p[9], a6m[9];
    contract_A8_3d(F, E, nu, U, V, W, a8);
    for (int k = 0; k < 9; ++k) { Fp[k] = F[k] + eps * W[k]; Fm[k] = F[k] - eps * W[k]; }
    contract_A6_3d(Fp, E, nu, U, V, a6p);
    contract_A6_3d(Fm, E, nu, U, V, a6m);
    double errA8 = 0.0;
    for (int i = 0; i < 9; ++i)
        errA8 = std::max(errA8, std::abs(a8[i] - (a6p[i] - a6m[i]) / (2 * eps)));

    check(errP < 1e-8, "P vs FD max err = " + std::to_string(errP));
    check(errA4 < 1e-8, "A4 vs FD max err = " + std::to_string(errA4));
    check(errA6 < 1e-7, "contract_A6_3d vs FD max err = " + std::to_string(errA6));
    check(errA8 < 1e-6, "contract_A8_3d vs FD max err = " + std::to_string(errA8));
}

static void test_det_and_robust_sensitivities_vs_fd() {
    std::cout << "2. Testing 3D Det & Robust (Load+Mat+Geo+LEI) adjoint sensitivities vs FD...\n";
    FEMesh3D mesh = make_mini_box(2, 2, 3, 20.0, 20.0, 30.0, -40.0);
    MaterialConfig3D mat;
    mat.E = 3.0; mat.nu = 0.4; mat.interp_flag = true;
    mat.c0 = 0.20; mat.beta0 = 40.0;
    ElementData3D elem = precompute_h8_element(mesh.coords, mesh.conn, mat.nu);
    SymmetricSparseSolver solver;
    solver.analyze(mesh.nfree, mesh.csc_col_starts, mesh.csc_row_indices);
    NonlinearSolverConfig3D scfg;
    scfg.scheme_type = 2; scfg.ini_incr = 0.5; scfg.tol_cr = 1e-12;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.25, 0.85);
    std::vector<double> xopt(mesh.nele);
    for (int e = 0; e < mesh.nele; ++e) xopt[e] = dist(rng);

    const double pE = 3.0, pL = 5.0, beta_proj = 2.0, eta = 0.5;
    std::vector<double> xPhys, dx_proj;
    heaviside_project(xopt, beta_proj, eta, xPhys, dx_proj);

    // Deterministic adjoint vs FD
    auto ev_det = evaluate_deterministic_3d(xPhys, mesh, elem, solver, mat, scfg, pE, pL, mat.c0);
    double max_rel_det = 0.0;
    const double eps = 1e-6;
    for (int e : {0, 5, 11}) {
        auto xp = xPhys, xm = xPhys;
        xp[e] += eps; xm[e] -= eps;
        auto ep = evaluate_deterministic_3d(xp, mesh, elem, solver, mat, scfg, pE, pL, mat.c0);
        auto em = evaluate_deterministic_3d(xm, mesh, elem, solver, mat, scfg, pE, pL, mat.c0);
        double fd = (ep.objective - em.objective) / (2 * eps);
        double rel = std::abs(ev_det.df0_dxPhys[e] - fd) / std::max(std::abs(fd), 1e-12);
        max_rel_det = std::max(max_rel_det, rel);
    }
    check(max_rel_det < 1e-6, "Det 3D adjoint vs FD max rel err = " + std::to_string(max_rel_det));

    // Robust adjoint with ALL THREE uncertainties (Load + Material + Geometric) + LEI
    UQConfig3D uq_cfg;
    uq_cfg.enabled = true; uq_cfg.alpha = 1.5;
    uq_cfg.loading.enabled = true;
    uq_cfg.loading.mu = {-4.0, -2.0, -40.0};
    uq_cfg.loading.std_dev = {3.0, 2.0, 4.0};
    uq_cfg.material.enabled = true;
    uq_cfg.material.lc = {15.0, 15.0, 20.0};
    uq_cfg.material.kl_threshold = 0.85;
    uq_cfg.material.field_mean = 3.0;
    uq_cfg.material.field_var = 0.36;
    uq_cfg.geometric.enabled = true;
    uq_cfg.geometric.lc = {15.0, 15.0, 20.0};
    uq_cfg.geometric.kl_threshold = 0.85;
    uq_cfg.geometric.lb = 0.35;
    uq_cfg.geometric.ub = 0.65;

    UQData3D uq_data = prepare_uq_data_3d(mesh, mat, uq_cfg);
    auto ev_rob = evaluate_robust_3d(
        xPhys, xopt, beta_proj, true, mesh, elem, solver, mat, uq_cfg, uq_data, scfg, pE, pL, mat.c0
    );
    double max_rel_rob = 0.0;
    for (int e : {0, 5, 11}) {
        auto xo_p = xopt, xo_m = xopt;
        xo_p[e] += eps; xo_m[e] -= eps;
        std::vector<double> xp, dxp, xm, dxm;
        heaviside_project(xo_p, beta_proj, eta, xp, dxp);
        heaviside_project(xo_m, beta_proj, eta, xm, dxm);
        auto ep = evaluate_robust_3d(xp, xo_p, beta_proj, true, mesh, elem, solver, mat, uq_cfg, uq_data, scfg, pE, pL, mat.c0);
        auto em = evaluate_robust_3d(xm, xo_m, beta_proj, true, mesh, elem, solver, mat, uq_cfg, uq_data, scfg, pE, pL, mat.c0);
        double fd_xopt = (ep.objective - em.objective) / (2 * eps);
        double ana_xopt = ev_rob.df0_dxPhys[e] * dx_proj[e];
        double rel = std::abs(ana_xopt - fd_xopt) / std::max(std::abs(fd_xopt), 1e-12);
        max_rel_rob = std::max(max_rel_rob, rel);
    }
    check(max_rel_rob < 1e-5, "Robust 3D (Load+Mat+Geo+LEI) adjoint vs FD max rel err = " + std::to_string(max_rel_rob));
}

static void test_symmetry_adjointness() {
    std::cout << "3. Testing 3D symmetry operator adjointness for all 9 symmetry types...\n";
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    int nx = 4, ny = 4, nz = 6, n = nx * ny * nz;
    std::vector<double> g(n);
    for (double& v : g) v = dist(rng);

    double max_err = 0.0;
    for (int st : {0, 1, 2, 3, 12, 13, 23, 123, 1234}) {
        auto op = SymmetryOperator3D::create(nx, ny, nz, st);
        std::vector<double> x_red(op.n_reduced);
        for (double& v : x_red) v = dist(rng);
        auto x_full = op.backward_vars(x_red);
        auto g_red = op.forward_grads(g);
        double lhs = 0.0, rhs = 0.0;
        for (int i = 0; i < n; ++i) lhs += g[i] * x_full[i];
        for (int i = 0; i < op.n_reduced; ++i) rhs += g_red[i] * x_red[i];
        max_err = std::max(max_err, std::abs(lhs - rhs));
    }
    check(max_err < 1e-13, "Symmetry adjointness max err = " + std::to_string(max_err));
}

static void test_projection_after_continuation() {
    std::cout << "4. Testing Heaviside projection_after_continuation & geometric UQ override...\n";
    MaterialConfig3D mat;
    mat.p_simp = 3.0;
    mat.p_simpL = 6.0;

    OptimizationConfig3D opt;
    opt.continuation_enabled = true;
    opt.pE_ini = 1.0; opt.del_pE = 1.0;
    opt.pL_ini = 4.0; opt.del_pL = 1.0;
    opt.lp_conti = 2;
    opt.projection_enabled = true;
    opt.projection_after_continuation = true;
    opt.eta = 0.5;
    opt.beta_ini = 1.0; opt.del_beta = 0.5; opt.lp_proj = 2; opt.beta_final = 2.0;

    // Geo UQ OFF: continuation takes 3 levels * 2 = 6 iters; projection starts at iter 7 (idx 6)
    auto s_off = build_projection_schedule_3d(opt, mat, /*geo_uq_active=*/false, 10);
    bool ok_off = (!s_off.overridden_by_geo_uq) && (s_off.start_iter == 7);
    for (int i = 0; i < 6; ++i) ok_off = ok_off && (s_off.active[i] == 0) && (s_off.beta[i] == 0.0);
    ok_off = ok_off && (s_off.active[6] == 1) && (std::abs(s_off.beta[6] - 1.0) < 1e-12)
                    && (std::abs(s_off.beta[8] - 1.5) < 1e-12);
    check(ok_off, "Delayed projection activates at iter 7 with beta 1.0 -> 1.5 when geo UQ is OFF");

    // Geo UQ ON: overridden so projection is active from iter 1
    auto s_on = build_projection_schedule_3d(opt, mat, /*geo_uq_active=*/true, 10);
    bool ok_on = s_on.overridden_by_geo_uq && (s_on.start_iter == 1)
                 && (s_on.active[0] == 1) && (std::abs(s_on.beta[0] - 1.0) < 1e-12)
                 && (std::abs(s_on.beta[4] - 2.0) < 1e-12);
    check(ok_on, "Delayed projection automatically overridden to iter 1 when geo UQ is ON");
}

int main() {
    std::cout << "=== 3D C++17 Verification Suite (Threads=" << get_num_threads() << ") ===\n";
    test_constitutive_fd();
    test_det_and_robust_sensitivities_vs_fd();
    test_symmetry_adjointness();
    test_projection_after_continuation();
    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
