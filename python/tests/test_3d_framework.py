"""Comprehensive verification test suite for the 3D finite-strain RTO Python library (rto3d)."""

from __future__ import annotations

from pathlib import Path
import sys
import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from rto3d.config import (
    ElementConfig3D,
    GeometricUQConfig3D,
    LoadUQConfig3D,
    MaterialConfig3D,
    MaterialUQConfig3D,
    NonlinearSolverConfig3D,
    OptimizationConfig3D,
    ProblemConfig3D,
    UQConfig3D,
)
from rto3d.element import build_element_data_3d
from rto3d.filters import SymmetryOperator3D, build_density_filter_3d, heaviside_project
from rto3d.kernels import contract_A6_3d, contract_A8_3d, neo_hookean_P_A4_3d
from rto3d.mesh import build_box_mesh, parse_feap_mesh_3d, write_feap_mesh_3d
from rto3d.nonlinear_solver import solve_nonlinear_fea_3d
from rto3d.optimizer import TopologyOptimizer3D
from rto3d.random_field import kl_expansion_gaussian_kernel_3d, prepare_uq_data_3d, sample_random_fields_3d
from rto3d.uq_sensitivity import evaluate_deterministic_3d, evaluate_robust_3d


def test_3d_neo_hookean_P_A4_A6_A8_vs_fd():
    """Verify 3D Neo-Hookean P, A4, contract_A6_3d, contract_A8_3d against central finite differences."""
    rng = np.random.default_rng(42)
    # Strongly deformed, non-symmetric 3D deformation gradient F (col-major 9-vector)
    F = np.array([1.18, 0.14, -0.09, -0.11, 0.91, 0.17, 0.08, -0.12, 1.13], dtype=np.float64)
    E, nu = 5.2, 0.38
    h = 1e-6

    P, A4, psi = neo_hookean_P_A4_3d(F, E, nu)

    # 1. P = d(psi)/dF
    P_fd = np.zeros(9)
    A4_fd = np.zeros((9, 9))
    for a in range(9):
        Fp = F.copy(); Fp[a] += h
        Fm = F.copy(); Fm[a] -= h
        Pp, _, psip = neo_hookean_P_A4_3d(Fp, E, nu)
        Pm, _, psim = neo_hookean_P_A4_3d(Fm, E, nu)
        P_fd[a] = (psip - psim) / (2.0 * h)
        A4_fd[:, a] = (Pp - Pm) / (2.0 * h)

    assert np.linalg.norm(P - P_fd) / np.linalg.norm(P_fd) < 1e-8
    assert np.linalg.norm(A4 - A4_fd) / np.linalg.norm(A4_fd) < 1e-8
    # Major symmetry of A4
    assert np.linalg.norm(A4 - A4.T) / np.linalg.norm(A4) < 1e-14

    # 2. contract_A6_3d(F, U, V) == d(A4 @ U)/dF : V
    U = rng.normal(size=9)
    V = rng.normal(size=9)
    W = rng.normal(size=9)

    a6_uv = contract_A6_3d(F, E, nu, U, V)
    a6_vu = contract_A6_3d(F, E, nu, V, U)
    assert np.linalg.norm(a6_uv - a6_vu) / np.linalg.norm(a6_uv) < 1e-14

    _, A4p, _ = neo_hookean_P_A4_3d(F + h * V, E, nu)
    _, A4m, _ = neo_hookean_P_A4_3d(F - h * V, E, nu)
    a6_fd = ((A4p - A4m) / (2.0 * h)) @ U
    assert np.linalg.norm(a6_uv - a6_fd) / np.linalg.norm(a6_fd) < 1e-7

    # 3. contract_A8_3d(F, U, V, W) == d(contract_A6_3d(F, U, V))/dF : W
    a8_uvw = contract_A8_3d(F, E, nu, U, V, W)
    a8_wvu = contract_A8_3d(F, E, nu, W, V, U)
    a8_vwu = contract_A8_3d(F, E, nu, V, W, U)
    assert np.linalg.norm(a8_uvw - a8_wvu) / np.linalg.norm(a8_uvw) < 1e-14
    assert np.linalg.norm(a8_uvw - a8_vwu) / np.linalg.norm(a8_uvw) < 1e-14

    a6p = contract_A6_3d(F + h * W, E, nu, U, V)
    a6m = contract_A6_3d(F - h * W, E, nu, U, V)
    a8_fd = (a6p - a6m) / (2.0 * h)
    assert np.linalg.norm(a8_uvw - a8_fd) / np.linalg.norm(a8_fd) < 1e-7


def test_3d_h8_element_stiffness_and_patch():
    """Verify H8 element volume, symmetry, 6 rigid-body zero modes, and linear/nonlinear match."""
    mesh = build_box_mesh(2.0, 3.0, 4.0, 1, 1, 1, [0], [0], [0], np.zeros((0, 4)))
    elem = build_element_data_3d(mesh.coords[mesh.conn[0]], nu=0.3, intp=2)

    assert abs(elem.vol_ele - 24.0) < 1e-12
    assert np.allclose(elem.Ktl_ele, elem.Ktl_ele.T, atol=1e-13)

    eigvals = np.linalg.eigvalsh(elem.Ktl_ele)
    assert np.all(np.abs(eigvals[:6]) < 1e-11)
    assert np.all(eigvals[6:] > 1e-6)

    # Check tangent consistency: at F = I, Neo-Hookean A4 == CL * E
    F_id = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1], dtype=np.float64)
    P0, A40, psi0 = neo_hookean_P_A4_3d(F_id, 1.0, 0.3)
    assert np.allclose(P0, 0.0, atol=1e-14)
    assert abs(psi0) < 1e-14
    # For any symmetric displacement gradient eps, A40 @ eps == CL @ eps
    rng = np.random.default_rng(7)
    g = rng.normal(size=(3, 3))
    g_sym = 0.5 * (g + g.T)
    gv = g_sym.T.ravel()  # col-major
    assert np.allclose(A40 @ gv, elem.CL @ gv, atol=1e-12)


@pytest.mark.parametrize("lc", [(4.0, 5.0, np.inf), (3.0, 4.0, 6.0), (np.inf, 4.0, np.inf)])
def test_3d_kronecker_kl_matches_dense(lc):
    """Verify 3D Kronecker KL expansion matches dense eigendecomposition to machine precision."""
    mesh = build_box_mesh(10.0, 8.0, 12.0, 4, 3, 5, [0], [0], [0], np.zeros((0, 4)))
    m_k, lam_k, V_k, spec_k = kl_expansion_gaussian_kernel_3d(
        mesh.centroids, lc, nelx=4, nely=3, nelz=5, threshold=0.90
    )
    m_d, lam_d, V_d, spec_d = kl_expansion_gaussian_kernel_3d(
        mesh.centroids, lc, nelx=0, nely=0, nelz=0, threshold=0.90
    )
    assert m_k == m_d
    assert np.allclose(lam_k, lam_d, rtol=1e-10, atol=1e-10)
    assert abs(spec_k - spec_d) < 1e-11
    # Verify R V = V diag(lam)
    R_rec = (V_k * lam_k[None, :]) @ V_k.T
    R_d = (V_d * lam_d[None, :]) @ V_d.T
    assert np.allclose(R_rec, R_d, atol=1e-9)


@pytest.mark.parametrize("symm_type", [0, 1, 2, 3, 12, 13, 23, 123, 1234])
def test_3d_symmetry_adjointness(symm_type):
    """Verify <S(x_red), g_full> == <x_red, S^T(g_full)> for all 3D symmetry modes."""
    rng = np.random.default_rng(100 + symm_type)
    op = SymmetryOperator3D.create(4, 4, 6, symm_type)
    x_red = rng.uniform(0.1, 0.9, size=op.n_reduced)
    g_full = rng.normal(size=op.nele)
    lhs = float(np.dot(op.backward_vars(x_red), g_full))
    rhs = float(np.dot(x_red, op.forward_grads(g_full)))
    assert abs(lhs - rhs) / (abs(lhs) + 1e-12) < 1e-13
    assert np.allclose(op.forward_vars(op.backward_vars(x_red)), x_red, atol=1e-14)


def test_3d_feap_roundtrip(tmp_path):
    """Verify 3D FEAP mesh writer and parser round-trip identically."""
    loads = np.array([[15.0, 1.5, -2.5, -10.0]], dtype=np.float64)
    m1 = build_box_mesh(12.0, 10.0, 18.0, 2, 2, 3, [0, 1], [0, 2], [0], loads)
    fp = write_feap_mesh_3d(m1, tmp_path / "test_3d.txt", title="Roundtrip 3D")
    m2 = parse_feap_mesh_3d(fp)
    assert m2.nelx == 2 and m2.nely == 2 and m2.nelz == 3
    assert np.allclose(m1.coords, m2.coords)
    assert np.array_equal(m1.conn, m2.conn)
    assert np.array_equal(m1.supp_dof, m2.supp_dof)
    assert np.allclose(m1.Pf, m2.Pf)


def _make_mini_3d_cantilever():
    """Small 3x2x2 3D cantilever for fast exact FD and MC verification."""
    nelx, nely, nelz = 3, 2, 2
    nx, ny = nelx + 1, nely + 1
    # Fix x = 0 face (ix == 0)
    fixed = [iz * (ny * nx) + iy * nx + 0 for iz in range(nelz + 1) for iy in range(nely + 1)]
    # Load x = Lx face center/top nodes
    loaded = [iz * (ny * nx) + iy * nx + nelx for iz in range(nelz + 1) for iy in range(nely + 1)]
    loads = np.column_stack([
        loaded,
        np.full(len(loaded), 0.15),
        np.full(len(loaded), -0.20),
        np.full(len(loaded), -0.80),
    ])
    return build_box_mesh(6.0, 4.0, 4.0, nelx, nely, nelz, fixed, fixed, fixed, loads)


def test_3d_det_adjoint_sensitivity_vs_fd():
    """Verify 3D deterministic adjoint sensitivity (with LEI) against central FD."""
    mesh = _make_mini_3d_cantilever()
    mat = MaterialConfig3D(E=10.0, nu=0.35, p_simp=3.0, p_simpL=6.0, interp_flag=True, c0=0.25, beta0=20.0)
    solver = NonlinearSolverConfig3D(scheme_type=2, ini_incr=0.5, max_incr=0.5, tol_cr=1e-13)
    elem = build_element_data_3d(mesh.coords[mesh.conn[0]], nu=mat.nu, intp=2)

    rng = np.random.default_rng(11)
    xPhys = rng.uniform(0.15, 0.85, size=mesh.nele)
    ev = evaluate_deterministic_3d(xPhys, mesh, elem, mat, solver, 3.0, 6.0)

    h = 1e-6
    for e in (0, 3, 7, 11):
        xp = xPhys.copy(); xp[e] += h
        xm = xPhys.copy(); xm[e] -= h
        fp = evaluate_deterministic_3d(xp, mesh, elem, mat, solver, 3.0, 6.0).objective
        fm = evaluate_deterministic_3d(xm, mesh, elem, mat, solver, 3.0, 6.0).objective
        fd = (fp - fm) / (2.0 * h)
        rel = abs(ev.df0_dxPhys[e] - fd) / max(abs(fd), 1e-12)
        assert rel < 1e-6, f"Det 3D elem {e}: ana={ev.df0_dxPhys[e]}, fd={fd}, rel={rel}"


def test_3d_robust_adjoint_sensitivity_all_three_uncertainties_vs_fd():
    """Verify 3D coupled adjoint sensitivity against central FD with Load + Material + Geometric UQ + LEI."""
    mesh = _make_mini_3d_cantilever()
    mat = MaterialConfig3D(E=10.0, nu=0.35, p_simp=3.0, p_simpL=6.0, interp_flag=True, c0=0.25, beta0=18.0)
    solver = NonlinearSolverConfig3D(scheme_type=2, ini_incr=0.5, max_incr=0.5, tol_cr=1e-13)
    uq_cfg = UQConfig3D(
        enabled=True,
        alpha=1.0,
        loading=LoadUQConfig3D(enabled=True, mu=(0.15, -0.20, -0.80), std=(0.05, 0.04, 0.08)),
        material=MaterialUQConfig3D(enabled=True, lc=(4.0, 4.0, np.inf), field_mean=10.0, field_var=1.5),
        geometric=GeometricUQConfig3D(enabled=True, lc=(5.0, np.inf, 5.0), lb=0.3, ub=0.7),
    )
    elem = build_element_data_3d(mesh.coords[mesh.conn[0]], nu=mat.nu, intp=2)
    uq_data = prepare_uq_data_3d(mesh, mat, uq_cfg)
    assert uq_data.m1 == 3 and uq_data.m2 >= 2 and uq_data.m3 >= 2

    beta_proj = 3.0
    eta0 = 0.5 * (uq_data.geo_lb + uq_data.geo_ub)
    rng = np.random.default_rng(29)
    xopt = rng.uniform(0.20, 0.80, size=mesh.nele)
    xPhys, drho_dxopt = heaviside_project(xopt, beta_proj, eta0)

    ev = evaluate_robust_3d(
        xPhys, xopt, beta_proj, True, mesh, elem, mat, uq_cfg, uq_data, solver, 3.0, 6.0
    )
    # Chain rule to xopt
    df0_dxopt = ev.df0_dxPhys * drho_dxopt

    h = 1e-6
    for e in (0, 2, 5, 10):
        xp_opt = xopt.copy(); xp_opt[e] += h
        xm_opt = xopt.copy(); xm_opt[e] -= h
        xp_ph, _ = heaviside_project(xp_opt, beta_proj, eta0)
        xm_ph, _ = heaviside_project(xm_opt, beta_proj, eta0)
        fp = evaluate_robust_3d(xp_ph, xp_opt, beta_proj, True, mesh, elem, mat, uq_cfg, uq_data, solver, 3.0, 6.0).objective
        fm = evaluate_robust_3d(xm_ph, xm_opt, beta_proj, True, mesh, elem, mat, uq_cfg, uq_data, solver, 3.0, 6.0).objective
        fd = (fp - fm) / (2.0 * h)
        rel = abs(df0_dxopt[e] - fd) / max(abs(fd), 1e-12)
        assert rel < 1e-5, f"Robust 3D elem {e}: ana={df0_dxopt[e]}, fd={fd}, rel={rel}"


def test_3d_perturbation_uq_vs_monte_carlo():
    """Verify 3D 2nd-order perturbation (E[f], Std[f]) matches direct Monte Carlo."""
    mesh = _make_mini_3d_cantilever()
    mat = MaterialConfig3D(E=10.0, nu=0.35, p_simp=3.0, p_simpL=6.0, interp_flag=True, c0=0.10, beta0=60.0)
    solver = NonlinearSolverConfig3D(scheme_type=2, ini_incr=0.5, max_incr=0.5, tol_cr=1e-12)
    uq_cfg = UQConfig3D(
        enabled=True,
        alpha=1.0,
        loading=LoadUQConfig3D(enabled=True, mu=(0.0, 0.0, -0.60), std=(0.04, 0.04, 0.06)),
        material=MaterialUQConfig3D(enabled=True, lc=(6.0, np.inf, np.inf), field_mean=10.0, field_var=0.5),
    )
    elem = build_element_data_3d(mesh.coords[mesh.conn[0]], nu=mat.nu, intp=2)
    uq_data = prepare_uq_data_3d(mesh, mat, uq_cfg)
    xPhys = np.full(mesh.nele, 0.65, dtype=np.float64)

    ev = evaluate_robust_3d(xPhys, xPhys, 0.0, False, mesh, elem, mat, uq_cfg, uq_data, solver, 3.0, 6.0)

    # Antithetic Monte Carlo (200 samples -> 400 evals, very tight variance)
    rng = np.random.default_rng(123)
    half_n = 150
    xis_half = rng.standard_normal((half_n, uq_data.m))
    xis = np.vstack([xis_half, -xis_half])
    mu_load = np.asarray(uq_cfg.loading.mu, dtype=np.float64)
    samples = np.empty(len(xis))
    for i, xi in enumerate(xis):
        ld, E_s, _ = sample_random_fields_3d(uq_data, xi, mat.E)
        f_node = mu_load + ld
        mesh.set_uniform_nodal_load(f_node[0], f_node[1], f_node[2])
        fea = solve_nonlinear_fea_3d(mesh, elem, xPhys, E_s, mat, solver, 3.0, 6.0)
        samples[i] = float(np.dot(fea.F_ext, fea.u))
    mesh.set_uniform_nodal_load(mu_load[0], mu_load[1], mu_load[2])

    mc_mean = float(np.mean(samples))
    mc_std = float(np.std(samples, ddof=1))
    assert abs(ev.mean_f - mc_mean) / abs(mc_mean) < 0.03
    assert abs(ev.std_f - mc_std) / abs(mc_std) < 0.08


def test_3d_end_to_end_mini_optimization_h5_xmf_log(tmp_path):
    """Verify full 3D TopologyOptimizer3D run exports valid .h5, .xmf, and .log."""
    mesh = _make_mini_3d_cantilever()
    cfg = ProblemConfig3D(
        name="mini_3d_robust",
        material=MaterialConfig3D(E=10.0, nu=0.35, p_simp=3.0, p_simpL=6.0, interp_flag=True),
        element=ElementConfig3D(intp=2),
        uq=UQConfig3D(
            enabled=True,
            alpha=1.0,
            material=MaterialUQConfig3D(enabled=True, lc=(5.0, np.inf, np.inf), field_mean=10.0, field_var=0.8),
        ),
        solver=NonlinearSolverConfig3D(scheme_type=2, ini_incr=0.5, max_incr=0.5),
        opt=OptimizationConfig3D(
            volfrac=0.50, filter_radius=2.5, continuation_enabled=False,
            projection_enabled=True, beta_ini=1.0, beta_final=1.0,
            symmetry_enabled=True, symmetry_type=23, max_loop=4, mma_move=0.2, save_interval=2,
        ),
    )
    out_prefix = tmp_path / "mini3d"
    res = TopologyOptimizer3D(mesh, cfg).run(output_prefix=out_prefix, print_every=0)
    assert res.h5_path.exists() and res.xmf_path.exists() and res.log_path.exists()
    with h5py.File(res.h5_path, "r") as f:
        assert int(f.attrs["dimension"]) == 3
        assert f["mesh/connectivity"].shape == (mesh.nele, 8)
        assert f["steps/iter_0004/displacement"].shape == (mesh.nnodes, 3)
        assert len(f["history/objective"][:]) == 4
    xmf_text = res.xmf_path.read_text()
    assert 'TopologyType="Hexahedron"' in xmf_text
    assert 'GeometryType="XYZ"' in xmf_text
    log_text = res.log_path.read_text()
    assert "CONVERGED" in log_text and "3D OPTIMIZATION COMPLETED" in log_text


def test_3d_projection_after_continuation_and_geo_override(tmp_path):
    """Verify 3D delayed Heaviside projection waits for continuation unless geometric UQ is active."""
    from rto3d.optimizer import _build_projection_schedule

    mat = MaterialConfig3D(p_simp=3.0, p_simpL=6.0)
    opt = OptimizationConfig3D(
        continuation_enabled=True,
        pE_ini=1.0, del_pE=1.0, pL_ini=4.0, del_pL=1.0, lp_conti=2,
        projection_enabled=True,
        projection_after_continuation=True,
        eta=0.5, beta_ini=1.0, del_beta=0.5, lp_proj=2, beta_final=2.0,
    )
    act, beta, start_it, ov = _build_projection_schedule(opt, mat, geo_uq_active=False, max_loop=10)
    assert not ov and start_it == 7
    assert np.all(~act[:6]) and np.all(beta[:6] == 0.0)
    assert np.all(act[6:]) and np.allclose(beta[6:], [1.0, 1.0, 1.5, 1.5])

    act_g, beta_g, start_g, ov_g = _build_projection_schedule(opt, mat, geo_uq_active=True, max_loop=10)
    assert ov_g and start_g == 1 and np.all(act_g)
    assert np.allclose(beta_g[:6], [1.0, 1.0, 1.5, 1.5, 2.0, 2.0])

    # End-to-end 3D mini run with delayed projection
    mesh = _make_mini_3d_cantilever()
    cfg = ProblemConfig3D(
        name="mini_3d_delayed_proj",
        material=MaterialConfig3D(E=10.0, nu=0.35, p_simp=2.0, p_simpL=5.0, interp_flag=True),
        element=ElementConfig3D(intp=2),
        uq=UQConfig3D(enabled=False),
        solver=NonlinearSolverConfig3D(scheme_type=2, ini_incr=0.5, max_incr=0.5),
        opt=OptimizationConfig3D(
            volfrac=0.50, filter_radius=2.5,
            continuation_enabled=True, pE_ini=1.0, del_pE=1.0, pL_ini=4.0, del_pL=1.0, lp_conti=2,
            projection_enabled=True, projection_after_continuation=True,
            eta=0.5, beta_ini=1.0, del_beta=0.5, lp_proj=2, beta_final=2.0,
            symmetry_enabled=True, symmetry_type=23, max_loop=6, mma_move=0.2, save_interval=3,
        ),
    )
    res = TopologyOptimizer3D(mesh, cfg).run(output_prefix=tmp_path / "dp3d", print_every=0)
    assert np.allclose(res.history["beta"], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    assert "after_conti=True (effective=True)" in res.log_path.read_text()
