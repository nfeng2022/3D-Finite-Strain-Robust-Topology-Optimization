#pragma once

// ============================================================================
// mesh.hpp — 3D 8-Node Brick (H8) Finite Element Mesh Data Structures,
//            Sparse CSC Pattern Builder, and FEAP Input File Parser
// ============================================================================
// Manages:
//   1. `NodalLoad3D` and `FEMesh3D`: nodal coordinates, H8 connectivity,
//      Dirichlet supports, external point loads, element-to-DOF location
//      matrices (`lm`), free/fixed DOF partitioning, and precomputed
//      lower-triangular CSC sparsity pattern + O(1) scatter map for global
//      tangent stiffness K_ff assembly.
//   2. `parse_feap_mesh_3d`: reads standard 3D FEAP mesh files (`COOR`,
//      `ELEM`, `BOUN`, `FORC`) and detects structured grid dimensions.
//   3. `get_end_cap_solid_elements`: geometric helper selecting passive solid
//      loading/support pad elements at the top and bottom of a column.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace rto3d {

// ============================================================================
// 1. NODAL EXTERNAL FORCE RECORD
// ============================================================================

// External point force vector (fx, fy, fz) [N] applied to a 0-based node index
struct NodalLoad3D {
    int node = 0;                  // 0-based global node index
    double fx = 0.0, fy = 0.0, fz = 0.0;  // Force components along global X, Y, Z axes [N]
};

// ============================================================================
// 2. 3D FINITE ELEMENT MESH CONTAINER (8-NODE HEXAHEDRA / H8)
// ============================================================================

struct FEMesh3D {
    // --- Raw Geometry, Topology, Boundary Conditions & Loads ---
    std::vector<std::array<double, 3>> coords;     // Nodal reference coordinates X_a = {x, y, z} [mm], size (nnodes)
    std::vector<std::array<int, 8>> conn;          // H8 element node connectivity (0-based, standard counter-clockwise bottom/top), size (nele)
    std::vector<int> supp_x, supp_y, supp_z;       // 0-based node IDs with u_x = 0, u_y = 0, or u_z = 0 Dirichlet constraints
    std::vector<NodalLoad3D> nodal_loads;          // List of external concentrated nodal forces

    // --- Mesh Dimensions & Uniformity Flag ---
    int nelx = 0, nely = 0, nelz = 0;              // Structured grid counts along X, Y, Z (0 if unstructured)
    int nnodes = 0, nele = 0, ndof = 0, nfree = 0; // Counts of nodes, elements, total DOFs (3*nnodes), and free DOFs
    bool is_uniform = true;                        // True if all H8 bricks are congruent translations of element 0 (enables single shared Jacobian)

    // --- Derived DOF Maps, Free Load Vector & Element Centroids ---
    std::vector<std::array<int, 24>> lm;           // Element-to-global DOF location matrix (8 nodes x 3 DOFs = 24), size (nele)
    std::vector<int> free_dof;                     // Mapping: free DOF index [0..nfree-1] -> global DOF index [0..ndof-1]
    std::vector<int> supp_dof;                     // Sorted list of constrained (fixed) global DOF indices
    std::vector<int> dof_to_free;                  // Inverse mapping: global DOF index -> free index (-1 if fixed)
    std::vector<double> Pf;                        // Assembled external load vector restricted to free DOFs [N], size (nfree)
    std::vector<std::array<double, 3>> centroids;  // Element geometric centroids (average of 8 corner coords) [mm], size (nele)

    // --- Precomputed Lower-Triangular CSC Sparsity Pattern for Symmetric K_ff ---
    // Precomputed lower-triangular CSC sparsity pattern for symmetric Kff (nfree x nfree)
    std::vector<long> csc_col_starts;              // CSC column pointers, size (nfree + 1)
    std::vector<int> csc_row_indices;              // Sorted lower-triangular row indices (row >= col), size (csc_nnz)
    std::size_t csc_nnz = 0;                       // Total number of stored nonzeros in lower triangle of K_ff
    // Per-element scatter map for 24x24 -> lower-triangular Kff CSC index (-1 if fixed or upper)
    // Stored as 576 entries per element (a*24 + b) for direct O(1) scatter
    std::vector<int> elem_csc_idx;                 // Direct scatter table: element e, local (a,b) -> CSC value slot, size (nele * 576)

    // === FINALIZE MESH: BUILD DOF MAPS, CENTROIDS, CSC PATTERN & UNIFORMITY CHECK ===
    // Must be called after populating coords, conn, supports, and nodal_loads.
    void finalize() {
        // --- Step 1: Set counts and deduplicate Dirichlet support node lists ---
        nnodes = static_cast<int>(coords.size());
        nele = static_cast<int>(conn.size());
        ndof = 3 * nnodes;

        auto dedup = [](std::vector<int>& v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        };
        dedup(supp_x);
        dedup(supp_y);
        dedup(supp_z);

        // --- Step 2: Build element DOF location matrix `lm` and element centroids ---
        lm.resize(nele);
        centroids.resize(nele);
        for (int e = 0; e < nele; ++e) {
            double cx = 0.0, cy = 0.0, cz = 0.0;
            for (int a = 0; a < 8; ++a) {
                int n = conn[e][a];
                lm[e][3 * a]     = 3 * n;
                lm[e][3 * a + 1] = 3 * n + 1;
                lm[e][3 * a + 2] = 3 * n + 2;
                cx += coords[n][0];
                cy += coords[n][1];
                cz += coords[n][2];
            }
            centroids[e] = {cx * 0.125, cy * 0.125, cz * 0.125};
        }

        // --- Step 3: Partition global DOFs into free (`free_dof`) vs fixed (`supp_dof`) ---
        std::vector<char> is_fixed(ndof, 0);
        for (int n : supp_x) is_fixed[3 * n] = 1;
        for (int n : supp_y) is_fixed[3 * n + 1] = 1;
        for (int n : supp_z) is_fixed[3 * n + 2] = 1;

        free_dof.clear();
        supp_dof.clear();
        dof_to_free.assign(ndof, -1);
        for (int d = 0; d < ndof; ++d) {
            if (is_fixed[d]) {
                supp_dof.push_back(d);
            } else {
                dof_to_free[d] = static_cast<int>(free_dof.size());
                free_dof.push_back(d);
            }
        }
        nfree = static_cast<int>(free_dof.size());

        // --- Step 4: Assemble free external load vector Pf and sparse K_ff pattern ---
        rebuild_load_vector();
        build_lower_csc_pattern();

        // --- Step 5: Detect mesh uniformity (all bricks identical up to translation) ---
        // Detect whether all H8 elements are congruent translations of conn[0]
        is_uniform = true;
        if (nele > 1 && static_cast<int>(conn.size()) == nele) {
            std::array<std::array<double, 3>, 7> ref_d{};
            const auto& p00 = coords[conn[0][0]];
            double scale = 0.0;
            for (int a = 1; a < 8; ++a) {
                const auto& pa = coords[conn[0][a]];
                for (int d = 0; d < 3; ++d) {
                    ref_d[a - 1][d] = pa[d] - p00[d];
                    scale = std::max(scale, std::abs(ref_d[a - 1][d]));
                }
            }
            const double tol = 1e-7 * std::max(1.0, scale);
            for (int e = 1; e < nele && is_uniform; ++e) {
                const auto& pe0 = coords[conn[e][0]];
                for (int a = 1; a < 8 && is_uniform; ++a) {
                    const auto& pea = coords[conn[e][a]];
                    for (int d = 0; d < 3; ++d) {
                        if (std::abs((pea[d] - pe0[d]) - ref_d[a - 1][d]) > tol) {
                            is_uniform = false;
                            break;
                        }
                    }
                }
            }
        }
    }

    // === REBUILD EXTERNAL LOAD VECTOR `Pf` ON FREE DOFS ===
    void rebuild_load_vector() {
        std::vector<double> P_full(ndof, 0.0);
        for (const auto& ld : nodal_loads) {
            P_full[3 * ld.node]     += ld.fx;
            P_full[3 * ld.node + 1] += ld.fy;
            P_full[3 * ld.node + 2] += ld.fz;
        }
        Pf.resize(nfree);
        for (int i = 0; i < nfree; ++i) Pf[i] = P_full[free_dof[i]];
    }

    // === OVERWRITE ALL LOADED NODES WITH A UNIFORM FORCE (USED BY LOADING UQ) ===
    void set_uniform_nodal_load(double fx, double fy, double fz) {
        for (auto& ld : nodal_loads) {
            ld.fx = fx; ld.fy = fy; ld.fz = fz;
        }
        rebuild_load_vector();
    }

    // === BUILD LOWER-TRIANGULAR CSC SPARSITY GRAPH & ELEMENT SCATTER TABLE ===
    // Constructs the exact symbolic nonzero structure of symmetric K_ff so that
    // every Newton-Raphson assembly reduces to direct O(1) additions into a flat
    // CSC values array (no binary search or triplet sorting during solves).
    void build_lower_csc_pattern() {
        // --- Step 1: Collect lower-triangular row indices per free column ---
        // Build sorted unique lower-triangular row lists per column of Kff (row >= col)
        std::vector<std::vector<int>> col_rows(nfree);
        for (int c = 0; c < nfree; ++c) col_rows[c].reserve(81);

        int fd[24];
        for (int e = 0; e < nele; ++e) {
            for (int a = 0; a < 24; ++a) fd[a] = dof_to_free[lm[e][a]];
            for (int b = 0; b < 24; ++b) {
                int col = fd[b];
                if (col < 0) continue;
                auto& cr = col_rows[col];
                for (int a = 0; a < 24; ++a) {
                    int row = fd[a];
                    if (row >= col) cr.push_back(row);
                }
            }
        }

        // --- Step 2: Sort/deduplicate columns and pack into flat CSC arrays ---
        csc_col_starts.resize(nfree + 1);
        csc_col_starts[0] = 0;
        for (int c = 0; c < nfree; ++c) {
            auto& cr = col_rows[c];
            std::sort(cr.begin(), cr.end());
            cr.erase(std::unique(cr.begin(), cr.end()), cr.end());
            csc_col_starts[c + 1] = csc_col_starts[c] + static_cast<long>(cr.size());
        }
        csc_nnz = static_cast<std::size_t>(csc_col_starts[nfree]);
        csc_row_indices.resize(csc_nnz);
        for (int c = 0; c < nfree; ++c) {
            long pos = csc_col_starts[c];
            for (int r : col_rows[c]) csc_row_indices[pos++] = r;
        }

        // --- Step 3: Precompute per-element 24x24 -> CSC index scatter table ---
        // Precompute element-to-CSC scatter indices (only lower triangle row >= col)
        elem_csc_idx.assign(static_cast<std::size_t>(nele) * 576, -1);
        for (int e = 0; e < nele; ++e) {
            for (int a = 0; a < 24; ++a) fd[a] = dof_to_free[lm[e][a]];
            for (int a = 0; a < 24; ++a) {
                int row = fd[a];
                if (row < 0) continue;
                for (int b = 0; b < 24; ++b) {
                    int col = fd[b];
                    if (col < 0 || row < col) continue;
                    long beg = csc_col_starts[col];
                    long end = csc_col_starts[col + 1];
                    auto it = std::lower_bound(
                        csc_row_indices.begin() + beg,
                        csc_row_indices.begin() + end,
                        row
                    );
                    elem_csc_idx[static_cast<std::size_t>(e) * 576 + a * 24 + b] =
                        static_cast<int>(it - csc_row_indices.begin());
                }
            }
        }
    }
};

// ============================================================================
// 3. 3D FEAP MESH FILE PARSER
// ============================================================================
// Reads standard 1-based FEAP ASCII decks containing COORdinates, ELEMents
// (8-node bricks), BOUNdary conditions, and FORCes, converting IDs to 0-based
// indexing and optionally extracting structured grid metadata (`! GRID nx ny nz`).
inline FEMesh3D parse_feap_mesh_3d(const std::string& filepath) {
    // --- Step 1: Open FEAP input file and initialize temporary record buffers ---
    std::ifstream ifs(filepath);
    if (!ifs) throw std::runtime_error("Cannot open 3D FEAP mesh file: " + filepath);

    struct NodeRec { int id; double x, y, z; };
    struct ElemRec { int id; std::array<int, 8> nodes; };
    std::vector<NodeRec> node_recs;
    std::vector<ElemRec> elem_recs;
    FEMesh3D mesh;

    // --- Step 2: Stream lines and dispatch by active FEAP keyword section ---
    std::string line, section;
    while (std::getline(ifs, line)) {
        auto trim = [](std::string s) {
            const char* ws = " \t\r\n";
            auto b = s.find_first_not_of(ws);
            if (b == std::string::npos) return std::string{};
            auto e = s.find_last_not_of(ws);
            return s.substr(b, e - b + 1);
        };
        std::string s = trim(line);
        if (s.empty()) continue;

        // Parse optional `! GRID nelx nely nelz` metadata comment lines
        if (s[0] == '!' || s[0] == '#') {
            // Optional structured grid metadata comment: "! GRID nelx nely nelz" or "# GRID nelx nely nelz"
            std::istringstream gss(s.substr(1));
            std::string tag;
            int gx = 0, gy = 0, gz = 0;
            if ((gss >> tag >> gx >> gy >> gz) && (tag == "GRID" || tag == "grid") && gx > 0 && gy > 0 && gz > 0) {
                mesh.nelx = gx;
                mesh.nely = gy;
                mesh.nelz = gz;
            }
            continue;
        }

        // Detect FEAP section headers (case-insensitive 4-letter prefixes)
        std::string low = s;
        for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (low.rfind("feap", 0) == 0) { section = "header"; continue; }
        if (low.rfind("coor", 0) == 0) { section = "coords"; continue; }
        if (low.rfind("elem", 0) == 0) { section = "elems"; continue; }
        if (low.rfind("boun", 0) == 0) { section = "boun"; continue; }
        if (low.rfind("forc", 0) == 0) { section = "force"; continue; }
        if (low.rfind("mate", 0) == 0 || low.rfind("para", 0) == 0 ||
            low.rfind("end", 0) == 0 || low.rfind("stop", 0) == 0 ||
            low.rfind("inte", 0) == 0 || low.rfind("soli", 0) == 0) {
            section.clear();
            continue;
        }

        // Parse numeric data rows for the active section (1-based -> 0-based IDs)
        std::istringstream ss(s);
        if (section == "coords") {
            int id, gen; double x, y, z;
            if (ss >> id >> gen >> x >> y >> z) node_recs.push_back({id, x, y, z});
        } else if (section == "elems") {
            int id, gen, mat;
            std::array<int, 8> n{};
            if (ss >> id >> gen >> mat >> n[0] >> n[1] >> n[2] >> n[3] >> n[4] >> n[5] >> n[6] >> n[7]) {
                for (int k = 0; k < 8; ++k) n[k] -= 1;
                elem_recs.push_back({id, n});
            }
        } else if (section == "boun") {
            int id, gen, bx, by, bz;
            if (ss >> id >> gen >> bx >> by >> bz) {
                int nid = id - 1;
                if (bx != 0) mesh.supp_x.push_back(nid);
                if (by != 0) mesh.supp_y.push_back(nid);
                if (bz != 0) mesh.supp_z.push_back(nid);
            }
        } else if (section == "force") {
            int id, gen; double fx, fy, fz;
            if (ss >> id >> gen >> fx >> fy >> fz) {
                mesh.nodal_loads.push_back({id - 1, fx, fy, fz});
            }
        }
    }

    // --- Step 3: Sort records by FEAP ID and pack contiguous mesh arrays ---
    std::sort(node_recs.begin(), node_recs.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
    std::sort(elem_recs.begin(), elem_recs.end(), [](const auto& a, const auto& b) { return a.id < b.id; });

    mesh.coords.resize(node_recs.size());
    for (std::size_t i = 0; i < node_recs.size(); ++i)
        mesh.coords[i] = {node_recs[i].x, node_recs[i].y, node_recs[i].z};
    mesh.conn.resize(elem_recs.size());
    for (std::size_t i = 0; i < elem_recs.size(); ++i)
        mesh.conn[i] = elem_recs[i].nodes;

    // --- Step 4: Infer structured Cartesian (nelx, nely, nelz) if not annotated ---
    // Infer structured grid dimensions (nelx, nely, nelz) if not already provided by ! GRID header
    if (mesh.nelx * mesh.nely * mesh.nelz != static_cast<int>(mesh.conn.size())) {
        auto count_unique = [&](int axis) {
            std::vector<double> vals(mesh.coords.size());
            for (std::size_t i = 0; i < mesh.coords.size(); ++i)
                vals[i] = std::round(mesh.coords[i][axis] * 1e6) * 1e-6;
            std::sort(vals.begin(), vals.end());
            vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
            return static_cast<int>(vals.size());
        };
        int ux = count_unique(0), uy = count_unique(1), uz = count_unique(2);
        if ((ux - 1) * (uy - 1) * (uz - 1) == static_cast<int>(mesh.conn.size())) {
            mesh.nelx = ux - 1;
            mesh.nely = uy - 1;
            mesh.nelz = uz - 1;
        }
    }

    // --- Step 5: Finalize DOF maps, load vector, and CSC sparsity structure ---
    mesh.finalize();
    return mesh;
}

// ============================================================================
// 4. PASSIVE SOLID END-CAP ELEMENT SELECTOR
// ============================================================================
// Selects elements whose centroids lie within centered square boxes of
// half-width `half_width` in XY and thickness `height` at the bottom (zmin)
// and top (zmax) faces — used to keep load/support pads solid in columns.
inline std::vector<int> get_end_cap_solid_elements(
    const FEMesh3D& mesh, double half_width, double height) {
    // --- Compute mesh axis-aligned bounding box and XY center ---
    double xmin = mesh.coords[0][0], xmax = xmin;
    double ymin = mesh.coords[0][1], ymax = ymin;
    double zmin = mesh.coords[0][2], zmax = zmin;
    for (const auto& p : mesh.coords) {
        xmin = std::min(xmin, p[0]); xmax = std::max(xmax, p[0]);
        ymin = std::min(ymin, p[1]); ymax = std::max(ymax, p[1]);
        zmin = std::min(zmin, p[2]); zmax = std::max(zmax, p[2]);
    }
    const double xc0 = 0.5 * (xmin + xmax);
    const double yc0 = 0.5 * (ymin + ymax);

    // --- Collect all elements inside the bottom or top end-cap box ---
    std::vector<int> solid;
    for (int e = 0; e < mesh.nele; ++e) {
        const auto& c = mesh.centroids[e];
        bool in_xy = (std::abs(c[0] - xc0) <= half_width + 1e-6) &&
                     (std::abs(c[1] - yc0) <= half_width + 1e-6);
        bool in_z = ((c[2] - zmin) <= height + 1e-6) || ((zmax - c[2]) <= height + 1e-6);
        if (in_xy && in_z) solid.push_back(e);
    }
    return solid;
}

}  // namespace rto3d
