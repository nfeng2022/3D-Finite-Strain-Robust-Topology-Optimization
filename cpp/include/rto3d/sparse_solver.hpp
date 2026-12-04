#pragma once

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#if defined(__APPLE__) && !defined(RTO3D_USE_EIGEN)
#define RTO3D_USE_ACCELERATE 1
#include <Accelerate/Accelerate.h>
#elif defined(RTO3D_USE_EIGEN)
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#else
#error "Compile on macOS with -framework Accelerate, or define RTO3D_USE_EIGEN with Eigen3 headers."
#endif

namespace rto3d {

/**
 * High-performance symmetric sparse direct solver for 3D finite-strain FEM.
 *
 * On macOS (Apple Accelerate):
 *   - Uses MeTiS Nested Dissection ordering (SparseOrderMetis) for minimal 3D fill-in
 *     (typically 5x-15x faster than default AMD on 3D brick meshes).
 *   - Primary numeric factorization: supernodal BLAS3 Cholesky (SparseFactorizationCholesky).
 *   - Automatic fallback to pivoted LDL^T (SparseFactorizationLDLT) whenever the tangent
 *     stiffness is indefinite (e.g. near buckling / negative-eigenvalue states).
 *
 * On Linux/Windows (Eigen3):
 *   - Uses Eigen::SimplicialLDLT with AMD/COLAMD ordering and cached symbolic pattern.
 */
class SymmetricSparseSolver {
public:
    SymmetricSparseSolver() = default;
    ~SymmetricSparseSolver() { cleanup(); }

    SymmetricSparseSolver(const SymmetricSparseSolver&) = delete;
    SymmetricSparseSolver& operator=(const SymmetricSparseSolver&) = delete;

    void analyze(int n, const std::vector<long>& col_starts, const std::vector<int>& row_indices) {
        cleanup();
        n_ = n;
        col_starts_ = col_starts;
        row_indices_ = row_indices;

#ifdef RTO3D_USE_ACCELERATE
        structure_.rowCount = n_;
        structure_.columnCount = n_;
        structure_.columnStarts = col_starts_.data();
        structure_.rowIndices = row_indices_.data();
        structure_.attributes.kind = SparseSymmetric;
        structure_.attributes.triangle = SparseLowerTriangle;
        structure_.attributes.transpose = false;
        structure_.blockSize = 1;

        sfopts_ = SparseSymbolicFactorOptions{};
        sfopts_.control = SparseDefaultControl;
        sfopts_.orderMethod = SparseOrderMetis;
        sfopts_.order = nullptr;
        sfopts_.ignoreRowsAndColumns = nullptr;
        sfopts_.malloc = std::malloc;
        sfopts_.free = std::free;
        sfopts_.reportError = nullptr;

        symbolic_chol_ = SparseFactor(SparseFactorizationCholesky, structure_, sfopts_);
        if (symbolic_chol_.status != SparseStatusOK) {
            sfopts_.orderMethod = SparseOrderDefault;
            symbolic_chol_ = SparseFactor(SparseFactorizationCholesky, structure_, sfopts_);
        }
        if (symbolic_chol_.status != SparseStatusOK) {
            throw std::runtime_error("Accelerate SparseFactor Cholesky symbolic analysis failed.");
        }
        has_symbolic_ = true;
        has_symbolic_ldlt_ = false;
#elif defined(RTO3D_USE_EIGEN)
        has_symbolic_ = false;
#endif
    }

    bool factorize(const std::vector<double>& values) {
#ifdef RTO3D_USE_ACCELERATE
        if (has_numeric_) {
            SparseCleanup(numeric_);
            has_numeric_ = false;
        }
        values_buf_ = values;
        SparseMatrix_Double A{structure_, values_buf_.data()};

        // Fast path: supernodal Cholesky (valid for SPD tangent stiffness)
        numeric_ = SparseFactor(symbolic_chol_, A);
        if (numeric_.status == SparseStatusOK) {
            has_numeric_ = true;
            is_ldlt_ = false;
            return true;
        }
        SparseCleanup(numeric_);

        // Fallback: pivoted symmetric indefinite LDL^T (built lazily with deterministic
        // SparseOrderAMD to avoid an Apple Accelerate ARM64 libSparse bug where
        // SparseFactorizationLDLT + SparseOrderMetis intermittently raises SIGBUS/SIGILL
        // on large 300k+ DOF 3D meshes).
        if (!has_symbolic_ldlt_) {
            SparseSymbolicFactorOptions ldlt_opts = sfopts_;
            ldlt_opts.orderMethod = SparseOrderAMD;
            symbolic_ldlt_ = SparseFactor(SparseFactorizationLDLT, structure_, ldlt_opts);
            if (symbolic_ldlt_.status != SparseStatusOK) {
                throw std::runtime_error("Accelerate SparseFactor LDLT symbolic analysis failed.");
            }
            has_symbolic_ldlt_ = true;
        }
        numeric_ = SparseFactor(symbolic_ldlt_, A);
        if (numeric_.status != SparseStatusOK) {
            SparseCleanup(numeric_);
            has_numeric_ = false;
            is_ldlt_ = false;
            return false;
        }
        has_numeric_ = true;
        is_ldlt_ = true;
        return true;
#elif defined(RTO3D_USE_EIGEN)
        std::vector<Eigen::Triplet<double>> trips;
        trips.reserve(row_indices_.size());
        for (int col = 0; col < n_; ++col) {
            for (long p = col_starts_[col]; p < col_starts_[col + 1]; ++p) {
                trips.emplace_back(row_indices_[p], col, values[p]);
            }
        }
        Eigen::SparseMatrix<double> A(n_, n_);
        A.setFromTriplets(trips.begin(), trips.end());
        if (!has_symbolic_) {
            solver_.analyzePattern(A);
            has_symbolic_ = true;
        }
        solver_.factorize(A);
        has_numeric_ = (solver_.info() == Eigen::Success);
        return has_numeric_;
#endif
    }

    void solve(const std::vector<double>& b, std::vector<double>& x) const {
        if (!has_numeric_) throw std::runtime_error("SymmetricSparseSolver::solve called before factorize.");
        x.resize(n_);
#ifdef RTO3D_USE_ACCELERATE
        DenseVector_Double bv{n_, const_cast<double*>(b.data())};
        DenseVector_Double xv{n_, x.data()};
        SparseSolve(numeric_, bv, xv);
#elif defined(RTO3D_USE_EIGEN)
        Eigen::Map<const Eigen::VectorXd> bm(b.data(), n_);
        Eigen::Map<Eigen::VectorXd> xm(x.data(), n_);
        xm = solver_.solve(bm);
#endif
    }

    void solve_multi(int ncols, const std::vector<double>& B_colmajor,
                     std::vector<double>& X_colmajor) const {
        if (!has_numeric_) throw std::runtime_error("SymmetricSparseSolver::solve_multi called before factorize.");
        if (ncols <= 0) { X_colmajor.clear(); return; }
        X_colmajor.resize(static_cast<std::size_t>(n_) * ncols);
#ifdef RTO3D_USE_ACCELERATE
        if (is_ldlt_) {
            // Solve column-by-column via DenseVector_Double on pivoted LDL^T.
            for (int c = 0; c < ncols; ++c) {
                const std::size_t off = static_cast<std::size_t>(c) * static_cast<std::size_t>(n_);
                DenseVector_Double bv{n_, const_cast<double*>(B_colmajor.data() + off)};
                DenseVector_Double xv{n_, X_colmajor.data() + off};
                SparseSolve(numeric_, bv, xv);
            }
        } else {
            // SPD Cholesky: chunk <= 16 columns for full BLAS3 throughput.
            constexpr int kMaxChunk = 16;
            SparseAttributes_t mattr{};
            mattr.kind = SparseOrdinary;
            for (int c0 = 0; c0 < ncols; c0 += kMaxChunk) {
                const int nc = std::min(kMaxChunk, ncols - c0);
                const std::size_t off = static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_);
                DenseMatrix_Double Bm{n_, nc, n_, mattr, const_cast<double*>(B_colmajor.data() + off)};
                DenseMatrix_Double Xm{n_, nc, n_, mattr, X_colmajor.data() + off};
                SparseSolve(numeric_, Bm, Xm);
            }
        }
#elif defined(RTO3D_USE_EIGEN)
        Eigen::Map<const Eigen::MatrixXd> Bm(B_colmajor.data(), n_, ncols);
        Eigen::Map<Eigen::MatrixXd> Xm(X_colmajor.data(), n_, ncols);
        Xm = solver_.solve(Bm);
#endif
    }

    void cleanup() {
#ifdef RTO3D_USE_ACCELERATE
        if (has_numeric_) { SparseCleanup(numeric_); has_numeric_ = false; }
        if (has_symbolic_ldlt_) { SparseCleanup(symbolic_ldlt_); has_symbolic_ldlt_ = false; }
        if (has_symbolic_) {
            SparseCleanup(symbolic_chol_);
            has_symbolic_ = false;
        }
#else
        has_numeric_ = false;
        has_symbolic_ = false;
#endif
    }

private:
    int n_ = 0;
    std::vector<long> col_starts_;
    std::vector<int> row_indices_;
    bool has_symbolic_ = false;
    bool has_symbolic_ldlt_ = false;
    bool has_numeric_ = false;
    bool is_ldlt_ = false;

#ifdef RTO3D_USE_ACCELERATE
    SparseMatrixStructure structure_{};
    SparseSymbolicFactorOptions sfopts_{};
    SparseOpaqueSymbolicFactorization symbolic_chol_{};
    SparseOpaqueSymbolicFactorization symbolic_ldlt_{};
    SparseOpaqueFactorization_Double numeric_{};
    std::vector<double> values_buf_;
#elif defined(RTO3D_USE_EIGEN)
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver_;
#endif
};

}  // namespace rto3d
