#pragma once

// ============================================================================
// parallel.hpp — Lightweight Thread-Pool & OpenMP Parallel-For Abstraction
// ============================================================================
// Provides a unified `parallel_for(n, fn)` utility used across 3D element
// assembly, density filtering, Heaviside projection, and UQ sensitivity
// loops:
//   - When compiled with OpenMP (`_OPENMP`), dispatches directly to
//     `#pragma omp parallel for schedule(static)`.
//   - Otherwise (e.g., Apple Clang on macOS without libomp), uses a
//     zero-allocation `PersistentThreadPool` singleton so worker threads stay
//     warm across thousands of Newton-Raphson and MMA iterations without
//     repeated OS thread-creation overhead.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace rto3d {

// ============================================================================
// 1. GLOBAL THREAD-COUNT CONFIGURATION
// ============================================================================

// Internal process-wide override for thread count (0 = auto-detect hardware)
inline int& custom_num_threads() {
    static int n = 0;
    return n;
}

// Query effective number of worker threads (user override > OpenMP > CPU cores)
inline int get_num_threads() {
    if (custom_num_threads() > 0) return custom_num_threads();
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 4;
#endif
}

// Set desired thread count for subsequent parallel_for calls (n <= 0 resets to auto)
inline void set_num_threads(int n) {
    custom_num_threads() = n > 0 ? n : 0;
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#endif
}

// ============================================================================
// 2. PERSISTENT C++17 THREAD POOL (FALLBACK WHEN OPENMP IS UNAVAILABLE)
// ============================================================================
#ifndef _OPENMP
class PersistentThreadPool {
public:
    // Singleton accessor: spawns (hardware_concurrency - 1) background workers once
    static PersistentThreadPool& instance() {
        static PersistentThreadPool pool;
        return pool;
    }

    // Execute `fn(i)` for i in [0, n) split into contiguous static chunks across
    // the calling thread (chunk 0) and up to (nt - 1) persistent worker threads.
    template <typename Func>
    void parallel_for(std::size_t n, Func&& fn, int requested_threads = 0) {
        // --- Step 1: Fast serial path for empty or small loops ---
        if (n == 0) return;
        int nt = requested_threads > 0 ? requested_threads : get_num_threads();
        nt = std::min(nt, static_cast<int>(workers_.size()) + 1);
        if (nt <= 1 || n < 64) {
            for (std::size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        nt = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(nt), n));

        // --- Step 2: Acquire pool lock and guard against nested parallelism ---
        std::unique_lock<std::mutex> lk(mtx_);
        // If nested call occurs, run serially to avoid deadlock
        if (busy_) {
            lk.unlock();
            for (std::size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        busy_ = true;
        active_workers_ = nt - 1;
        n_total_ = n;
        n_threads_ = nt;
        const std::size_t chunk = (n + static_cast<std::size_t>(nt) - 1) / static_cast<std::size_t>(nt);
        chunk_ = chunk;

        // --- Step 3: Publish stack-allocated type-erased functor & wake workers ---
        // Type-erased lightweight invocation pointer (zero heap alloc)
        struct Runner {
            const Func* f;
            static void run(void* ctx, std::size_t s, std::size_t e) {
                const Func& ref = *static_cast<const Runner*>(ctx)->f;
                for (std::size_t i = s; i < e; ++i) ref(i);
            }
        };
        Runner runner{&fn};
        ctx_ = &runner;
        invoke_ = &Runner::run;
        done_count_.store(0, std::memory_order_relaxed);
        ++generation_;
        cv_start_.notify_all();
        lk.unlock();

        // --- Step 4: Execute chunk 0 on the calling (main) thread ---
        // Main thread runs chunk 0
        const std::size_t end0 = std::min(n, chunk);
        for (std::size_t i = 0; i < end0; ++i) fn(i);

        // --- Step 5: Barrier synchronization waiting for all active workers ---
        // Wait for worker threads to complete
        if (active_workers_ > 0) {
            std::unique_lock<std::mutex> dlk(mtx_);
            cv_done_.wait(dlk, [&]() {
                return done_count_.load(std::memory_order_acquire) == active_workers_;
            });
            busy_ = false;
        } else {
            std::lock_guard<std::mutex> dlk(mtx_);
            busy_ = false;
        }
    }

private:
    // --- Lifecycle: Spawn persistent workers on construction, join cleanly on exit ---
    PersistentThreadPool() {
        unsigned int hw = std::thread::hardware_concurrency();
        int n_workers = (hw > 1) ? static_cast<int>(hw) - 1 : 0;
        workers_.reserve(n_workers);
        for (int t = 1; t <= n_workers; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~PersistentThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    // --- Worker thread main loop: wait for next generation, run assigned slice, signal done ---
    void worker_loop(int tid) {
        std::size_t my_gen = 0;
        while (true) {
            // Wait until the master increments `generation_` (new dispatch or shutdown)
            std::unique_lock<std::mutex> lk(mtx_);
            cv_start_.wait(lk, [&]() { return generation_ != my_gen; });
            my_gen = generation_;
            if (stop_) return;
            if (tid >= n_threads_) continue;

            // Snapshot dispatch parameters before releasing lock
            auto invoke = invoke_;
            void* ctx = ctx_;
            const std::size_t start = static_cast<std::size_t>(tid) * chunk_;
            const std::size_t end = std::min(n_total_, start + chunk_);
            lk.unlock();

            // Execute this worker's contiguous index range [start, end)
            if (start < end) invoke(ctx, start, end);

            // Last finishing worker notifies the main thread waiting on cv_done_
            if (done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == active_workers_) {
                std::lock_guard<std::mutex> dlk(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    // --- Pool synchronization state & current dispatch descriptors ---
    std::vector<std::thread> workers_;   // Persistent OS worker threads (tids 1 .. hw-1)
    std::mutex mtx_;                     // Protects dispatch state and condition variables
    std::condition_variable cv_start_;   // Wakes workers when a new parallel_for generation begins
    std::condition_variable cv_done_;    // Signals main thread once all active workers finish
    std::size_t generation_ = 0;         // Monotonic dispatch counter to avoid spurious wakeups
    bool stop_ = false;                  // Shutdown flag set by destructor
    bool busy_ = false;                  // Re-entrancy guard (forces nested calls to run serially)
    int active_workers_ = 0;             // Number of workers participating in the current dispatch
    int n_threads_ = 1;                  // Total threads (main + active workers) for current dispatch
    std::size_t n_total_ = 0;            // Total loop iterations n
    std::size_t chunk_ = 0;              // Static chunk size per thread
    void* ctx_ = nullptr;                // Pointer to stack-allocated Runner holding user functor
    void (*invoke_)(void*, std::size_t, std::size_t) = nullptr;  // Type-erased range runner
    std::atomic<int> done_count_{0};     // Atomic counter of completed workers for current dispatch
};
#endif

// ============================================================================
// 3. PUBLIC PARALLEL-FOR ENTRY POINT
// ============================================================================

// Execute `fn(i)` in parallel over i = 0 .. n-1 using OpenMP or PersistentThreadPool.
template <typename Func>
inline void parallel_for(std::size_t n, Func&& fn, int requested_threads = 0) {
    if (n == 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        fn(i);
    }
#else
    PersistentThreadPool::instance().parallel_for(n, std::forward<Func>(fn), requested_threads);
#endif
}

}  // namespace rto3d
