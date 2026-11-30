#pragma once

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

inline int& custom_num_threads() {
    static int n = 0;
    return n;
}

inline int get_num_threads() {
    if (custom_num_threads() > 0) return custom_num_threads();
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 4;
#endif
}

inline void set_num_threads(int n) {
    custom_num_threads() = n > 0 ? n : 0;
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#endif
}

#ifndef _OPENMP
class PersistentThreadPool {
public:
    static PersistentThreadPool& instance() {
        static PersistentThreadPool pool;
        return pool;
    }

    template <typename Func>
    void parallel_for(std::size_t n, Func&& fn, int requested_threads = 0) {
        if (n == 0) return;
        int nt = requested_threads > 0 ? requested_threads : get_num_threads();
        nt = std::min(nt, static_cast<int>(workers_.size()) + 1);
        if (nt <= 1 || n < 64) {
            for (std::size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        nt = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(nt), n));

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

        // Main thread runs chunk 0
        const std::size_t end0 = std::min(n, chunk);
        for (std::size_t i = 0; i < end0; ++i) fn(i);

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

    void worker_loop(int tid) {
        std::size_t my_gen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_start_.wait(lk, [&]() { return generation_ != my_gen; });
            my_gen = generation_;
            if (stop_) return;
            if (tid >= n_threads_) continue;
            auto invoke = invoke_;
            void* ctx = ctx_;
            const std::size_t start = static_cast<std::size_t>(tid) * chunk_;
            const std::size_t end = std::min(n_total_, start + chunk_);
            lk.unlock();

            if (start < end) invoke(ctx, start, end);

            if (done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == active_workers_) {
                std::lock_guard<std::mutex> dlk(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::size_t generation_ = 0;
    bool stop_ = false;
    bool busy_ = false;
    int active_workers_ = 0;
    int n_threads_ = 1;
    std::size_t n_total_ = 0;
    std::size_t chunk_ = 0;
    void* ctx_ = nullptr;
    void (*invoke_)(void*, std::size_t, std::size_t) = nullptr;
    std::atomic<int> done_count_{0};
};
#endif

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
