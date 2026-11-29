#pragma once

#include <algorithm>
#include <cstddef>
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

inline void set_num_threads(int n) {
    custom_num_threads() = n > 0 ? n : 0;
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#endif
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

template <typename Func>
inline void parallel_for(std::size_t n, Func&& fn, int requested_threads = 0) {
    if (n == 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        fn(i);
    }
#else
    int nthreads = requested_threads > 0 ? requested_threads : get_num_threads();
    if (nthreads <= 1 || n < 64) {
        for (std::size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    nthreads = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(nthreads), n));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(nthreads - 1));
    const std::size_t chunk = (n + static_cast<std::size_t>(nthreads) - 1) / static_cast<std::size_t>(nthreads);
    for (int t = 1; t < nthreads; ++t) {
        const std::size_t start = static_cast<std::size_t>(t) * chunk;
        const std::size_t end = std::min(n, start + chunk);
        if (start >= end) break;
        workers.emplace_back([start, end, &fn]() {
            for (std::size_t i = start; i < end; ++i) fn(i);
        });
    }
    const std::size_t end0 = std::min(n, chunk);
    for (std::size_t i = 0; i < end0; ++i) fn(i);
    for (auto& w : workers) w.join();
#endif
}

}  // namespace rto3d
