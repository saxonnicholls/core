#define main bench_main
#include "../../benchmarks/tracking/kalman_benchmark.cpp"
#undef main
int main()
{
    std::vector<record> a(n), b(n);
    core(a);
    by_hand(b);
    std::printf("sizeof(record) %zu, fields %zu\n", sizeof(record), sizeof(state) + 2 * 8 + 4 * 8 + 8 * 8 + 2 * 8);
    int shown = 0;
    auto cmp = [&](std::size_t k, const char* what, const double* x, const double* y, int cnt) {
        for (int i = 0; i < cnt; ++i)
            if (std::memcmp(&x[i], &y[i], 8) != 0 && shown < 25) { ++shown; std::printf("rec %zu %s[%d]: core %a hand %a\n", k, what, i, x[i], y[i]); }
    };
    std::size_t bad = 0;
    for (std::size_t k = 0; k < n; ++k) {
        if (std::memcmp(&a[k], &b[k], sizeof(record)) != 0) ++bad;
        cmp(k, "mean", a[k].posterior.mean.elements.data(), b[k].posterior.mean.elements.data(), 4);
        cmp(k, "cov", a[k].posterior.covariance.elements.data(), b[k].posterior.covariance.elements.data(), 16);
        cmp(k, "nu", a[k].innovation.elements.data(), b[k].innovation.elements.data(), 2);
        cmp(k, "S", a[k].innovation_covariance.elements.data(), b[k].innovation_covariance.elements.data(), 4);
        cmp(k, "K", a[k].gain.elements.data(), b[k].gain.elements.data(), 8);
        cmp(k, "d2", &a[k].distance2, &b[k].distance2, 1);
        cmp(k, "ll", &a[k].log_likelihood, &b[k].log_likelihood, 1);
    }
    std::printf("records differing (memcmp) %zu of %zu, fields shown %d\n", bad, n, shown);
    return 0;
}
