#pragma once
#include "simulation/waves.hpp"

constexpr int D = 32;
using X = array<double, D>;
using Score = array<X, 2>;
using Tape = array<double, 40>;
struct Policy {
    Score w{};
    bool silent = false;
    void write(ostream &out) const {
        out << setprecision(17) << silent;
        for (auto &x : w)
            for (double v : x)
                out << ' ' << v;
        out << '\n';
    }
    void read(istream &in) {
        in >> silent;
        for (auto &x : w)
            for (double &v : x)
                in >> v;
        assert(in);
    }
};
struct Trial {
    Score grad{};
    double flow = 0, us = 0;
    int tow = 0, steps = 0, calls = 0, nd = 0, async = 0, shorts = 0, hold = 0, p95 = 0, finish = 0,
        ready = 0, wait = 0, empty = 0, load = 0, firstCrew = -1, firstFleet = -1;
};
void axpy(X &d, double c, const X &x) {
    for (int j = 0; j < D; j++)
        d[j] += c * x[j];
}
struct Choices {
    int n = 0;
    X feature[2 * K]{};
    double p[2 * K]{};
};
int sample(Trial &z, const Policy &pi, int who, int n, const X *x, const double *bias, double u,
           Choices *record = nullptr) {
    assert(0 < n && n <= 2 * K);
    double logits[2 * K];
    for (int i = 0; i < n; i++)
        logits[i] = bias[i] + inner_product(x[i].begin(), x[i].end(), pi.w[who].begin(), 0.);
    int a = max_element(logits, logits + n) - logits;
    if (u < 0)
        return a;
    double top = logits[a], sum = 0;
    for (int i = 0; i < n; i++)
        sum += (logits[i] = exp(logits[i] - top));
    for (int i = 0; i < n; i++) {
        logits[i] /= sum;
        axpy(z.grad[who], -logits[i], x[i]);
    }
    if (record) {
        record->n = n;
        copy(x, x + n, record->feature);
        copy(logits, logits + n, record->p);
    }
    a = 0;
    while (a < n - 1 && u >= logits[a]) {
        u -= logits[a];
        a++;
    }
    axpy(z.grad[who], 1, x[a]);
    return a;
}
struct Message {
    double duration = 0, tow = 0, relief = 0;
    int issued = 0;
};
void fillTape(Tape &t, mt19937 &rng) {
    for (double &x : t)
        x = (double(rng()) + .5) / 4294967296.;
}
using LongTape = array<double, 96>;
