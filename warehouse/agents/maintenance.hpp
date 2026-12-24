#pragma once
#include "agents/policy.hpp"

// No future orders or service realizations enter either local observation.
int pickCrew(Simulator &sim, State &s, const vector<int> &act, const Policy &pi, Trial &z, double u,
             Message &msg, int fixed, Choices *record = nullptr) {
    Graph &g = sim.g;
    int choice = sim.simple(act) - 1;
    if (fixed == 4)
        choice = sim.clearance(s, act) - 1;
    auto v = sim.encode(s, act);
    X feat[2 * K];
    double bias[2 * K];
    double f = 10. / g.f, b = bits(s.mask | s.off) * f / 4;
    int i = 0;
    double pressure[2 * K];
    for (auto &c : v) {
        auto a = g.fault[c.a / 4];
        double t = bool(c.a & 2), o = bool(s.off & (1 << (c.a / 4)));
        double r = a.r / 90., h = a.c / 90., rho = double(a.c) / a.r;
        double den = max(1., double(s.pending.size()));
        double lost = pi.silent ? 0 : c.saved / den;
        double det = pi.silent ? 0 : c.extra / den / 15.;
        double size = pi.silent ? 0 : min(2., den / 50.);
        double p = lost + det;
        double delay = double(s.t - a.t) / 180;
        pressure[i] = p;
        feat[i] = X{t,
                    r,
                    h * t,
                    t * r,
                    rho * t,
                    o,
                    t * f,
                    t * b,
                    r * f,
                    r * b,
                    t * h * f,
                    t * r * f,
                    t * delay,
                    delay,
                    lost,
                    det,
                    p / r,
                    t * lost,
                    t * det,
                    t * p * (r - h),
                    t * p * f,
                    p * size,
                    t * size,
                    t * lost * rho,
                    t * det * rho,
                    lost * (1 - t) * r,
                    det * (1 - t) * r,
                    r * size,
                    o * b,
                    o * delay,
                    g.edges[a.site].size() / 4.,
                    t * g.edges[a.site].size() / 4.};
        // Fixed, mild logistics prior: shorter repair first, no learned topology.
        bias[i] = -0.70 * r - 1.15 * t;
        i++;
    }
    if (!fixed)
        choice = act[sample(z, pi, 0, i, feat, bias, u, record)];
    auto a = g.fault[choice / 4];
    int k = find(act.begin(), act.end(), choice) - act.begin();
    assert(k < i);
    msg = {double((choice & 2) ? a.c : a.r), double(bool(choice & 2)), pressure[k], s.t};
    return choice;
}
