#pragma once
#include "agents/policy.hpp"

int selectFleet(Simulator &sim, const State &s, const Policy &pi, Trial &z, double u,
                const Message &msg, Choices *record = nullptr) {
    double n = s.pending.size(), den = max(1., n), mx = 0, age = 0, direct = 0, lost = 0, extra = 0,
           spread = 0;
    for (int j : s.pending) {
        auto p = sim.g.job[j];
        int a = sim.g.d(0, p.s, p.g), b = sim.g.d(s.mask, p.s, p.g);
        age += (s.t - p.t) / den;
        mx = max(mx, double(s.t - p.t));
        direct += a / den;
        spread += a * a / den;
        if (b == INF)
            lost += 1 / den;
        else
            extra += (b - a) / den;
    }
    double eta = (pi.silent || s.doing < 0) ? 0 : max(0., msg.duration - (s.t - msg.issued)) / 90.;
    double benefit = (pi.silent || s.doing < 0) ? 0 : msg.relief;
    double tow = (pi.silent || s.doing < 0) ? 0 : msg.tow;
    double x[] = {1.,
                  10. / sim.g.f,
                  min(2., n / 50.),
                  (s.known - n) / 200.,
                  s.known / 200.,
                  tanh(age / 120.),
                  tanh((mx - age) / 100.),
                  direct / 30.,
                  sqrt(max(0., spread - direct * direct)) / 12,
                  lost,
                  extra / 15.,
                  bits(s.mask) / 4.,
                  eta,
                  benefit,
                  tow,
                  double(s.mask != 0)};
    X feats[3]{};
    double bias[3] = {0, 0, 0};
    copy(x, x + 16, feats[1].begin());
    copy(x, x + 16, feats[2].begin() + 16);
    int index = sample(z, pi, 1, 3, feats, bias, u, record);
    return index == 2 ? 5 : index + 1;
}
int ruleAt(int fixed, const State &s) {
    if (fixed == 7)
        return s.mask ? 1 : 2;
    return fixed;
}
