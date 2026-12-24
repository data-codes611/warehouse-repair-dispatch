#pragma once
#include "agents/policy.hpp"

int forecastCost(Simulator &sim, State s, int crew, int rule, int issued) {
    auto cut = sim.touched.size();
    sim.calls++;
    int J = s.known, L = s.alerts;
    if (crew >= 0)
        sim.start(s, crew + 1, true);
    else if (s.doing >= 0) {
        auto z = sim.g.fault[s.doing / 4];
        s.busy = max(s.t + 1, issued + ((s.doing & 2) ? z.c : z.r));
    }
    int level = (J - s.pending.size()) / 25;
    s.rule = rule;
    while (true) {
        sim.advance(s, J, L);
        if (s.t == INF)
            break;
        bool done = s.t == s.busy;
        sim.reveal(s, J, L);
        auto legal = sim.available(s);
        if (done || (J - int(s.pending.size())) / 25 != level)
            s.rule = 1;
        if (!legal.empty())
            sim.start(s, sim.simple(legal), true);
    }
    sim.undo(cut);
    int m = min(20, J);
    nth_element(s.lag.begin(), s.lag.begin() + J - m, s.lag.begin() + J);
    return s.flow + 10 * accumulate(s.lag.begin() + J - m, s.lag.begin() + J, 0);
}
