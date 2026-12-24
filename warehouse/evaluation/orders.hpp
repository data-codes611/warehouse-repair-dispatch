#pragma once
#include "simulation/rollout.hpp"

void recordOrders(const Simulator &sim, const Trial &z, ostream &records) {
    const auto &g = sim.g;
    assert(sim.trip.size() == N && int(sim.action.size()) == z.steps);
    int job = -1, last = -1, prior = -1, picked = -1, waits = 0, totalWait = 0, area = 0;
    short metrics[N][3]{};
    bool done[N]{};
    for (int slot : sim.touched) {
        int node = slot % g.n, t = slot / g.n, prev = sim.reserve[slot] - sim.base;
        if (prev == g.n) {
            job++;
            assert(job < N);
            picked = -1;
            waits = t - sim.trip[job].assigned;
        } else {
            assert(job >= 0 && prev == prior && t == last + 1);
            waits += prev == node;
        }
        auto m = sim.trip[job];
        auto j = g.job[m.j];
        if (picked < 0 && node == j.s)
            picked = t;
        if (t == m.finish) {
            assert(!done[m.j] && picked >= 0 && j.g == node && t - j.t < 32768 && t >= m.assigned &&
                   m.assigned >= j.t && waits >= 0);
            done[m.j] = true;
            area += t - j.t;
            totalWait += waits;
            metrics[m.j][0] = t - j.t;
            metrics[m.j][1] = m.assigned - j.t;
            metrics[m.j][2] = waits;
        }
        last = t;
        prior = node;
    }
    assert(job == N - 1 && count(done, done + N, true) == N && totalWait == z.wait);

    assert(abs(double(area) / N - z.flow) < 1e-8);
    records.write(reinterpret_cast<char *>(metrics), sizeof(metrics));
    assert(records);
}
