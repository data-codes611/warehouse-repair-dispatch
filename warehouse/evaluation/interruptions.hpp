#pragma once
#include "simulation/rollout.hpp"

int interruptedCost(Simulator &sim, const Policy &pi, bool silenceCrew, bool silenceFleet) {
    sim.begin();
    auto &g = sim.g;
    State s(g);
    Trial z;
    Message msg;
    int bin = -1;
    Policy pa = pi, pb = pi;
    pa.silent = silenceCrew;
    pb.silent = silenceFleet;
    while (s.t < INF) {
        bool done = s.busy == s.t;
        int alerts = s.alerts;
        sim.reveal(s, N, g.k);
        auto act = sim.available(s);
        int assigned = s.known - int(s.pending.size()), level = assigned / 25;
        bool fleet = assigned < N && (done || alerts != s.alerts || !act.empty() || level != bin);
        if (fleet || !act.empty()) {
            int c = -1, d = -1;
            if (!act.empty()) {
                if (assigned < N)
                    c = pickCrew(sim, s, act, pa, z, -1, msg, 0);
                else
                    c = sim.simple(act) - 1;
                // Even if crew cannot receive the report, fleet can compute the impact
                // of the announced target using its own visible jobs.
                if (silenceCrew && !silenceFleet && assigned < N) {
                    for (auto &v : sim.encode(s, act))
                        if (v.a == c)
                            msg.relief =
                                (v.saved + v.extra / 15.) / max(1., double(s.pending.size()));
                }
            }
            if (c >= 0)
                sim.start(s, c + 1, false);
            if (fleet) {
                bin = level;
                d = selectFleet(sim, s, pb, z, -1, msg);
                s.rule = d;
            }
        }
        sim.advance(s, N, g.k);
    }
    int sum = s.flow;
    nth_element(s.lag.begin(), s.lag.begin() + 180, s.lag.end());
    return sum + 10 * accumulate(s.lag.begin() + 180, s.lag.end(), 0);
}
