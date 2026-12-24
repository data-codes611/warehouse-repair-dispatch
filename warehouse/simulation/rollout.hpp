#pragma once
#include "agents/maintenance.hpp"
#include "agents/dispatch.hpp"
#include "evaluation/lookahead.hpp"

struct Service {
    Trial z;
    double tail = 0;
    int changed = 0, crewOnly = 0;
    double cost(bool avg = false) const { return avg ? z.flow : (z.flow + tail) * .5; }
};
Service serve(Simulator &sim, const Policy &pi, int crew, int fleet, const Tape *a = nullptr,
              const LongTape *b = nullptr, bool audit = false) {
    sim.begin();
    auto &g = sim.g;
    State s(g);
    Service r;
    auto &z = r.z;
    Message msg;
    int bin = -1, prev = 0;
    while (s.t < INF) {
        bool done = s.busy == s.t;
        int old = s.alerts;
        sim.reveal(s, N, g.k);
        auto act = sim.available(s);
        int dispatched = s.known - int(s.pending.size()), level = dispatched / 25;
        bool review = dispatched < N && (done || old != s.alerts || !act.empty() || level != bin);
        if (review || !act.empty()) {
            auto start = Clock::now();
            int c = -1, q = 1;
            if (crew == 9 && review) {
                int best = 1000000000, ref = act.empty() ? -1 : sim.simple(act) - 1;
                vector<int> options = act;
                if (options.empty())
                    options.push_back(-1);
                for (int k : options)
                    for (int j : {1, 2, 5}) {
                        int v = forecastCost(sim, s, k, j, msg.issued);
                        if (v < best || (v == best && k == ref && j == 1)) {
                            best = v;
                            c = k;
                            q = j;
                        }
                    }
                if (c >= 0)
                    msg.issued = s.t;
            } else if (!act.empty()) {
                c = dispatched == N
                        ? sim.simple(act) - 1
                        : pickCrew(sim, s, act, pi, z, a ? (*a)[s.steps] : -1, msg, crew);
            }
            if (c >= 0) {
                if (z.firstCrew < 0)
                    z.firstCrew = c;
                sim.start(s, c + 1, false);
                if (sim.collect)
                    sim.action.push_back({c, s.t, s.busy});
            }
            if (review) {
                bin = level;
                assert(z.nd < 96);
                if (crew != 9)
                    q = fleet ? ruleAt(fleet, s)
                              : selectFleet(sim, s, pi, z, b ? (*b)[z.nd] : -1, msg);
                if (z.firstFleet < 0)
                    z.firstFleet = q;
                z.async += act.empty();
                z.nd++;
                z.shorts += q == 2;
                z.hold += q == 5;
                r.changed += prev != 0 && prev != q;
                prev = s.rule = q;
            } else
                r.crewOnly++;
            if (audit)
                z.us += chrono::duration<double, micro>(Clock::now() - start).count();
        }
        sim.advance(s, N, g.k);
    }
    assert(s.steps == g.k + s.tows && z.nd > 0 &&
           s.flow == accumulate(s.lag.begin(), s.lag.end(), 0));
    z.flow = s.flow / 200.;
    z.steps = s.steps;
    z.tow = s.tows;
    z.finish = s.finish;
    z.ready = s.restored;
    z.wait = s.wait;
    z.empty = s.empty;
    z.load = s.loaded;
    z.calls = sim.calls;
    nth_element(s.lag.begin(), s.lag.begin() + 180, s.lag.end());
    r.tail = accumulate(s.lag.begin() + 180, s.lag.end(), 0.) / 20.;
    if (audit) {
        nth_element(s.lag.begin() + 180, s.lag.begin() + 189, s.lag.end());
        z.p95 = s.lag[189];
    }
    return r;
}
