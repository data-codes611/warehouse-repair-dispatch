#pragma once
#include "simulation/reservations.hpp"

struct Simulator : Reservations {
    using Reservations::Reservations;
    struct Trip {
        int j, car, assigned, finish;
    };
    struct Visit {
        int c, t, finish;
    };
    vector<Trip> trip;
    vector<Visit> action;
    bool collect = false;
    void reveal(State &s, int maxJobs, int maxFaults) {
        int t = s.t;
        if (s.busy == t) {
            int i = s.doing / 4, bit = 1 << i, car = g.f - i - 1;
            assert((s.mask | s.off) & bit);
            s.mask &= ~bit;
            if (s.doing & 2) {
                s.off |= bit;
                s.tows++;
            } else {
                s.pos[car] = g.init[g.f][car];
                s.avail[car] = t;
                s.off &= ~bit;
            }
            s.busy = INF;
            s.restored = t;
            s.doing = -1;
        }
        while (s.alerts < maxFaults && g.fault[s.alerts].t == t) {
            int i = s.alerts++, car = g.f - i - 1;
            s.mask |= 1 << i;
            s.eligible[i] = max({t, s.avail[car], s.lastUse[g.fault[i].site] + 1});
            s.avail[car] = INF;
        }
        while (s.known < maxJobs && g.job[s.known].t == t)
            s.pending.push_back(s.known++);
    }
    vector<int> available(const State &s) const {
        vector<int> actions;
        if (s.busy == INF)
            for (int i = 0; i < s.alerts; i++) {
                if (s.eligible[i] > s.t)
                    continue;
                if ((s.mask | s.off) & (1 << i))
                    actions.push_back(4 * i);
                if (s.mask & (1 << i))
                    actions.push_back(4 * i + 2);
            }
        return actions;
    }
    void start(State &s, int a, bool forecast) {
        int i = a / 4;
        auto z = g.fault[i];
        assert(i < s.alerts && s.busy == INF && s.t >= s.eligible[i]);
        assert((s.mask | s.off) & (1 << i));
        assert(!(a & 2) || (s.mask & (1 << i)));
        s.busy = s.t + ((a & 2) ? (forecast ? z.c : z.actualC) : (forecast ? z.r : z.actualR));
        s.rule = a % 2;
        s.doing = a;
        s.steps++;
        assert(s.steps <= 2 * K);
    }
    int simple(const vector<int> &options) const {
        int best = -1, b = INF;
        for (int a : options)
            if (!(a & 2)) {
                int v = g.fault[a / 4].r;
                if (v < b) {
                    best = a + 1;
                    b = v;
                }
            }
        assert(best > 0);
        return best;
    }
    // No graph centrality computed from future orders. Count disruption on pending OD only.
    vector<Candidate> encode(const State &s, const vector<int> &options) {
        vector<Candidate> ret;
        for (int a : options) {
            int i = a / 4, after = s.mask & ~(1 << i);
            auto z = g.fault[i];
            int saved = 0, extra = 0;
            for (int j : s.pending) {
                auto p = g.job[j];
                int d = g.d(s.mask, p.g, p.s), e = g.d(after, p.g, p.s);
                if (d == INF)
                    saved += e < INF;
                else {
                    assert(d >= e);
                    extra += d - e;
                }
            }

            Candidate c(a);
            c.service = (a & 2) ? z.c : z.r;
            c.saved = saved;
            c.extra = extra;
            ret.push_back(c);
        }
        return ret;
    }
    void advance(State &s, int maxJobs, int maxFaults) {
        int t = s.t;
        while (!s.pending.empty()) {
            int idle[30], z = 0;
            for (int i = 0; i < g.f; i++)
                if (s.avail[i] <= t)
                    idle[z++] = i;
            if (!z)
                break;
            int best = 1000000, idx = -1, car = -1;
            for (int r = 0; r < (int)s.pending.size(); r++) {
                auto job = g.job[s.pending[r]];
                if (s.rule && s.rule != 5 && job.t >= best)
                    break;
                int load = g.d(s.mask, job.g, job.s);
                if (load == INF || (s.rule == 5 && load > g.d(0, job.g, job.s)))
                    continue;
                auto d = g.dist(s.mask, job.s);
                for (int u = 0; u < z; u++) {
                    int i = idle[u], l = d[s.pos[i]];
                    if (l == INF)
                        continue;
                    int score = s.rule ? job.t + 6 * (l + ((s.rule == 2) ? load : 0)) : l;
                    if (s.rule == 5) {
                        score = -int(100000LL * (t - job.t + 1) / (1 + l + load));
                    }
                    if (score < best) {
                        best = score;
                        idx = r;
                        car = i;
                    }
                }
                if (idx >= 0 && !s.rule)
                    break;
            }
            if (idx < 0)
                break;
            int j = s.pending[idx];
            s.pending.erase(s.pending.begin() + idx);
            auto job = g.job[j];
            int from = s.pos[car];
            int empty = g.d(s.mask, job.s, from), loaded = g.d(s.mask, job.g, job.s);
            int end = book(t, from, job.s, job.g, s.mask);
            assert(end >= t + empty + loaded && job.t <= t);
            if (collect)
                trip.push_back({j, car, t, end});
            int t0 = end + 1 - (int)path.size();
            for (int v : path) {
                s.lastUse[v] = max(s.lastUse[v], t0);
                t0++;
            }
            s.avail[car] = end + 1;
            s.pos[car] = job.g;
            s.wait += end - t - empty - loaded;
            s.empty += empty;
            s.loaded += loaded;
            s.lag[j] = end - job.t;
            s.flow += s.lag[j];
            s.finish = max(s.finish, end);
        }
        int next = s.busy;
        if (s.known < maxJobs)
            next = min(next, g.job[s.known].t);
        if (s.alerts < maxFaults)
            next = min(next, g.fault[s.alerts].t);
        for (int i = 0; i < s.alerts; i++)
            if ((s.mask & (1 << i)) && s.eligible[i] > t)
                next = min(next, s.eligible[i]);
        if (!s.pending.empty())
            for (int i = 0; i < g.f; i++)
                if (s.avail[i] > t)
                    next = min(next, s.avail[i]);
        if (next == INF) {
            assert(!s.mask && !s.off && s.pending.empty() && s.known == maxJobs &&
                   s.alerts == maxFaults);
        } else {
            s.roadArea += bits(s.mask) * (next - t);
            s.downArea += bits(s.mask | s.off) * (next - t);
        }
        assert(t < next);
        s.t = next;
    }

    int clearance(const State &s, const vector<int> &options) {
        int baseAction = simple(options);
        auto v = encode(s, options);
        int cuts = 0, cost = INF, ret = baseAction;
        for (auto &c : v)
            if ((c.a & 2) && c.saved && (c.saved > cuts || (c.saved == cuts && c.service < cost))) {
                cuts = c.saved;
                cost = c.service;
                ret = c.a + 1;
            }
        return ret;
    }
};
