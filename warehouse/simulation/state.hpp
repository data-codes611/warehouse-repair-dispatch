#pragma once
#include "simulation/graph.hpp"

struct State {
    int t = 0, known = 0, alerts = 0, mask = 0, off = 0, rule = 1, busy = INF, doing = -1,
        steps = 0;
    int flow = 0, finish = 0, tows = 0, restored = 0, empty = 0, loaded = 0, wait = 0, roadArea = 0,
        downArea = 0;
    array<int, K> eligible{};
    array<int, 30> pos{}, avail{};
    array<int, N> lag{};
    vector<int> pending, lastUse;
    State(Graph &g) : pos(g.init[g.f]), lastUse(g.n, -1) {}
};
struct Candidate {
    int a; // id=4*incident+2*tow+dispatch; offline repair has tow=0
    int saved = 0, extra = 0, service = 0;
    explicit Candidate(int action) : a(action) {}
};
int bits(int mask) {
    int n = 0;
    for (; mask; mask &= mask - 1)
        n++;
    return n;
}
