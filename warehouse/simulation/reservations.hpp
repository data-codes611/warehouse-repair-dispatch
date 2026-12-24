#pragma once
#include "simulation/state.hpp"

struct Reservations {
    Graph &g;
    int n;
    vector<int> reserve, path, touched;
    int base = 0, calls = 0;
    explicit Reservations(Graph &x) : g(x), n(g.n), reserve(n * 1024) { path.reserve(1024); }
    int cell(int t, int u) { return reserve[t * n + u]; }
    // Off-aisle departure buffers. Dynamic waits on a shortest path, retry delayed entry when boxed
    // in.
    int book(int t, int from, int s, int goal, int mask) {
        for (int start = t;; start++) {
            if (start + 1 >= int(reserve.size()) / n)
                reserve.resize(2 * reserve.size());
            if (cell(start, from) >= base)
                continue;
            path.clear();
            path.push_back(from);
            int u = from, tm = start;
            bool ok = true;
            for (int dest : {s, goal}) {
                auto dist = g.dist(mask, dest);
                assert(dist[u] < INF);
                while (u != dest) {
                    ++tm;
                    if (tm >= int(reserve.size()) / n)
                        reserve.resize(2 * reserve.size());
                    int v = u;
                    for (int w : g.edges[u])
                        if (dist[w] == dist[u] - 1 && cell(tm, w) < base &&
                            cell(tm, u) != base + w) {
                            v = w;
                            break;
                        }
                    if (v == u && cell(tm, u) >= base) {
                        ok = false;
                        break;
                    }
                    path.push_back(v);
                    u = v;
                }
                if (!ok)
                    break;
            }
            if (!ok)
                continue;
            int last = n;
            for (int v : path) {
                assert(cell(start, v) < base);
                assert(last == n || cell(start, last) != base + v);
                touched.push_back(start * n + v);
                reserve[start * n + v] = base + last;
                last = v;
                start++;
            }
            return tm;
        }
    }

    void undo(size_t cut) {
        while (touched.size() > cut) {
            int slot = touched.back();
            assert(reserve[slot] >= base);
            reserve[slot] = 0;
            touched.pop_back();
        }
    }
    void begin() {
        touched.clear();
        calls = 0;
        base += n + 1;
        assert(base < 1500000000);
    }
};
