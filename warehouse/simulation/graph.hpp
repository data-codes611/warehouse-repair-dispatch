#pragma once

#include <algorithm>
#include <utility>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
constexpr int INF = 30000, N = 200, K = 6;
struct Incident {
    int t, site, r, c, actualR, actualC;
};
struct Job {
    int s, g, t;
};
struct Graph {
    int n, m, id, k, f;
    vector<vector<int>> edges;
    array<int, 30> init[31];
    Incident fault[K];
    Job job[N];
    vector<vector<short>> ds[1 << K];
    Graph(istream &in) {
        in >> n >> m;
        assert(in && n > 0 && n < 2000);
        edges.resize(n);
        for (int i = 0, u, v; i < m; i++) {
            in >> u >> v;
            edges[u].push_back(v);
            edges[v].push_back(u);
        }
        for (int z : {10, 20, 30})
            for (int i = 0; i < z; i++)
                in >> init[z][i];
        for (auto &a : ds)
            a.resize(n);
    }
    bool read(istream &in) {
        if (!(in >> id >> k >> f))
            return false;
        assert(k >= 2 && k <= K && f >= 10 && f <= 30);
        for (int i = 0; i < k; i++) {
            auto &a = fault[i];
            in >> a.t >> a.site >> a.r >> a.c >> a.actualR >> a.actualC;
            assert(in && a.actualC > 0 && a.actualR > 0 && (!i || a.t >= fault[i - 1].t));
        }
        for (auto &z : job) {
            in >> z.s >> z.g >> z.t;
            assert(in);
        }
        for (int mask = 1; mask < (1 << K); mask++)
            for (auto &a : ds[mask])
                a.clear();
        return true;
    }
    const short *dist(int mask, int s) {
        auto &a = ds[mask][s];
        if (!a.empty())
            return a.data();
        a.assign(n, INF);
        for (int i = 0; i < K; i++)
            if ((mask >> i) & 1)
                a[fault[i].site] = -1;
        assert(a[s] != -1);
        a[s] = 0;
        int q[2000] = {s}, last = 1;
        for (int j = 0; j < last; j++) {
            int u = q[j];
            for (int v : edges[u])
                if (a[v] == INF) {
                    a[v] = a[u] + 1;
                    q[last++] = v;
                }
        }
        return a.data();
    }
    int d(int mask, int dest, int from) { return dist(mask, dest)[from]; }
};
