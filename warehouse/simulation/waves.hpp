#pragma once
#include "simulation/warehouse.hpp"

#include <random>
#include <memory>
#include <sstream>
struct Wave {
    int id, f, k;
    array<Incident, K> faults{};
    array<Job, N> jobs;
    Wave(Graph &g) : id(g.id), f(g.f), k(g.k) {
        copy(g.fault, g.fault + k, faults.begin());
        copy(g.job, g.job + N, jobs.begin());
    }
    void set(Graph &g) const {
        g.id = id;
        g.f = f;
        g.k = k;
        copy(faults.begin(), faults.begin() + k, g.fault);
        copy(jobs.begin(), jobs.end(), g.job);
        for (int b = 1; b < (1 << k); b++)
            for (auto &row : g.ds[b])
                row.clear();
    }
    int env() const { return id / 10000 % 100; }
};
struct Bank {
    array<unique_ptr<Graph>, 12> graph;
    array<unique_ptr<Simulator>, 12> sim;
    vector<Wave> waves;
    explicit Bank(string split) {
        for (int h = 0; h < 12; h++) {
            if (split == "train" && (h == 8 || h == 11))
                continue;
            ifstream in("output/inputs/" + split + to_string(h) + ".in");
            graph[h] = make_unique<Graph>(in);
            auto &g = *graph[h];
            sim[h] = make_unique<Simulator>(g);
            while (g.read(in)) {
                waves.emplace_back(g);
                assert(waves.back().env() == h);
            }
        }
        assert(waves.size() == (split == "train" ? 720 : 648));
    }
    Simulator &use(int j) {
        const auto &w = waves[j];
        auto &s = *sim[w.env()];
        w.set(s.g);
        return s;
    }
};
