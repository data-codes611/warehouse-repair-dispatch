#pragma once
#include "learning/paired.hpp"

const string channels[] = {"Silent", "Report", "Plan", "Both"};
// The zero restriction is applied to both logits at the fleet and to all crew actions.
void restrictFeatures(Score &w, int mode) {
    if (!(mode & 1))
        fill(w[0].begin() + 14, w[0].begin() + 28, 0.);
    if (!(mode & 2))
        for (int j : {12, 28})
            fill(w[1].begin() + j, w[1].begin() + j + 3, 0.);
}

void fitChannels(Bank &tr, int seed, ostream &weights) {
    Learner a[4];
    mt19937 u[4];
    for (auto &r : u)
        r.seed(seed + 1700);
    mt19937 shuffleRng(seed);
    vector<int> ids(tr.waves.size());
    iota(ids.begin(), ids.end(), 0);
    for (int ep = 0; ep < 2; ep++) {
        shuffle(ids.begin(), ids.end(), shuffleRng);
        int n = 0;
        for (int j : ids) {
            auto &sim = tr.use(j);
            n++;
            for (int k = 0; k < 4; k++) {
                auto e = pairedGradient(sim, a[k].pi, 0, u[k]);
                restrictFeatures(e.grad, k);
                for (int l = 0; l < 2; l++)
                    axpy(a[k].grad[l], .1, e.grad[l]);
                if (n % 10 == 0)
                    a[k].step();
            }
        }
    }
    for (int mode = 0; mode < 4; mode++) {
        assert(a[mode].updates == 144);
        auto w = a[mode].pi.w;
        restrictFeatures(w, mode);
        assert(w == a[mode].pi.w);
        weights << seed << " " << channels[mode] << " ";
        a[mode].pi.write(weights);
    }
}
