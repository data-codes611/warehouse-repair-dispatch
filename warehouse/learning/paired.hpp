#pragma once
#include "simulation/rollout.hpp"
#include "learning/optimizer.hpp"

const string pairedLabels[] = {"Risk", "Mean", "Group", "Silent", "SoloCrew", "SoloFleet"};
Est pairedGradient(Simulator &sim, const Policy &pi, int type, mt19937 &rng) {
    Tape a[4];
    LongTape b[4];
    Service y[4];
    double c[4];
    Est e;
    for (int i = 0; i < 4; i++) {
        fillTape(a[i], rng);
        for (double &x : b[i])
            x = (double(rng()) + .5) / 4294967296.;
    }
    // A row shares maintenance draws. A column shares dispatch draws.
    bool independent = type == 2 || type >= 4;
    for (int j = 0; j < 4; j++) {
        y[j] = serve(sim, pi, type == 5, type == 4, &a[independent ? j : j / 2],
                     &b[independent ? j : j % 2]);
        c[j] = y[j].cost(type == 1);
        e.cost += c[j] / 4;
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 4; j++) {
            // Flip the row bit for the crew and the column bit for dispatch.
            double coef = independent ? (e.cost - c[j]) / 3. : (c[j ^ (2 - i)] - c[j]) / 4.;
            axpy(e.grad[i], coef, y[j].z.grad[i]);
        }
    return e;
}

void fitPaired(Bank &bank, int seed, ostream &out, ostream &trace) {
    vector<int> ids(bank.waves.size());
    constexpr int bs = 10;
    Learner learner[6];
    learner[3].pi.silent = true;
    mt19937 streams[6];
    for (auto &r : streams)
        r.seed(seed + 1700);
    mt19937 shuffleRng(seed);
    iota(ids.begin(), ids.end(), 0);
    for (int ep = 0; ep < 2; ep++) {
        shuffle(ids.begin(), ids.end(), shuffleRng);
        int num = 0;
        for (int j : ids) {
            auto &sim = bank.use(j);
            num++;
            for (int l = 0; l < 6; l++) {
                auto &actor = learner[l];
                auto e = pairedGradient(sim, actor.pi, l, streams[l]);
                for (int i = 0; i < 2; i++)
                    axpy(actor.grad[i], 1. / bs, e.grad[i]);
                actor.cost += e.cost / ids.size();
                if (num % bs == 0)
                    actor.step();
            }
        }
        for (int l = 0; l < 6; l++) {
            auto &a = learner[l];
            trace << seed << ',' << pairedLabels[l] << ',' << ep + 1 << ',' << a.cost << ','
                  << a.updates;
            for (auto &w : a.pi.w)
                trace << ',' << sqrt(inner_product(w.begin(), w.end(), w.begin(), 0.));
            trace << '\n';
            a.cost = 0;
        }
    }
    for (int l = 0; l < 6; l++) {
        out << seed << " " << pairedLabels[l] << " ";
        learner[l].pi.write(out);
    }
}
