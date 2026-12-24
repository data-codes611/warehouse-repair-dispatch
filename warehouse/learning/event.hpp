#pragma once
#include "simulation/rollout.hpp"
#include "learning/optimizer.hpp"

// Event-sampled, action-integrated policy gradient. Never invoked at deployment.
struct Journey {
    Simulator &sim;
    const Policy &pi;
    mt19937 &rng;
    Tape a;
    LongTape b;
    int picks[2]{}, branches[2]{}, booked = 0;
    vector<int> matches;
    Score g{};
    Journey(Simulator &env, const Policy &par, mt19937 &r) : sim(env), pi(par), rng(r) {
        fillTape(a, rng);
        for (auto &x : b)
            x = (double(rng()) + .5) / 4294967296.;
    }
    void probe(int role, const Choices &x, const State &s, int nd, Message msg, int bin,
               int chosen) {
        assert(x.n >= 2);
        picks[role]++;
        branches[role] += x.n;
        int cost[2 * K];
        double mean = 0;
        // Each continuation receives its own state and the same future random draws.
        size_t cut = sim.touched.size();
        for (int j = 0; j < x.n; j++) {
            cost[j] = run(s, nd, msg, bin, role, j);
            sim.undo(cut);
            mean += x.p[j] * cost[j];
        }
        matches.push_back(cost[chosen]);
        // Inclusion probability is 1/4. The simulator stores 400 times the service cost.
        for (int j = 0; j < x.n; j++)
            axpy(g[role], 4. * x.p[j] * (mean - cost[j]) / 400., x.feature[j]);
    }
    int run(State s, int nd, Message msg, int bin, int role = -1, int option = -1) {
        auto &graph = sim.g;
        Trial dummy;
        bool initial = role >= 0, main = role < 0;
        while (s.t < INF) {
            int old = s.alerts;
            bool done = s.busy == s.t;
            if (!initial)
                sim.reveal(s, N, graph.k);
            auto act = sim.available(s);
            int issued = s.known - int(s.pending.size());
            bool review = issued < N && (initial || old != s.alerts || done || !act.empty() ||
                                         issued / 25 != bin);
            if (!act.empty()) {
                int c;
                if (issued == N)
                    c = sim.simple(act) - 1;
                else if (initial && role == 0) {
                    c = act.at(option);
                    auto z = graph.fault[c / 4];
                    auto v = sim.encode(s, act).at(option);
                    double n = max(1., double(s.pending.size()));
                    msg = {double((c & 2) ? z.c : z.r), double(bool(c & 2)),
                           v.saved / n + v.extra / n / 15., s.t};
                } else {
                    bool take = main && act.size() > 1 && rng() % 4 == 0;
                    Choices x;
                    Message prev = msg;
                    c = pickCrew(sim, s, act, pi, dummy, a[s.steps], msg, 0, take ? &x : nullptr);
                    if (take)
                        probe(0, x, s, nd, prev, bin,
                              find(act.begin(), act.end(), c) - act.begin());
                }
                sim.start(s, c + 1, false);
            }
            if (review) {
                bin = issued / 25;
                assert(nd < 96);
                int f;
                if (initial && role == 1)
                    f = option == 2 ? 5 : option + 1;
                else {
                    bool take = main && rng() % 4 == 0;
                    Choices x;
                    f = selectFleet(sim, s, pi, dummy, b[nd], msg, take ? &x : nullptr);
                    if (take)
                        probe(1, x, s, nd, msg, bin, f == 5 ? 2 : f - 1);
                }
                nd++;
                s.rule = f;
            }
            initial = false;
            if (!main)
                booked -= s.pending.size() + N - s.known;
            sim.advance(s, N, graph.k);
            if (!main)
                booked += s.pending.size() + N - s.known;
        }
        nth_element(s.lag.begin(), s.lag.begin() + 180, s.lag.end());
        return s.flow + 10 * accumulate(s.lag.begin() + 180, s.lag.end(), 0);
    }
};

void fitEvent(Bank &bank, int seed, ostream &weights, ostream &trace) {
    mt19937 rng(seed + 1700), shuffler(seed);
    Learner model;
    vector<int> ids(bank.waves.size());
    iota(ids.begin(), ids.end(), 0);
    for (int ep = 1; ep <= 2; ep++) {
        shuffle(ids.begin(), ids.end(), shuffler);
        int picks[2]{}, branches[2]{}, jobs = 0, verified = 0, ct = 0, mc = 0;
        double obj = 0;
        for (int j : ids) {
            auto &sim = bank.use(j);
            sim.begin();
            Journey y(sim, model.pi, rng);
            int cost = y.run(State(sim.g), 0, Message{}, -1);
            obj += cost / 400.;
            for (int z : y.matches) {
                assert(cost == z);
                verified++;
            }
            if (j % 10 == 0) {
                auto ref = serve(sim, model.pi, 0, 0, &y.a, &y.b);
                assert(abs(ref.cost() - cost / 400.) < 1.e-8);
                mc++;
            }
            for (int i = 0; i < 2; i++) {
                axpy(model.grad[i], .1, y.g[i]);
                picks[i] += y.picks[i];
                branches[i] += y.branches[i];
            }
            jobs -= y.booked;
            if (++ct % 10 == 0)
                model.step();
        }
        assert(verified == picks[0] + picks[1]);
        trace << seed << ',' << ep << ',' << obj / ct << ',' << picks[0] << ',' << picks[1] << ','
              << branches[0] << ',' << branches[1] << ',' << jobs << ',' << verified << ',' << mc
              << endl;
    }
    weights << seed << " Event ";
    model.pi.write(weights);
    weights.flush();
}
