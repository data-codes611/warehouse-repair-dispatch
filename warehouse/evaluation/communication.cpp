#include "evaluation/interruptions.hpp"
#include "learning/communication.hpp"

int main() {
    Bank test("comm");
    ifstream models("output/channels.dat"), ref("output/paired.dat");
    ofstream out("output/communication.csv");
    out << setprecision(12) << "id,method,seed,flow,p95,tail,repair,switch,cost\n";
    for (int seed = 101; seed <= 105; seed++) {

        Policy a[4];
        for (int k = 0; k < 4; k++) {
            int s;
            string label;
            models >> s >> label;
            assert(models && seed == s && label == channels[k]);
            a[k].read(models);
            auto w = a[k].w;
            restrictFeatures(w, k);
            assert(w == a[k].w);
        }
        for (int k = 0; k < 6; k++) {
            int s;
            string label;
            Policy pi;
            ref >> s >> label;
            assert(ref && s == seed && label == pairedLabels[k]);
            pi.read(ref);
            if (k == 0 || k == 3)
                assert(a[3 - k].w == pi.w);
        }
        for (int j = 0; j < (int)test.waves.size(); j++) {
            auto &sim = test.use(j);
            auto record = [&](string name, int n, const Service &r) {
                assert(r.z.calls == 0);
                out << sim.g.id << ',' << name << ',' << n << ',' << r.z.flow << ',' << r.z.p95
                    << ',' << r.tail << ',' << r.z.ready << ',' << r.changed << ',' << r.cost()
                    << '\n';
            };
            if (seed == 101)
                record("Static", 0,
                       serve(sim, Policy{}, 4, test.waves[j].env() < 6 ? 7 : 1, nullptr, nullptr,
                             true));
            for (int k = 0; k < 4; k++) {
                auto &pi = a[k];
                auto v = serve(sim, pi, 0, 0, nullptr, nullptr, true);
                assert(abs(v.cost() - interruptedCost(sim, pi, !(k & 1), !(k & 2)) / 400.) < 1e-8);
                record(channels[k], seed, v);
            }
        }
    }
}
