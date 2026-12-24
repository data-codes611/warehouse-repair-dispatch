#include "evaluation/orders.hpp"

int main() {
    Policy a[5][4], zero;
    string labels[] = {"Silent", "Report", "Plan", "Both"};
    ifstream wt("output/channels.dat");
    ofstream out("output/crossings.csv");
    for (int i = 0; i < 5; i++)
        for (int k = 0; k < 4; k++) {
            int s;
            string tag;
            wt >> s >> tag;
            assert(wt && s == 101 + i && tag == labels[k]);
            a[i][k].read(wt);
        }
    out << setprecision(12) << "id,method,seed,flow,p95,tail,repair,tows,firstCrew,cost\n";

    ofstream records("output/orders.bin", ios::binary);
    static_assert(sizeof(short) == 2);
    ofstream actions("output/service.csv");
    actions << "id,method,seed,incident,action,t,finish\n";
    for (int h = 6; h < 12; h++) {
        ifstream f("output/inputs/matched" + to_string(h) + ".in");
        Graph g(f);
        Simulator sim(g);
        sim.collect = true;
        int n = 0;
        while (g.read(f)) {
            assert(g.id == 14000000 + 10000 * h + n);
            n++;
            auto run = [&](string name, int seed, const Policy &pi, int c) {
                sim.trip.clear();
                sim.action.clear();
                auto v = serve(sim, pi, c, c ? 1 : 0, nullptr, nullptr, true);
                auto &z = v.z;
                assert(z.calls == 0 && z.firstCrew >= 0);
                out << g.id << ',' << name << ',' << seed << ',' << z.flow << ',' << z.p95 << ','
                    << v.tail << ',' << z.ready << ',' << z.tow << ',' << z.firstCrew << ','
                    << v.cost() << '\n';
                for (auto a : sim.action)
                    actions << g.id << ',' << name << ',' << seed << ',' << a.c / 4 << ','
                            << ((a.c & 2) ? "tow" : "fix") << ',' << a.t << ',' << a.finish << '\n';

                recordOrders(sim, z, records);
            };
            run("F11", 0, zero, 1);
            run("F41", 0, zero, 4);
            for (int i = 0; i < 5; i++)
                for (int k = 0; k < 4; k++)
                    run(labels[k], 101 + i, a[i][k], 0);
        }
        assert(n == 72);
        cout << "matched " << h << " correct" << endl;
    }
}
