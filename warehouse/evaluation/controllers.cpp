#include "learning/paired.hpp"

int main() {
    const string split = "event";
    Bank bank(split);
    Policy model[5][6], zero;
    {
        ifstream in("output/paired.dat");
        int s;
        string name;
        for (int i = 0; i < 5; i++)
            for (int k = 0; k < 6; k++) {
                in >> s >> name;
                assert(in && name == pairedLabels[k] && s == 101 + i);
                model[i][k].read(in);
            }
    }
    Policy event[5];
    ifstream eventIn("output/event.dat");
    for (int i = 0; i < 5; i++) {
        int s;
        string name;
        eventIn >> s >> name;
        assert(eventIn && name == "Event" && s == 101 + i);
        event[i].read(eventIn);
    }
    ofstream out("output/controllers.csv");
    out << setprecision(12)
        << "id,method,seed,flow,p95,last,repair,tows,crew,fleet,async,short,ratio,switch,wait,"
           "empty,loaded,firstCrew,firstFleet,calls,us,tail,cost\n";
    int last = -1;
    auto start = Clock::now();
    for (int j = 0; j < (int)bank.waves.size(); j++) {
        auto &sim = bank.use(j);
        int h = bank.waves[j].env();
        if (h != last) {
            cout << split << " map=" << h << " n=" << j
                 << " elapsed=" << chrono::duration<double>(Clock::now() - start).count() << endl;
            last = h;
        }
        auto record = [&](string label, int seed, const Policy &pi, int crew, int fleet) {
            auto r = serve(sim, pi, crew, fleet, nullptr, nullptr, true);
            auto &z = r.z;
            assert(z.shorts + z.hold <= z.nd && z.nd > 0 && z.flow <= r.tail && z.p95 <= z.finish);
            out << sim.g.id << ',' << label << ',' << seed << ',' << z.flow << ',' << z.p95 << ','
                << z.finish << ',' << z.ready << ',' << z.tow << ',' << z.steps << ',' << z.nd
                << ',' << z.async << ',' << z.shorts << ',' << z.hold << ',' << r.changed << ','
                << z.wait << ',' << z.empty << ',' << z.load << ',' << z.firstCrew << ','
                << z.firstFleet << ',' << z.calls << ',' << z.us << ',' << r.tail << ',' << r.cost()
                << '\n';
            return z.flow;
        };
        int d = h < 6 ? 7 : 1;
        record("Base", 0, zero, 1, 1);
        record("Static", 0, zero, 4, d);
        record("Central", 0, zero, 9, 0);
        for (int i = 0; i < 5; i++) {
            int seed = 101 + i;
            for (int k = 0; k < 6; k++)
                record(pairedLabels[k], seed, model[i][k], k == 5, k == 4);
            Policy mix = model[i][4];
            mix.w[1] = model[i][5].w[1];
            record("Stack", seed, mix, 0, 0);
            record("Event", seed, event[i], 0, 0);
            record("SwapCrew", seed, event[i], 4, 0);
            record("SwapFleet", seed, event[i], 0, d);
            Policy mute = event[i];
            mute.silent = true;
            record("Mute", seed, mute, 0, 0);
        }
    }
    cout << split << " completed " << bank.waves.size() << " scenarios in "
         << chrono::duration<double>(Clock::now() - start).count() << endl;
}
