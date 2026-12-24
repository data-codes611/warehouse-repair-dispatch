#include "evaluation/interruptions.hpp"
#include "learning/paired.hpp"

int main() {
    ifstream service("output/paired.dat"), event("output/event.dat");
    Policy p[5][3];
    for (int i = 0; i < 5; i++) {
        int seed;
        string tag;
        for (int k = 0; k < 6; k++) {
            Policy pi;
            service >> seed >> tag;
            assert(service && seed == 101 + i && tag == pairedLabels[k]);
            pi.read(service);
            if (!k)
                p[i][0] = pi;
            if (k == 4)
                p[i][2] = pi;
            if (k == 5)
                p[i][2].w[1] = pi.w[1];
        }
        event >> seed >> tag;
        assert(event && seed == 101 + i && tag == "Event");
        p[i][1].read(event);
    }
    ofstream out("output/interruptions.csv");
    out << "id,method,seed,joint,noCrewReport,noPlan,noBoth\n" << setprecision(13);
    Bank bank("event");
    string names[] = {"Risk", "Event", "Stack"};
    for (int j = 0; j < (int)bank.waves.size(); j++) {
        auto &sim = bank.use(j);
        for (int k = 0; k < 3; k++)
            for (int i = 0; i < 5; i++) {
                out << sim.g.id << ',' << names[k] << ',' << 101 + i;
                for (int m = 0; m < 4; m++)
                    out << ',' << interruptedCost(sim, p[i][k], m & 1, m & 2) / 400.;
                out << '\n';
            }
    }
}
