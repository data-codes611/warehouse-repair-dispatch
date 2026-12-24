#include "learning/communication.hpp"
#include "learning/event.hpp"

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    int seed = stoi(argv[1]);
    assert(seed >= 101 && seed <= 105);
    Bank bank("train");
    string prefix = "output/fit/" + to_string(seed) + "/";
    ofstream event(prefix + "event.dat"), probe(prefix + "probes.csv");
    ofstream paired(prefix + "paired.dat"), loss(prefix + "learning.csv"),
        channels(prefix + "channels.dat");
    assert(event && probe && paired && loss && channels);
    probe << "seed,epoch,J,crewProbes,fleetProbes,crewBranches,fleetBranches,replayedJobs,verified,"
             "mainChecks\n";
    loss << "seed,method,epoch,sampledFlow,updates,role0norm,role1norm\n";
    fitEvent(bank, seed, event, probe);
    fitPaired(bank, seed, paired, loss);
    fitChannels(bank, seed, channels);
    assert(event && probe && paired && loss && channels);
    cout << "Finished seed " << seed << endl;
}
