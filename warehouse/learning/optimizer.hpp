#pragma once
#include "agents/policy.hpp"

struct Est {
    Score grad{};
    double cost = 0;
};
struct Learner {
    Policy pi;
    Score m{}, v{}, grad{};
    double cost = 0;
    int updates = 0;
    void step() {
        ++updates;
        double rate = .045 * sqrt(1 - pow(.999, updates)) / (1 - pow(.9, updates));
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < D; j++) {
                double g = grad[i][j];
                m[i][j] = .9 * m[i][j] + .1 * g;
                v[i][j] = .999 * v[i][j] + .001 * g * g;
                pi.w[i][j] += rate * m[i][j] / (sqrt(v[i][j]) + 1.e-8);
            }
        grad = {};
    }
};
