#pragma once
#include "scene.h"

namespace optomech::tolerance {
// One immutable installation, shared across workers and successive studies.
class Study {
    struct Error {
        std::string name, target, axis;
        Vec pivot, direction;
        bool rotation, normal;
        double scale;
        std::vector<std::size_t> surfaces;
        std::size_t first = 0, count = 0;
    };
    struct Requirement {
        std::string detector, measure;
        bool lower;
        double limit, coverage;
    };
    struct Reading {
        double x, y, rms, throughput, coverage;
    };
    Scene bench;
    std::vector<Error> errors;
    std::vector<Requirement> requirements;
    std::vector<Reading> reference;
    double emitted = 0;
    struct Workspace;
    std::vector<Reading> evaluate(Workspace&, const std::vector<double>&) const;
public:
    Study(Value root, Records&);
    // Zero samples selects the two-sided sensitivity sweep.
    std::string run(std::size_t samples, std::uint64_t seed, std::size_t first,
                    bool details, std::size_t workers) const;
};
}
