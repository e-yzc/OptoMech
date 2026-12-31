#pragma once
#include "scene.h"

namespace optomech::tolerance {
// One immutable installation, shared across workers and successive studies.
class Study {
    using Point = std::vector<double>;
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
    struct Control {
        std::string target, axis;
        double physical_lo, physical_hi, lo, hi, resolution, sigma;
        double setting(double requested) const;
    };
    struct Drive {
        std::map<std::string,std::size_t> axis;
        Vec pivot, post, transverse;
        std::vector<std::size_t> surfaces, bodies;
        std::optional<std::size_t> front;
    };
    struct Alignment {
        Point commanded, actual;
        std::vector<Reading> readings;
        std::string status;
        std::size_t evaluations = 0;
    };
    Scene bench;
    std::vector<Error> errors;
    std::vector<Requirement> requirements;
    std::vector<Reading> reference;
    std::vector<Control> controls;
    std::map<std::string, Drive> drives;
    std::size_t max_evaluations = 0;
    double emitted = 0;
    struct Workspace;
    static double uniform(std::uint64_t seed, std::uint64_t counter);
    static Vec rotate(Vec v, Vec axis, double angle);
    std::vector<std::size_t> surfaces_of(const Element&) const;
    void configure_alignment(const Value&, Records&);
    void actuate(om::transport::Packed&, const Point&) const;
    std::vector<Reading> evaluate(Workspace&, const Point&, const Point& settings = {}) const;
    std::pair<double,bool> measurement(std::size_t, const Reading&) const;
    Alignment align(Workspace&, const Point&, const std::vector<Reading>&, std::uint64_t seed, std::size_t id) const;
public:
    Study(Value root, Records&);
    // Zero samples selects the two-sided sensitivity sweep.
    std::string run(std::size_t samples, std::uint64_t seed, std::size_t first,
                    bool details, std::size_t workers, bool compensate = false) const;
};
}
