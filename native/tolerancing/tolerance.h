#pragma once
#include "sequential/prescription.h"
#include "thermal/thermal.h"
#include <iosfwd>

namespace optomech::tolerance {
std::string render_report(const std::string& json,const std::string& format);

// One immutable installation, shared across workers and successive studies.
class Study {
    using Condition = thermal::Condition;
    std::vector<Condition> conditions;
    double reference_k=0;
    bool shared_alignment=false, unconstrained=false;
    void prepare_thermal(const Value&,const Value&,Records&);
    using SegmentModel=std::function<double(const std::string&,const std::string&,const std::string&,
                                             const std::string&,Vec)>;
    void prepare_paths(const Value&,Records&,Condition&,const SegmentModel&) const;
    using Point = std::vector<double>;
    struct Glass;
    std::vector<Vec> path_offsets(const Condition*,const std::vector<Singlet>&,const std::vector<Glass>&,const Point&) const;
    void report_paths(std::ostream&,const Condition&) const;
    void report_barrel(std::ostream&,const Point&,const Condition*,double focus) const;
    struct Error {
        std::string name, target, axis;
        Vec pivot, direction;
        bool rotation, normal;
        double scale;
        std::vector<std::size_t> surfaces;
        std::size_t first = 0, count = 0;
        std::optional<std::size_t> lens;
        double bias=0;
        bool correlated=false;
        std::optional<std::size_t> term; // A4 and higher, in ascending even order
    };
    struct Glass {
        double dn=0, wedge_x=0, wedge_y=0;
    };
    struct Part {
        std::size_t element;
        std::vector<std::size_t> rows;
        Singlet nominal;
    };
    struct Requirement {
        std::string detector, measure;
        bool lower;
        double limit, coverage;
        std::size_t channel=0;
    };
    struct Reading {
        double x, y, rms, throughput, coverage;
        bool invalid=false;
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
        bool lost_after_setting=false;
    };
    struct Interface {
        double radius=0, gap=0, aperture=0, a2=0, throughput=-1;
        Profile shape;
        Point indices;
        Vec tilt{}, decenter{};
        bool mirror=false, boundary=false;
    };
    struct SurfaceSystem {
        std::vector<Interface> rows;
        std::size_t stop=0;
        double diameter=0;
        bool iterative=false;
    };
    std::optional<SurfaceSystem> system;
    bool sequential() const { return ordered || system; }
    void prepare_surfaces(const Value&, Records&);
    void add_surface_error(Error&);
    std::vector<Reading> trace_surfaces(const Point&, const Point&, const Condition*) const;
    void describe_requirement(std::ostream&, const Requirement&) const;
    Scene bench;
    std::optional<Prescription> ordered;
    std::vector<Part> parts;
    std::vector<std::array<double,2>> fields, pupil;
    std::size_t rays=0, launches=0;
    void prepare_ordered(const Value&, const Value&, Records&);
    void add_manufacturing(Error&);
    std::vector<Reading> trace_ordered(const Point&, const Point&, const Condition*,BarrelFit* = nullptr) const;
    std::vector<Vec> manufacture(om::transport::Packed&, const Point&,const Condition*) const;
    void perturb(std::vector<Singlet>&, std::vector<Glass>&, const Point&,const Condition*, double focus=0,
                 std::ostream* barrel_report=nullptr,BarrelFit* fit=nullptr) const;
    std::vector<Reading> invalid_geometry() const;
    std::vector<Error> errors;
    std::vector<Requirement> requirements;
    std::vector<Reading> reference;
    std::vector<Control> controls;
    std::map<std::string, Drive> drives;
    std::size_t max_evaluations = 0;
    double emitted = 0;
    struct Workspace {
        om::transport::Packed packed;
        std::vector<om::transport::Ray> rays;
        std::vector<double> x, y, power;
        std::vector<unsigned char> seen;
        explicit Workspace(const Scene& s) : packed(s.packed), seen(s.rays.size()) {}
    };
    struct Variable {
        std::size_t row;
        double lo=0, hi=0, price=1, reference=1, exponent=1;
        Point scales, prices;
        double coordinate(double initial) const;
        double scale(double x, double initial) const;
        double cost(double x, double initial) const;
    };
    struct Plan {
        std::vector<Variable> variables;
        std::size_t budget=128, samples=128, validation=512;
        double target=0, sigma=3;
        bool conservative=false, priced=false;
        std::string objective="minimize_cost", unit="relative";
        double fixed=0;
        std::optional<double> cost_budget;
        void configure_cost(const Value&);
        std::size_t combinations() const;
    };
    struct Block {
        std::vector<std::size_t> rows;
        std::vector<Point> factor;
    };
    std::vector<Block> blocks;
    Plan worst, design, allocation;
    Variable price_variable(const Value&, std::size_t row) const;
    void configure_search(const Value&);
    Point draw(std::uint64_t, std::size_t) const;
    static std::pair<double,double> wilson(std::size_t passed, std::size_t n);
    static double uniform(std::uint64_t seed, std::uint64_t counter);
    static Vec rotate(Vec v, Vec axis, double angle);
    std::vector<std::size_t> surfaces_of(const Element&) const;
    void configure_alignment(const Value&, Records&);
    void actuate(om::transport::Packed&, const Point&) const;
    std::vector<Reading> evaluate(Workspace&, const Point&, const Point& settings = {},const Condition* = nullptr) const;
    std::vector<Reading> envelope(Workspace&,const Point&,const Point& = {},
                                  const std::vector<Reading>* factory=nullptr) const;
    std::pair<double,bool> measurement(std::size_t, const Reading&) const;
    Alignment align(Workspace&, const Point&, const std::vector<Reading>&, std::uint64_t seed, std::size_t id) const;
    struct Trial {
        std::vector<double> delta;
        std::vector<Reading> readings;
        Alignment alignment;
        bool factory_invalid=false;
    };
    std::vector<Trial> simulate(std::size_t,std::uint64_t,std::size_t,std::size_t,bool,bool) const;
    struct Yield { std::size_t samples=0,passed=0,invalid=0; };
    Yield manufacturing_yield(std::size_t,std::uint64_t,std::size_t,std::size_t,bool) const;
public:
    static std::string design_barrel(Prescription&,Records&,std::size_t,
                                     const std::vector<std::array<double,2>>&,std::size_t workers);
    Study(Value root, Records&,bool sweep=false);
    std::string sweep() const;
    std::string search(const std::string& method, std::uint64_t seed, std::size_t workers, bool compensate) const;
    // Zero samples selects the two-sided sensitivity sweep.
    std::string run(std::size_t samples, std::uint64_t seed, std::size_t first,
                    bool details, std::size_t workers, bool compensate = false) const;
};
}
