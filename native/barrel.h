#pragma once
#include "value.h"
#include <iosfwd>
#include <string>

namespace optomech {
struct Singlet;

// All axial stations are relative to the front shoulder, positive toward the image.
struct BarrelScale {
    double housing=1, ring=1, detector=1;
    std::vector<double> spacers;
};
struct Barrel {
    struct Annulus {
        std::string material;
        double inner,outer; // diameters
    };
    std::string material,detector_material;
    double bore,shoulder,ring_thickness,play,sensor_offset;
    Annulus ring;
    std::vector<Annulus> spacers;
    // Fixed manufacturing dimensions inferred at design time.
    std::vector<double> lengths,gaps;
    double stop,flange;
    std::string inputs;

    static Barrel parse(const Value&,const std::vector<Singlet>&);
    void size_for(const std::vector<Singlet>&);
    void apply(std::vector<Singlet>&,const BarrelScale&,const std::vector<double>& slopes,
               double focus,double bore_error,std::ostream* report=nullptr) const;
    std::string report(std::vector<Singlet>) const;
};
}
