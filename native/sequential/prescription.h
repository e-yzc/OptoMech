#pragma once
#include "scene/records.h"
#include "mechanics/barrel.h"
#include "scene/scene.h"
#include <optional>
#include <tuple>
#include <variant>

namespace optomech {
double profile_clearance(double gap, double radius, const Profile&, double, const Profile&, double, double quadratic);
bool profiles_separated(double gap, double radius, const Profile&, double, const Profile&, double);

struct Singlet {
    std::string name;
    double r1, r2, thickness, diameter, gap;
    std::variant<double, std::string> material;
    Profile front, back;
    double clear=0; // effective barrel opening at both faces, zero for unmounted glass
    std::array<double,2> vertices(double vertex) const {
        const double mid=vertex+thickness/2;
        return {mid-thickness/2,mid+thickness/2};
    }
    double& variable(const std::string& attr);
};

struct FocalConstraint {
    std::string measure;
    double target, wavelength;
    std::size_t lens;
    std::string attr;
    double lower, upper;
};

using Tolerance = std::optional<std::variant<double,std::vector<double>>>;

struct Prescription {
    std::string name;
    double pupil;
    std::vector<double> wavelengths;
    std::vector<Singlet> lenses;
    std::vector<std::tuple<std::string,std::string,double,double>> variables;
    std::vector<std::tuple<std::string,double,double,std::optional<double>,Tolerance>> objectives;
    int max_iterations = 40;
    std::optional<FocalConstraint> focal_constraint;
    std::vector<std::array<double,2>> fields;
    std::vector<double> field_weights;
    std::optional<Barrel> barrel;
    std::string bench() const;
    void check_clearance() const;
    std::string json() const;
};

void validate_barrel_design(const Value&,const Prescription&);
struct Image;
struct ImagingOptions {
    std::size_t samples=128;
    std::vector<double> weights,offsets;
    std::array<double,2> field{};
};
std::string image_prescription(const Prescription& p,Records& records,std::size_t workers,ImagingOptions options);
enum class SequentialStrategy { active_set, projected, trust_region };
std::string optimize_prescription(Prescription& p, Records& records, std::size_t rays,
                                  std::size_t batch, std::size_t workers,
                                  const std::vector<std::array<double,2>>& fields, SequentialStrategy strategy,
                                  std::size_t draft_rays=0);
struct Scene;
void ordered_image(const Scene& scene, double pupil, const std::string& source, Image& image,
                   std::size_t rays, std::size_t batch, std::size_t workers);
Prescription prescription(const Value& root);
std::string fixed_report(const Prescription& spec, Records& records, std::size_t rays,
                         std::size_t batch, std::size_t workers, bool export_only,
                         const std::vector<std::array<double,2>>& fields = {}, bool geometry_only=false);
}
