#pragma once
#include "records.h"
#include <optional>
#include <tuple>
#include <variant>

namespace optomech {
struct Singlet {
    std::string name;
    double r1, r2, thickness, diameter, gap;
    std::variant<double, std::string> material;
    double& variable(const std::string& attr);
};

struct Prescription {
    std::string name;
    double pupil;
    std::vector<double> wavelengths;
    std::vector<Singlet> lenses;
    std::vector<std::tuple<std::string,std::string,double,double>> variables;
    std::vector<std::tuple<std::string,double,double,std::optional<double>>> objectives;
    int max_iterations = 40;
    std::string bench() const;
    void check_clearance() const;
    std::string json() const;
};

struct Image;
struct ImagingOptions {
    std::size_t samples=128;
    std::vector<double> weights,offsets;
    std::array<double,2> field{};
};
std::string image_prescription(const Prescription& p,Records& records,std::size_t workers,ImagingOptions options);
std::string optimize_prescription(Prescription& p, Records& records, std::size_t rays,
                                  std::size_t batch, std::size_t workers,
                                  const std::vector<std::array<double,2>>& fields, bool variant_v);
struct Scene;
void ordered_image(const Scene& scene, double pupil, const std::string& source, Image& image,
                   std::size_t rays, std::size_t batch, std::size_t workers);
Prescription prescription(const Value& root);
std::string fixed_report(const Prescription& spec, Records& records, std::size_t rays,
                         std::size_t batch, std::size_t workers, bool export_only,
                         const std::vector<std::array<double,2>>& fields = {}, bool geometry_only=false);
}
