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
};

struct Image;
struct Scene;
void ordered_image(const Scene& scene, double pupil, const std::string& source, Image& image,
                   std::size_t rays, std::size_t batch, std::size_t workers);
Prescription prescription(const Value& root);
std::string fixed_report(const Prescription& spec, Records& records, std::size_t rays,
                         std::size_t batch, std::size_t workers, bool export_only,
                         const std::vector<std::array<double,2>>& fields = {});
}
