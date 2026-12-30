#pragma once

#include <optional>
#include <string>
#include <vector>

namespace optomech {
class Records;
struct Scene;

// The scene adapters supply the part usages, preserving encounter order for
// fibre assumptions. Cost, ordering and completeness have one implementation.
struct Bill {
    struct Line {
        std::size_t index, rank;
        std::string part;
        std::optional<double> cost;
        std::string note;
        bool orderable;
    };
    std::vector<Line> lines;
    std::vector<std::string> assumptions, unpriced, not_orderable;
    std::size_t count=0;
    double subtotal=0;
    std::optional<double> total;

    void add(const std::string& part, const std::string& kind, std::size_t quantity,
             std::optional<double> price, bool orderable, const std::string& fibre_users);
    void finish(bool all_listed);
};

std::string bill_json(const Scene& scene, Records& records);
}
