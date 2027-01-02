#pragma once

#include <array>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace optomech {

// Shared tree for the native YAML reader and catalog records. Conversion happens
// where the schema is known, so quoted numbers cannot become measurements.
struct Value {
    enum Kind { Null, Scalar, Mapping, Sequence } kind = Null;
    bool plain = false;
    std::size_t index = 0; // character offset in the original document
    std::string scalar;
    std::map<std::string, Value> fields;
    std::vector<Value> items;

    bool is_map() const { return kind == Mapping; }
    bool is_list() const { return kind == Sequence; }
    bool is_scalar() const { return kind == Scalar; }
    bool is_null() const { return kind == Null; }
    bool has(const std::string& key) const { return fields.count(key) != 0; }
    const Value& get(const std::string& key) const;
    void keys(std::initializer_list<std::string> allowed) const;
    const std::vector<Value>& list() const;
    std::string text() const;
    double number(bool positive = false) const;
    bool boolean() const;
    double num(const std::string& key, double fallback) const;
    std::string str(const std::string& key, std::string fallback = {}) const;
    std::array<double, 3> vec() const;
};

Value parse_yaml(const std::string& text);
Value parse_scene_yaml(const std::string& text);

} // namespace optomech
