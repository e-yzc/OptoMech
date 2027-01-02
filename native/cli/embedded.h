#pragma once
#include "scene/records.h"
#include <algorithm>
#include <string_view>

namespace {
struct Entry { std::string_view key, value; };
#include "records.inc"

template<std::size_t N>
std::string lookup(const Entry (&rows)[N], std::string key, bool material) {
    for (char& c : key) if (c >= 'a' && c <= 'z') c -= 'a'-'A';
    if (material) {
        key.erase(std::remove_if(key.begin(), key.end(), [](char c) {
            return std::string_view("-_ \t\r\n\v\f").find(c) != std::string_view::npos;
        }), key.end());
        if (key == "AIR" || key == "VACUUM") return {};
    }
    auto it = std::lower_bound(std::begin(rows), std::end(rows), key,
        [](const Entry& row, std::string_view k) { return row.key < k; });
    if (it == std::end(rows) || it->key != key)
        throw std::invalid_argument((material ? "unknown material " : "unknown part ") + key);
    return std::string(it->value);
}

optomech::Records embedded_records() {
    auto records=optomech::Records(
        [](const std::string& name){ return lookup(parts,name,false); },
        [](const std::string& name){ return lookup(materials,name,true); });
    records.support_parts=support_parts;
    records.support_count=sizeof(support_parts)/sizeof(*support_parts);
    return records;
}
}
