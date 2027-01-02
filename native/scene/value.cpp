#include "scene/value.h"
#include <yaml.h>

#include <algorithm>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace optomech {
namespace {
using std::string;

string lower(string text) {
    for (char& c : text)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return text;
}

bool truth(const string& s) { return s == "yes" || s == "true" || s == "on"; }
bool falsity(const string& s) { return s == "no" || s == "false" || s == "off"; }

// libyaml owns all tokenization. Unsupported YAML features fail explicitly
// rather than silently discarding inherited keys or changing their precedence.
class Reader {
    yaml_parser_t parser{};
    yaml_event_t event{};
    bool scene_yaml;

    [[noreturn]] void fail(const string& message) const {
        throw std::invalid_argument(message + " at line " + std::to_string(event.start_mark.line + 1) +
                                    ", column " + std::to_string(event.start_mark.column + 1));
    }

    void next() {
        yaml_event_delete(&event);
        if (!yaml_parser_parse(&parser, &event))
            throw std::invalid_argument("invalid YAML at line " + std::to_string(parser.problem_mark.line + 1));
    }

    Value node(int depth = 0) {
        if (depth >= 64) fail("excessive YAML nesting");
        Value v;
        v.index = event.start_mark.index;
        if (event.type == YAML_SCALAR_EVENT) {
            const auto& s = event.data.scalar;
            if (s.anchor || s.tag) fail("unsupported scalar tag or anchor");
            v.scalar.assign(reinterpret_cast<const char*>(s.value), s.length);
            v.plain = s.style == YAML_PLAIN_SCALAR_STYLE;
            // PyYAML treats 1e-6 and 1.0e6 as strings. Only apply its
            // exponent rules to user YAML, never generated JSON records.
            if (scene_yaml && v.plain) {
                const auto e = v.scalar.find_first_of("eE");
                if (e != string::npos && v.scalar.find_first_not_of("0123456789.+-eE") == string::npos &&
                    (v.scalar.find('.') >= e || v.scalar.find_first_of("+-", e+1) != e+1))
                    v.plain = false;
            }
            if (!(v.plain && (v.scalar.empty() || v.scalar == "~" || lower(v.scalar) == "null")))
                v.kind = Value::Scalar;
        } else if (event.type == YAML_MAPPING_START_EVENT) {
            const auto& m = event.data.mapping_start;
            if (m.anchor || m.tag) fail("unsupported mapping tag or anchor");
            v.kind = Value::Mapping;
            next();
            while (event.type != YAML_MAPPING_END_EVENT) {
                if (event.type != YAML_SCALAR_EVENT) fail("expected a scalar key");
                const auto& key = event.data.scalar;
                string name(reinterpret_cast<const char*>(key.value), key.length);
                if (name == "<<" || key.anchor || key.tag) fail("unsupported mapping key");
                if (v.has(name)) fail("duplicate key '" + name + "'");
                next();
                v.fields.emplace(std::move(name), node(depth + 1));
            }
        } else if (event.type == YAML_SEQUENCE_START_EVENT) {
            const auto& s = event.data.sequence_start;
            if (s.anchor || s.tag) fail("unsupported sequence tag or anchor");
            v.kind = Value::Sequence;
            next();
            while (event.type != YAML_SEQUENCE_END_EVENT) v.items.push_back(node(depth + 1));
        } else {
            fail("unsupported YAML event");
        }
        next();
        return v;
    }

public:
    explicit Reader(const string& data, bool scene_yaml = false) : scene_yaml(scene_yaml) {
        if (!yaml_parser_initialize(&parser)) throw std::bad_alloc();
        yaml_parser_set_input_string(&parser, reinterpret_cast<const unsigned char*>(data.data()), data.size());
    }
    ~Reader() {
        yaml_event_delete(&event);
        yaml_parser_delete(&parser);
    }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    Value root() {
        next();
        if (event.type != YAML_STREAM_START_EVENT) fail("expected YAML stream");
        next();
        if (event.type != YAML_DOCUMENT_START_EVENT) fail("expected YAML document");
        next();
        auto value = node();
        if (event.type != YAML_DOCUMENT_END_EVENT) fail("expected document end");
        next();
        if (event.type != YAML_STREAM_END_EVENT) fail("multiple YAML documents");
        return value;
    }
};
} // namespace

Value parse_yaml(const std::string& text) { return Reader(text).root(); }
Value parse_scene_yaml(const std::string& text) { return Reader(text, true).root(); }


const Value& Value::get(const std::string& key) const {
    auto it = fields.find(key);
    if (it == fields.end()) throw std::invalid_argument("missing key: " + key);
    return it->second;
}

void Value::keys(std::initializer_list<std::string> allowed) const {
    if (!is_map()) throw std::invalid_argument("expected a mapping");
    for (const auto& [key, value] : fields)
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            throw std::invalid_argument("unsupported key: " + key);
}

const std::vector<Value>& Value::list() const {
    if (!is_list()) throw std::invalid_argument("expected a list");
    return items;
}

std::string Value::text() const {
    if (!is_scalar() || scalar.empty() || scalar.find('\0') != string::npos)
        throw std::invalid_argument("expected nonempty text");
    if (plain) {
        auto word = lower(scalar);
        // A sign can begin a decimal. An internal hyphen in a stock number
        // such as 32-477 makes it text, even without quotes.
        const bool numeric = word.find_first_not_of("0123456789.+-") == string::npos &&
                             word.find_first_of("+-", 1) == string::npos;
        if (truth(word) || falsity(word) || numeric)
            throw std::invalid_argument("expected text, got " + scalar);
    }
    return scalar;
}

bool Value::boolean() const {
    if (is_scalar() && plain) {
        auto word = lower(scalar);
        if (truth(word)) return true;
        if (falsity(word)) return false;
    }
    throw std::invalid_argument("expected a boolean");
}

double Value::number(bool positive) const {
    // Do not silently read YAML 1.1 octal integers as decimal numbers.
    auto start = scalar.find_first_of("+-") == 0 ? 1u : 0u;
    if (!is_scalar() || !plain || scalar.size() <= start ||
        (scalar[start] == '0' && scalar.size() > start + 1 &&
         scalar.find_first_of(".eE") == string::npos))
        throw std::invalid_argument("expected an unquoted decimal number, got " + scalar);
    std::istringstream input(scalar);
    input.imbue(std::locale::classic());
    double n;
    if (!(input >> n) || !input.eof() || !std::isfinite(n) || (positive && n <= 0))
        throw std::invalid_argument("invalid numeric value: " + scalar);
    return n;
}

double Value::num(const std::string& key, double fallback) const {
    return has(key) ? get(key).number() : fallback;
}

std::string Value::str(const std::string& key, std::string fallback) const {
    return has(key) ? get(key).text() : fallback;
}

std::array<double, 3> Value::vec() const {
    if (list().size() != 3) throw std::invalid_argument("expected three coordinates");
    std::array<double, 3> v{};
    for (std::size_t i = 0; i < 3; ++i) {
        v[i] = items[i].number();
        if (std::abs(v[i]) > 1e9) throw std::invalid_argument("coordinate exceeds 1e9");
    }
    return v;
}
} // namespace optomech
