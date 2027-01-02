// Catalog commands in the standalone CLI. Uses the runtime fallback in main.cpp.
#pragma once

std::filesystem::path runtime_site() {
#ifdef _WIN32
    return runtime_directory() / "Lib/site-packages";
#else
    return runtime_directory() / "lib/python3.12/site-packages";
#endif
}

// An audit can update an installed YAML file. On any change let the ordinary
// catalog loader validate the new records and recompute the audit summaries.
bool listing_current(bool glass = false) {
    try {
        if (!std::filesystem::exists(runtime_directory())) return true;  // standalone embedded catalog
        auto root = runtime_site() / "optomech/parts";
        Files files;
        if (glass) {
            std::ifstream in(root / "materials.yaml", std::ios::binary);
            if (!in) return false;
            files.emplace_back("materials.yaml", std::string(std::istreambuf_iterator<char>(in), {}));
        } else scan((root / "catalog").u8string().c_str(), files);
        std::sort(files.begin(), files.end());
        std::uint64_t hash = 14695981039346656037ULL;
        for (const auto& [name, data] : files) {
            for (const auto* field : {&name, &data}) {
                for (unsigned char c : *field) hash = (hash ^ c) * 1099511628211ULL;
                hash *= 1099511628211ULL;  // NUL separator
            }
        }
        return hash == (glass ? glass_fingerprint : listing_fingerprint);
    } catch (const std::runtime_error&) {
        return false;
    }
}


template<class Char>
int audit_dimensions(int argc, Char** argv) {
    if (!listing_current()) return fallback(argv);
    std::vector<const Entry*> selection;
    std::set<std::string> seen;
    for (int i=2; i<argc; ++i) {
        auto key=std::filesystem::path(argv[i]).u8string();
        if (key.empty() || key.front()=='-') {
            return fallback(argv);
        }
        if (!seen.insert(key).second) continue;
        for (char& c : key) if (c>='a' && c<='z') c-='a'-'A';
        auto row=std::find_if(std::begin(dimensions),std::end(dimensions),
                              [&](const Entry& e){ return e.key==key; });
        if (row==std::end(dimensions)) {
            return fallback(argv);
        }
        selection.push_back(row);
    }
    if (argc==2) for (const auto& row : dimensions) selection.push_back(&row);
    std::map<std::string,std::size_t> counts;
    std::cout << R"({"parts":[)";
    bool first=true;
    for (auto row : selection) {
        ++counts[dimension_status[row-dimensions]];
        std::cout << (first ? "" : ",") << row->value;
        first=false;
    }
    std::cout << R"(],"summary":{)";
    first=true;
    for (const auto& [status,count] : counts) {
        std::cout << (first ? "" : ",") << optomech::quote(status) << ':' << count;
        first=false;
    }
    std::cout << "}," << (dimension_meta+1) << '\n';
    return 0;
}

template<class Char>
int list_parts(int argc, Char** argv) {
    // Leave help, unusual argparse spellings and syntax errors to the shared parser.
    std::string vendor;
    if (argc > 2) {
        auto option = std::filesystem::path(argv[2]).u8string();
        if (argc == 3 && option.rfind("--vendor=", 0) == 0)
            vendor = option.substr(9);
        else if (argc == 4 && option == "--vendor" && argv[3][0] != '-')
            vendor = std::filesystem::path(argv[3]).u8string();
        else return fallback(argv);
    }
    auto key = vendor;
    for (char& c : key) {
        if (c < 32 || c > 126) return fallback(argv);  // Unicode case folding
        if (c >= 'A' && c <= 'Z') c += 'a'-'A';
    }
    if (!listing_current()) return fallback(argv);
    bool first = true;
    for (const auto& row : listing) {
        if (argc > 2 && row.key != key) continue;
        std::cout << (first ? "{\n  \"parts\": [\n" : ",\n") << row.value;
        first = false;
    }
    if (first) {
        auto error = "unknown vendor '" + vendor + "'. Vendors in the catalog: " + listing_vendors;
        std::cout << "{\n  \"error\": " << optomech::quote(error) << "\n}\n";
        return 2;
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
