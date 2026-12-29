// One opportunistic CLI read during imports. Python verifies the names, order and
// contents and handles any failure through the ordinary catalog loader.
#include <nanobind/nanobind.h>

#ifdef __EMSCRIPTEN__
void bind_catalog(nanobind::module_ &) {}  // Browser installs use the bundled snapshot.
#else
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <cstring>
#include <filesystem>
#else
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nb = nanobind;
namespace {
using Files = std::vector<std::pair<std::string, std::string>>;

[[noreturn]] void unavailable() {
    throw std::runtime_error("Catalog prefetch unavailable");
}

std::string contents(FILE *stream) {
    if (!stream) unavailable();
    std::unique_ptr<FILE, decltype(&fclose)> guard(stream, &fclose);
    // Large or non-terminating inputs go through the ordinary loader.
    char buf[65536];
    auto n = std::fread(buf, 1, sizeof(buf), stream);
    if (!std::feof(stream) || std::ferror(stream)) unavailable();
    return std::string(buf, n);
}

#ifdef _WIN32
void scan(const char *root, Files &files) {
    namespace fs = std::filesystem;
    for (const auto &vendor : fs::directory_iterator(fs::u8path(root))) {
        if (!vendor.is_directory()) continue;
        for (const auto &entry : fs::directory_iterator(vendor.path())) {
            const auto name = entry.path().filename().u8string();
            if (name.size() < 5 || _stricmp(name.c_str() + name.size() - 5, ".yaml")) continue;
            if (!entry.is_regular_file()) unavailable();
            auto key = vendor.path().filename().u8string() + "/" + name;
            files.emplace_back(key, contents(_wfopen(entry.path().c_str(), L"rb")));
        }
    }
}
#else
// POSIX directory access also works on Intel macOS deployment targets predating std::filesystem.
template <typename F>
void entries(const std::string &path, F visit) {
    std::unique_ptr<DIR, decltype(&closedir)> dir(opendir(path.c_str()), &closedir);
    if (!dir) unavailable();
    for (;;) {
        errno = 0;
        auto *entry = readdir(dir.get());
        if (!entry) {
            if (errno) unavailable();
            return;
        }
        std::string name = entry->d_name;
        if (name != "." && name != "..") visit(dirfd(dir.get()), name);
    }
}

void scan(const char *root, Files &files) {
    entries(root, [&](int base, const std::string &vendor) {
        struct stat st;
        if (fstatat(base, vendor.c_str(), &st, 0)) unavailable();
        if (!S_ISDIR(st.st_mode)) return;
        entries(std::string(root) + "/" + vendor, [&](int dir, const std::string &name) {
            if (name.size() < 5 || name.compare(name.size() - 5, 5, ".yaml")) return;
            // Never wait on a pipe, even if a record is replaced between stat and open.
            if (fstatat(dir, name.c_str(), &st, 0) || !S_ISREG(st.st_mode)) unavailable();
            auto key = vendor + "/" + name;
            int fd = openat(dir, name.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
            if (fd < 0) unavailable();
            FILE *stream = fdopen(fd, "rb");
            if (!stream) close(fd);
            files.emplace_back(std::move(key), contents(stream));
        });
    });
}
#endif

nb::dict read_catalog(const char *directory) {
    Files files;
    {
        nb::gil_scoped_release release;
        scan(directory, files);
    }
    nb::dict result;
    for (const auto &[name, data] : files)
        result[nb::str(name.c_str())] = nb::bytes(data.data(), data.size());
    return result;
}
} // namespace

void bind_catalog(nb::module_ &m) {
    m.def("read_catalog", &read_catalog, nb::arg("directory"));
}
#endif
