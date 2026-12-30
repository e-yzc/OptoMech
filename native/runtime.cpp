// Resolve only the private runtime beside this installation, even through a PATH symlink.
// Isolated mode keeps the calling directory, PYTHONPATH and user packages out of imports.
#include <filesystem>
#include <stdexcept>
#include <vector>
namespace fs = std::filesystem;

#ifdef _WIN32
#include <windows.h>

int run_runtime(wchar_t**) {
    std::wstring module(32768, L'\0');
    DWORD size = GetModuleFileNameW(nullptr, module.data(), DWORD(module.size()));
    if (!size || size >= module.size()) throw std::runtime_error("cannot locate optomech");
    module.resize(size);
    auto python = fs::path(module).parent_path().parent_path() / L"runtime/python.exe";
    // The CRT parses the executable name separately. Preserve the original quoting
    // of every subsequent argument, including empty strings and trailing slashes.
    const wchar_t* tail = GetCommandLineW();
    bool quoted = false;
    while (*tail && (quoted || (*tail != L' ' && *tail != L'\t'))) {
        if (*tail == L'"') quoted = !quoted;
        ++tail;
    }
    auto command = L"\"" + python.wstring() + L"\" -I -B -X utf8 -m optomech" + tail;
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(python.c_str(), command.data(), nullptr, nullptr, TRUE, 0,
                        nullptr, nullptr, &startup, &child))
        throw std::runtime_error("cannot start bundled OptoMech runtime");
    CloseHandle(child.hThread);
    // The child receives console interrupts directly. Wait for its cleanup and status.
    SetConsoleCtrlHandler(nullptr, TRUE);
    DWORD code = 2;
    WaitForSingleObject(child.hProcess, INFINITE);
    GetExitCodeProcess(child.hProcess, &code);
    CloseHandle(child.hProcess);
    return static_cast<int>(code);
}
#else
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

int run_runtime(char** argv) {
#ifdef __APPLE__
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (_NSGetExecutablePath(path.data(), &size)) throw std::runtime_error("cannot locate optomech");
    auto exe = fs::canonical(path.data());
#else
    auto exe = fs::canonical("/proc/self/exe");
#endif
    auto python = exe.parent_path().parent_path() / "runtime/bin/python3";
    std::vector<const char*> args{python.c_str(), "-I", "-B", "-X", "utf8", "-m", "optomech"};
    for (auto arg = argv + 1; *arg; ++arg) args.push_back(*arg);
    args.push_back(nullptr);
    execv(python.c_str(), const_cast<char**>(args.data()));
    throw std::runtime_error("cannot start bundled OptoMech runtime");
}
#endif
