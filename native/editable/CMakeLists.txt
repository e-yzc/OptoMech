cmake_minimum_required(VERSION 3.18)
project(optomech_editable LANGUAGES C CXX)

# uv creates a fresh isolated build environment on each sync. Keep nanobind's
# source and include paths stable so Ninja can reuse the binding objects.
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import nanobind as nb, pathlib; print(pathlib.Path(nb.cmake_dir()).parent.as_posix(), nb.__version__, sep=';')"
    OUTPUT_VARIABLE nb OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Could not locate nanobind in the build environment")
endif()
list(GET nb 0 source)
list(GET nb 1 version)
set(dep "${CMAKE_CURRENT_BINARY_DIR}/nanobind-${version}")
file(COPY "${source}/cmake" "${source}/include" "${source}/src" "${source}/ext" DESTINATION "${dep}")
set(nanobind_DIR "${dep}/cmake")

# scikit-build-core clears the top-level CMakeFiles when the environment
# changes. A subdirectory keeps the object files with their dependency data.
add_subdirectory(.. native)
