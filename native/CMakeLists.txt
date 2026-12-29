cmake_minimum_required(VERSION 3.18)
project(optomech_native LANGUAGES CXX)
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)
nanobind_add_module(_optomech_native STABLE_ABI NOMINSIZE
    module.cpp catalog.cpp field.cpp turn.cpp interact.cpp nearest.cpp clip.cpp phases.cpp power.cpp focus.cpp
    trace_power.cpp spatial.cpp bookkeeping.cpp segments.cpp regroup.cpp mesh_map.cpp owned.h
    physics.h interaction.h intersection.h)
target_compile_features(_optomech_native PRIVATE cxx_std_17)
if(MSVC)
    target_compile_options(_optomech_native PRIVATE /fp:strict)
else()
    target_compile_options(_optomech_native PRIVATE -ffp-contract=off)
endif()
if(NOT APPLE AND NOT MSVC AND NOT EMSCRIPTEN)
    find_package(OpenMP REQUIRED)
    target_link_libraries(_optomech_native PRIVATE OpenMP::OpenMP_CXX)
endif()
install(TARGETS _optomech_native LIBRARY DESTINATION . RUNTIME DESTINATION .)

# Editable installs read the checkout. The browser builder packages its own data.
if(SKBUILD_STATE STREQUAL "wheel" AND NOT EMSCRIPTEN)
    set(catalog "${CMAKE_CURRENT_SOURCE_DIR}/../optomech/parts/catalog.py")
    set(snapshot "${CMAKE_CURRENT_BINARY_DIR}/snapshot.json")
    add_custom_target(catalog_snapshot ALL
        COMMAND "${Python_EXECUTABLE}" "${catalog}" "${snapshot}"
        VERBATIM)
    install(FILES "${snapshot}" DESTINATION optomech/parts/catalog)
endif()
