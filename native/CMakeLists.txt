cmake_minimum_required(VERSION 3.18)
project(optomech_native LANGUAGES C CXX)
option(OPTOMECH_STANDALONE "Build the standalone geometric CLI instead of the Python module" OFF)
option(OPTOMECH_CHECK_SIMD "Build the ordered ray parity check alongside the standalone CLI" OFF)

# Keep the parser private. In particular, don't expose libyaml symbols to PyYAML.
set(yaml vendor/yaml)
add_library(om_yaml STATIC ${yaml}/api.c ${yaml}/reader.c ${yaml}/scanner.c ${yaml}/parser.c)
set_target_properties(om_yaml PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
target_include_directories(om_yaml PUBLIC ${yaml})
target_compile_definitions(om_yaml PUBLIC YAML_DECLARE_STATIC PRIVATE
    YAML_VERSION_MAJOR=0 YAML_VERSION_MINOR=2 YAML_VERSION_PATCH=7 YAML_VERSION_STRING="0.2.7")

add_library(om_core STATIC
    bill.cpp image_core.cpp fft.cpp barrel.cpp barrel_design.cpp prescription.cpp prescription_trace.cpp
    report.cpp report_scene.cpp detector_report.cpp mechanics_report.cpp bench_optimize.cpp
    transport.cpp transport_tables.cpp value.cpp records.cpp dispersion.cpp scene.cpp
    mechanics.cpp mechanics_collision.cpp mechanics_scene.cpp mount_stack.cpp
    thermal.cpp thermal_materials.cpp thermal_paths.cpp
    tolerance.cpp tolerance_simulation.cpp tolerance_robust.cpp tolerance_cost.cpp tolerance_report.cpp
    tolerance_alignment.cpp tolerance_glass.cpp tolerance_surfaces.cpp geometric.cpp spot.cpp polarization.cpp
    field_core.cpp wave_scene.cpp attach.cpp beam_power.cpp differentials.cpp ordered_memory.cpp)
set_target_properties(om_core PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
target_link_libraries(om_core PRIVATE om_yaml)
option(OPTOMECH_LAPACK "Use LP64 LAPACK for large rank-deficient ordered steps" ${APPLE})
if(OPTOMECH_LAPACK)
    if(APPLE)
        find_library(om_accelerate Accelerate REQUIRED)
        target_link_libraries(om_core PRIVATE ${om_accelerate})
    else()
        set(BLA_SIZEOF_INTEGER 4)
        find_package(LAPACK REQUIRED)
        target_link_libraries(om_core PRIVATE LAPACK::LAPACK)
    endif()
    target_sources(om_core PRIVATE ordered_rank.cpp)
    target_compile_definitions(om_core PUBLIC OM_ORDERED_LAPACK)
endif()
target_compile_features(om_core PUBLIC cxx_std_17)
if(MSVC)
    target_compile_options(om_core PUBLIC /fp:strict /utf-8)
else()
    target_compile_options(om_core PUBLIC -ffp-contract=off)
endif()
if(NOT APPLE AND NOT MSVC AND NOT EMSCRIPTEN)
    find_package(OpenMP REQUIRED)
    target_link_libraries(om_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# Build each x86 kernel separately. In particular the feature probe and the
# default ray loop must run before we know whether YMM/ZMM state is available.
set(dispatch_default OFF)
if((WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux") AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(dispatch_default ON)
endif()
option(OPTOMECH_X86_DISPATCH "Build runtime-selected x86-64 ray kernels" ${dispatch_default})
if(OPTOMECH_X86_DISPATCH)
    target_sources(om_core PRIVATE ordered_dispatch.cpp ordered_avx2.cpp ordered_avx512.cpp)
    target_compile_definitions(om_core PUBLIC OM_ORDERED_DISPATCH)
    if(MSVC)
        set_source_files_properties(ordered_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
        set_source_files_properties(ordered_avx512.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX512)
    else()
        set_property(SOURCE prescription_trace.cpp ordered_bind.cpp ordered_dispatch.cpp ../tests/native/ordered_simd.cpp
            APPEND PROPERTY COMPILE_OPTIONS -march=x86-64)
        set_source_files_properties(ordered_avx2.cpp PROPERTIES COMPILE_OPTIONS "-march=x86-64;-mavx2")
        set_source_files_properties(ordered_avx512.cpp PROPERTIES COMPILE_OPTIONS "-march=x86-64;-mavx512f")
    endif()
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # The ordered ray loop uses masked roots and divisions. GCC cannot
    # vectorize these while preserving math errno and synchronous FP traps.
    # Preserve signed zeros, NaN/Inf checks and operation order. Keep FMA contraction off.
    set_property(SOURCE prescription_trace.cpp ordered_bind.cpp ordered_avx2.cpp ../tests/native/ordered_simd.cpp APPEND PROPERTY
        COMPILE_OPTIONS -fno-math-errno -fno-trapping-math)
endif()

if(OPTOMECH_STANDALONE)
    if(NOT EMSCRIPTEN)
        find_package(Python 3.12 REQUIRED COMPONENTS Interpreter)
    endif()
    # Revalidate deletions as well as edits. Preserve timestamps for unchanged inputs.
    add_custom_target(embedded_catalog
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/bundle.py" records.tmp
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different records.tmp records.inc
        BYPRODUCTS records.inc records.tmp VERBATIM)
    if(EMSCRIPTEN)
        # The offline optical inspector runs the same session in a web worker.
        # Keep exceptions enabled so a rejected scene never aborts the worker.
        add_executable(inspector inspect_wasm.cpp)
        add_dependencies(inspector embedded_catalog)
        target_include_directories(inspector PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(inspector PRIVATE om_core)
        target_compile_options(om_core PUBLIC -fexceptions)
        target_link_options(inspector PRIVATE -fexceptions --no-entry -sALLOW_MEMORY_GROWTH=1
            -sSTACK_SIZE=2097152 -sMODULARIZE=1 -sEXPORT_NAME=Optics -sENVIRONMENT=worker
            -sSINGLE_FILE=1 -sEXPORTED_RUNTIME_METHODS=HEAPU8 -sEXPORTED_FUNCTIONS=_malloc,_free)
        return()
    endif()
    target_compile_definitions(om_core PUBLIC OPTOMECH_INSPECT_CANCEL)
    if(BUILD_TESTING)
        enable_testing()
        add_executable(differential_basis ../tests/native/differential_basis.cpp)
        target_include_directories(differential_basis PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(differential_basis PRIVATE om_core)
        add_test(NAME differential_basis COMMAND differential_basis)
    endif()
    if(OPTOMECH_CHECK_SIMD)
        add_executable(ordered_simd ../tests/native/ordered_simd.cpp)
        target_include_directories(ordered_simd PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(ordered_simd PRIVATE om_core)
        add_executable(ordered_solver ../tests/native/ordered_solver.cpp)
        target_include_directories(ordered_solver PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(ordered_solver PRIVATE om_core)
    endif()
    add_executable(optomech-native main.cpp inspect.cpp runtime.cpp)
    if(WIN32)
        target_link_libraries(optomech-native PRIVATE ws2_32 shell32)
    endif()
    set(static "../optomech/view/static")
    install(FILES ${static}/inspect.html ${static}/inspect.js ${static}/lighting.js ${static}/three/three.module.min.js
                  ${static}/three/OrbitControls.js ${static}/three/LICENSE DESTINATION share/optomech/inspect)
    set_target_properties(optomech-native PROPERTIES OUTPUT_NAME optomech)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set_target_properties(optomech-native PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
    endif()
    add_dependencies(optomech-native embedded_catalog)
    target_include_directories(optomech-native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(optomech-native PRIVATE om_core)
    install(TARGETS optomech-native RUNTIME DESTINATION bin)
    install(FILES ../LICENSE ../THIRD_PARTY_NOTICES.md LICENSE.pocketfft LICENSE.buchdahl DESTINATION share/optomech)
    install(FILES vendor/yaml/License DESTINATION share/optomech RENAME LICENSE.libyaml)
    return()
endif()

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)
nanobind_add_module(_optomech_native STABLE_ABI NOMINSIZE
    module.cpp fft_bind.cpp catalog.cpp field.cpp physical_bind.cpp turn.cpp interact.cpp nearest.cpp clip.cpp phases.cpp power.cpp focus.cpp
    trace_power.cpp spatial.cpp bookkeeping.cpp segments.cpp regroup.cpp mesh_map.cpp owned.h
    transport_bind.cpp scene_bind.cpp mechanics_bind.cpp geometric_bind.cpp attach_bind.cpp viewer_bind.cpp
    ordered_bind.cpp)
target_link_libraries(_optomech_native PRIVATE om_core)
install(TARGETS _optomech_native LIBRARY DESTINATION . RUNTIME DESTINATION .)

# Editable installs read the checkout. The browser builder packages its own data.
if(SKBUILD_STATE STREQUAL "wheel" AND NOT EMSCRIPTEN)
    set(snapshot "${CMAKE_CURRENT_BINARY_DIR}/snapshot.json")
    add_custom_target(catalog_snapshot ALL
        COMMAND "${Python_EXECUTABLE}" -m optomech.parts.catalog "${snapshot}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.." VERBATIM)
    install(FILES "${snapshot}" DESTINATION optomech/parts/catalog)
endif()
