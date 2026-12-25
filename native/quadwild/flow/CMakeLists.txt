# Quads from a global field-aligned parametrisation: MIQ, then libQEx.
set(QEX "${CMAKE_SOURCE_DIR}/libs/libQEx")
add_library(lib_flow SHARED main.cpp
    "${QEX}/interfaces/c/qex.cc"
    "${QEX}/src/MeshExtractor.cc"
    "${QEX}/src/predicates.c")
target_include_directories(lib_flow PRIVATE
    "${QEX}/interfaces/c" "${QEX}/src"
    "${CMAKE_SOURCE_DIR}/libs" "${CMAKE_SOURCE_DIR}/libs/CoMISo"
    "${CMAKE_BINARY_DIR}/libs/CoMISo" "${GMM_INCLUDE_DIR}")
# The exact predicates need every operation rounded on its own.
if(NOT MSVC)
    set_source_files_properties("${QEX}/src/predicates.c"
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
target_link_libraries(lib_flow PRIVATE CoMISo OpenMesh::Core libigl::libigl)
