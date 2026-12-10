cmake_minimum_required(VERSION 3.16)
project(arrow_lake_microbench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(pmc_harness STATIC
    src/pmc_driver.cc
    src/code_emitter.cc
)
target_include_directories(pmc_harness PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(pmc_harness PUBLIC _GNU_SOURCE)
target_compile_options(pmc_harness PRIVATE -O3 -Wall -Wextra -Wpedantic)

foreach(target_name btb_index_assoc ibp_associativity btb_hit btb_miss btb_characterize bpu_units bpu_deep_probe bpu_validate bpu_arch_probe frontend_probe frontend_validate)
    add_executable(${target_name} src/${target_name}.cc)
    target_link_libraries(${target_name} PRIVATE pmc_harness)
    target_compile_options(${target_name} PRIVATE -O3 -Wall -Wextra -Wpedantic)
endforeach()
