cmake_minimum_required(VERSION 3.22)

# Old subprojects (freetype, lua, luabridge) declare cmake_minimum_required < 3.10,
# which CMake 4 rejects or warns about
set(CMAKE_POLICY_VERSION_MINIMUM 3.10)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
# gnu++17 like the Code::Blocks project. With strict c++17 GCC does not predefine WIN32,
# so sigslot picks a different mutex type depending on whether <windows.h> was included first
set(CMAKE_CXX_EXTENSIONS YES)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

project (OpenFlatland VERSION 0.1.2)

# enable project folders
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
set_property(GLOBAL PROPERTY PREDEFINED_TARGETS_FOLDER "CMake")

set(OpenFlatland_AppSRC
    main.cpp
    src/application.cpp
    src/ann_viewer_widget.cpp
    src/entity_vision_viewer_widget.cpp
    src/genome_widget.cpp
    src/colorize_circle_shape.cpp
    src/colorize_ray_data.cpp
    src/console_widget.cpp
    src/const_element.cpp
    src/const_element_line.cpp
    src/const_elements_factory.cpp
    src/entity.cpp
    src/entity_factory.cpp
    src/entity_ghost.cpp
    src/entity_shell.cpp
    src/entity_motion.cpp
    src/drawable_entity_energy.cpp
    src/drawable_entity_motion.cpp
    src/drawable_entity_vision.cpp
    src/drawable_object.cpp
    src/drawable_spiking_neural_network.cpp
    src/energy_point.cpp
    src/energy_points_factory.cpp
    src/environment_editor.cpp
    src/environment_zones.cpp
    src/environment_mechanisms.cpp
    src/mechanism.cpp
    src/environment_flora.cpp
    src/plant.cpp
    src/fruit.cpp
    src/environment_fauna.cpp
    src/critter.cpp
    src/hazard.cpp
    src/zone_shape.cpp
    src/simulation_probe.cpp
    src/entity_energy.cpp
    src/entity_scent.cpp
    src/entity_vision.cpp
    src/entity_vision_node.cpp
    src/ray_data.cpp
    src/font_factory.cpp
    src/gui_widgets_layer.cpp
    src/information_widget.cpp
    src/performance_logger.cpp
    src/physics_body.cpp
    src/property_editor_widget.cpp
    src/ranking_widget.cpp
    src/spiking_neural_network.cpp
    src/neural_population.cpp
    src/neuron_layer.cpp
    src/neuron_layer_container.cpp
    src/neuron_layer_ray.cpp
    src/neuron_layer_vector.cpp
    src/artificial_neuron_engine.cpp
    src/world.cpp
)

add_definitions(-DSFML_STATIC)
add_definitions(-DGLEW_STATIC)
add_definitions(-DSERIALIZABLE_USE_LUA)
add_definitions(-DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_OMP)
add_definitions(-DUSE_RAYDATA_EXT_TYPE)
add_definitions(-DUSE_THRUST_EXT_TYPE)

# Same debug switches as the Code::Blocks Debug target
add_compile_definitions(
    $<$<CONFIG:Debug>:CODE_FRAME_REFERENCE_MANAGER_DEBUG>
    $<$<CONFIG:Debug>:ENTITY_VISION_DEBUG>
    $<$<CONFIG:Debug>:PATH_FIELD>
)

include_directories( include )
include_directories( libraries/CTPL-master )
include_directories( libraries/TinyThread++-1.0/source )
include_directories( libraries/SFML/include )
include_directories( libraries/imgui-sfml )
include_directories( libraries/imgui )
include_directories( libraries/box2d/include )
include_directories( libraries/thrust )

set(BOX2D_BUILD_EXAMPLES     OFF CACHE BOOL "BOX2D build examples")
set(BOX2D_BUILD_STATIC       ON  CACHE BOOL "BOX2D static build")
set(BOX2D_BUILD_SHARED       OFF CACHE BOOL "BOX2D shared build")
set(BOX2D_BUILD_TESTBED      OFF CACHE BOOL "BOX2D testbed build")
set(BOX2D_BUILD_UNIT_TESTS   OFF CACHE BOOL "BOX2D unit tests build")
set(SFML_USE_STATIC_STD_LIBS ON  CACHE BOOL "SFML use static std libs")
set(SFML_BUILD_AUDIO         OFF CACHE BOOL "SFML build audio")
set(BUILD_SHARED_LIBS        OFF CACHE BOOL "Build shared libs")
set(IMGUI_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libraries/imgui)

option(IMGUI_SFML_FIND_SFML "Use find_package to find SFML" OFF)

# Add sub-directories
add_subdirectory(libraries/codeframe-master )
add_subdirectory(libraries/codeframe-master/thirdparty/lua-5.3.5/src )
add_subdirectory(libraries/codeframe-master/thirdparty/luabridge-master )
add_subdirectory(libraries/box2d )
add_subdirectory(libraries/SFML )
add_subdirectory(libraries/imgui-sfml )

# Spiking neural network runtime, shared with applications that run exported brains
set(SNN_CORE_TESTS OFF CACHE BOOL "Build the snn-core tests")
add_subdirectory(libraries/snn-core )

add_executable(OpenFlatland_App
    ${OpenFlatland_AppSRC}
)

set_target_properties(OpenFlatland_App PROPERTIES
    OUTPUT_NAME "OpenFlatland"
    CLEAN_DIRECT_OUTPUT 1
)

set_target_properties(OpenFlatland_App PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS YES
)

target_include_directories( OpenFlatland_App
    PUBLIC ${PROJECT_SOURCE_DIR}/include )
    
target_include_directories( OpenFlatland_App
    PUBLIC ${PROJECT_SOURCE_DIR}/libraries/codeframe-master/include )
   
target_link_libraries( OpenFlatland_App
    codeframe 
    sfml-graphics 
    sfml-network 
    sfml-window 
    sfml-system
    ImGui-SFML::ImGui-SFML
    box2d
    snn_core
    lualib
    pthread
)

target_compile_options( OpenFlatland_App PRIVATE -Wall )

# Creatures (networks, vision rays, scent) are calculated in parallel
find_package( OpenMP REQUIRED )
target_link_libraries( OpenFlatland_App OpenMP::OpenMP_CXX )

if(MINGW)
target_link_options( OpenFlatland_App PRIVATE -static -static-libgcc -static-libstdc++ )
endif()

if(SFML_OS_WINDOWS OR SFML_OS_ANDROID OR SFML_OS_IOS)
target_link_libraries( OpenFlatland_App sfml-main )
endif()

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/arial.ttf
        DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/examples/OpenFlatland_cfg.xml
        DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
        
# CUDA backend of the brains, next to the program. Without it the brains run on the CPU
if(TARGET snn_cuda)
    add_dependencies( OpenFlatland_App snn_cuda )
    add_custom_command( TARGET OpenFlatland_App POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SNN_CUDA_LIBRARY} $<TARGET_FILE_DIR:OpenFlatland_App> )
endif()
