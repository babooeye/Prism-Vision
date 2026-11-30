cmake_minimum_required(VERSION 3.24)
project(PrismVision VERSION 0.1.0 LANGUAGES CXX)

if(NOT WIN32)
  message(FATAL_ERROR "The current desktop shell is Windows-only.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc videoio dnn)
find_package(onnxruntime CONFIG REQUIRED)

add_executable(PrismVision WIN32
  app/windows/main.cpp
)
target_compile_definitions(PrismVision PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(PrismVision PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(PrismVision PRIVATE ${OpenCV_LIBS} onnxruntime::onnxruntime user32 gdi32)
if(MSVC)
  target_compile_options(PrismVision PRIVATE /W4 /permissive- /EHsc)
endif()

install(TARGETS PrismVision RUNTIME DESTINATION .)

include(CTest)
if(BUILD_TESTING)
  add_executable(prism_tracker_tests tests/cpp/test_iou_tracker.cpp)
  target_include_directories(prism_tracker_tests PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(prism_tracker_tests PRIVATE ${OpenCV_LIBS})
  add_test(NAME prism_tracker_identity COMMAND prism_tracker_tests)
endif()
