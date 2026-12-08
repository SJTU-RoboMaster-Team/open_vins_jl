#!/bin/bash
# Run inside the same ROS/OpenCV environment that built the isolated ov_core.
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
stereo_lib_dir="${OV_CORE_LIB_DIR:-$here/../../../../devel/lib}"
stereo_lib_dir="$(realpath "$stereo_lib_dir")"
integration_bin="$(mktemp /tmp/ov-stereo-image-test.XXXXXX)"
trap 'rm -f "$integration_bin"' EXIT
read -r -a opencv_cflags <<< "$(pkg-config --cflags opencv4)"
read -r -a opencv_libs <<< "$(pkg-config --libs opencv4)"
"${CXX:-g++}" -std=c++14 -O1 -I"$here/../src" -I/usr/include/eigen3 "${opencv_cflags[@]}" \
  "$here/test_stereo_match_filter_integration.cpp" -L"$stereo_lib_dir" -Wl,-rpath,"$stereo_lib_dir" \
  -lov_core_lib "${opencv_libs[@]}" -o "$integration_bin"
"$integration_bin"
