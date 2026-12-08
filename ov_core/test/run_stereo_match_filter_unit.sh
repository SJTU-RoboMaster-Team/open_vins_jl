#!/bin/bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
unit_bin="$(mktemp /tmp/ov-stereo-match-test.XXXXXX)"
trap 'rm -f "$unit_bin"' EXIT
"${CXX:-g++}" -std=c++14 -Wall -Wextra -Werror -I"$here/../src" "$here/test_stereo_match_filter.cpp" -o "$unit_bin"
"$unit_bin"
