#pragma once

#include "respan/span03/client.hpp"
#include "respan/span03/engine.hpp"
#include "respan/span03/error.hpp"
#include "respan/span03/version.hpp"
#include "respan/span03/vp9.hpp"
#include "respan/span03/vp9_source.hpp"

#include <string>

namespace respan::span03 {

inline std::string version() {
    return RESPAN_VERSION;
}

} // namespace respan::span03
