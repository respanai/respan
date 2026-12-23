#pragma once

#include <ixwebsocket/IXNetSystem.h>
#include <ixwebsocket/IXSocketTLSOptions.h>
#include <mutex>

namespace respan::span03::detail {

inline void ensure_net_system() {
    static std::once_flag flag;
    std::call_once(flag, []() { ix::initNetSystem(); });
}

inline ix::SocketTLSOptions default_tls_options() {
    ix::SocketTLSOptions tls;
    tls.caFile = "SYSTEM";
    return tls;
}

} // namespace respan::span03::detail
