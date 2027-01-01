#include "openigtl_server.hpp"

#include <stdexcept>
#include <string_view>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("OpenIGTLink wire invariant");
}
std::uint64_t integer(const std::uint8_t* data, int count) {
    std::uint64_t result = 0;
    while (count--) result = (result << 8) | *data++;
    return result;
}
} // namespace

void test_av26_crc() {
    std::array<std::uint8_t, 9> input{'1','2','3','4','5','6','7','8','9'};
    check(rt::OpenIgtlServer::crc64({}) == 0);
    check(rt::OpenIgtlServer::crc64(input) == 0x6C40DF5F0B497347ULL);
    input[8] ^= 1;
    check(rt::OpenIgtlServer::crc64(input) != 0x6C40DF5F0B497347ULL);
}

void test_av26_wire() {
    const std::uint8_t pixels[]{1, 2, 3, 0, 7, 8, 9, 0};
    const rt::IgtlPoint point{42, true, {2, -3, 4}, 1};
    const rt::IgtlFrame frame{0x12345678, 0x1122334455667788ULL, 1, 2, 4, pixels, .25f,
                              {1,0,0,0,1,0,0,0,1,2,3,4}, {&point, 1}};
    auto packets = rt::OpenIgtlServer::encode(frame);
    const std::string_view types[]{"IMAGE", "TRANSFORM", "POINT"};
    const std::size_t lengths[]{78, 48, 136};
    std::size_t i = 0;
    for (auto& packet : packets) {
        auto* p = packet.data();
        check(packet.size() == 58 + 12 + lengths[i] + 2);
        check(integer(p, 2) == 2 && std::string_view(reinterpret_cast<char*>(p + 2)) == types[i++]);
        check(integer(p + 34, 8) == frame.timestamp && integer(p + 42, 8) == packet.size() - 58);
        check(integer(p + 58, 8) == 0x000c000200000000ULL && integer(p + 66, 4) == frame.id);
        const auto body = std::span(packet).subspan(58);
        check(integer(p + 50, 8) == rt::OpenIgtlServer::crc64(body));
        packet.back() ^= 1;
        check(integer(p + 50, 8) != rt::OpenIgtlServer::crc64(body));
    }
    check(integer(packets[0].data() + 142, 6) == 0x030201090807ULL);
    check(integer(packets[1].data() + 106, 4) == 0x40000000);
    check(integer(packets[2].data() + 174, 4) == 0xc0400000);
}

void test_av26_lifecycle() {
    rt::OpenIgtlServer server;
    server.start(0);
    check(!server.stats().port);
    server.start(-1);
    const int port = static_cast<int>(server.stats().port);
    check(port > 0 && port <= 65535);
    server.publish({});
    check(!server.stats().frames);
    server.close();
    server.start(port);
    check(server.stats().port == static_cast<unsigned>(port));
    server.close();
    check(!server.stats().port && !server.stats().clients);
}
