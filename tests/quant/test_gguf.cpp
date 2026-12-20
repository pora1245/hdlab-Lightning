#include "check.hpp"
#include "quant/gguf/gguf_codecs.hpp"
#include "quant/gguf/gguf_loader.hpp"
#include <array>
#include <vector>

using namespace hdlab::gguf;

static void blocks() {
    std::array<uint8_t,18> iq{0,0x3c};
    std::array<float,32> out{};
    for (int i = 0; i < 16; ++i) iq[2+i] = i + 16*(15-i);
    CHECK(decode_row(Type::IQ4_NL,iq,out));
    constexpr int values[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for (int i = 0; i < 16; ++i) CHECK(out[i] == values[i] && out[31-i] == values[i]);
    std::array<uint8_t,34> q8{0,0x38,128,255,127,42};
    CHECK(decode_row(Type::Q8_0,q8,out) && out[0] == -64 && out[1] == -0.5f && out[2] == 63.5f);
    CHECK(!decode_row(Type::Q8_0,iq,out));
    CHECK(!decode_row(Type(99),iq,out));
    std::array<uint8_t,144> q4{0,0x38,0,0x34};
    std::array<float,256> y{};
    for (int i = 0; i < 4; ++i) {
        q4[4+i] = (i << 6) | (i+1);
        q4[8+i] = ((3-i) << 6) | 15;
        q4[12+i] = 0x65;
        for (int j = 0; j < 32; ++j) q4[16+32*i+j] = 0x72;
    }
    CHECK(decode_row(Type::Q4_K,q4,y));
    for (int i = 0; i < 256; ++i) {
        const int g = i/32;
        const auto sc = g < 4 ? g+1 : (g-4)*16+5;
        const auto mn = g < 4 ? 15 : (7-g)*16+6;
        CHECK(y[i] == 0.5f*sc*(g%2 ? 7 : 2)-0.25f*mn);
    }
}

#if HDLAB_ENABLE_QUANT_GGUF
static void header() {
    std::vector<uint8_t> buf;
    auto add = [&](uint64_t x, int n=8) {
        for (int i = 0; i < n; ++i) buf.push_back(x >> (8*i));
    };
    auto str = [&](std::string_view v) { add(v.size()); for (char c : v) buf.push_back(c); };
    add(0x46554747,4); add(3,4); add(1); add(2);
    str("general.alignment"); add(4,4); add(64,4);
    str("array"); add(9,4); add(8,4); add(2); str("a"); str("b");
    str("weight"); add(2,4); add(32); add(2); add(8,4); add(0);
    buf.resize((buf.size()+63)/64*64+68);
    auto h = read_v3(buf);
    CHECK(h.alignment == 64 && h.tensors.at("weight").data.size() == 68);
    buf[4] = 2;
    rejects([&]{ read_v3(buf); });
    buf[4] = 3;
    buf.pop_back();
    rejects([&]{ read_v3(buf); });
}
#endif

int main() {
    blocks();
#if HDLAB_ENABLE_QUANT_GGUF
    header();
    std::cout << "GGUF v3 reader and row codecs passed\n";
#else
    std::cout << "Standalone GGUF row codecs passed\n";
#endif
}
