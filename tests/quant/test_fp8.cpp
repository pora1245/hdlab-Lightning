#include "check.hpp"
#include "quant/fp8/fp8.hpp"
#include <array>
#include <cmath>
#include <vector>

using namespace hdlab;
using namespace hdlab::quant;

static void conversion() {
    CHECK(from_e4m3fn(1) == 0x1p-9f && from_e4m3fn(126) == 448);
    CHECK(to_e4m3fn(-0.f) == 0 && to_e4m3fn(-0x1p-10f) == 0);
    CHECK(to_e4m3fn(1e20f) == 126 && to_e4m3fn(-500.f) == 254);
    CHECK(std::isnan(from_e4m3fn(127)) && std::isnan(from_e4m3fn(255)));
    for (int i = 0; i <= 126; ++i) {
        const float x = std::ldexp(float(i % 8 + (i >= 8 ? 8 : 0)), std::max(i/8,1) - 10);
        CHECK(from_e4m3fn(i) == x && to_e4m3fn(x) == i);
        CHECK(to_e4m3fn(-x) == (i ? i + 128 : 0));
        if (i == 126) continue;
        const auto tie = (x + from_e4m3fn(i+1))/2;
        CHECK(to_e4m3fn(tie) == i + i%2);
        CHECK(to_e4m3fn(std::nextafter(tie, 0.f)) == i);
        CHECK(to_e4m3fn(std::nextafter(tie, INFINITY)) == i+1);
    }
    CHECK(from_fp16(1) == 0x1p-24f && from_fp16(0x8001) == -0x1p-24f);
    CHECK(to_bf16(as_float(0x3f808000)) == 0x3f80);
    CHECK(to_bf16(as_float(0x3f818000)) == 0x3f82);
    CHECK(std::isnan(from_bf16(to_bf16(NAN))));
}

static void scales() {
    uint16_t h = 0;
    CHECK(fp16_scale(0,h) && h == 0x3c00);
    CHECK(fp16_scale(1e-35f,h) && h == 0x400);
    CHECK(!fp16_scale(3e7f,h) && !fp16_scale(INFINITY,h));
    for (int i = 0x400; i <= 0x7bff; ++i) {
        const float x = from_fp16(i)*448.f;
        CHECK(fp16_scale(x,h) && h == i);
        if (i < 0x7bff) CHECK(fp16_scale(std::nextafter(x,INFINITY),h) && h == i+1);
    }
    uint8_t e = 0;
    CHECK(ue8m0_scale(0,e) && e == 127);
    CHECK(!ue8m0_scale(0x1p-149f,e) && !ue8m0_scale(NAN,e));
    CHECK(std::isnan(from_ue8m0(255)));
    for (int i = 0; i < 247; ++i) {
        const auto x = 448 * std::ldexp(1.f,i-127);
        CHECK(ue8m0_scale(x,e) && e == i);
        CHECK(ue8m0_scale(std::nextafter(x,INFINITY),e) && e == i+1);
    }
    std::array<float,129> x{}, read{};
    std::array<uint8_t,135> buf{};
    x[0] = 448;
    x[1] = 0x1p-9f;
    x[2] = -0x1p-10f;
    x[128] = -448.01f;
    CHECK(QsaFp8::pack(x,buf));
    CHECK(buf[0] == 126 && buf[1] == 1 && buf[2] == 0);
    for (int i = 64; i < 128; ++i) CHECK(buf[i] == 0);
    CHECK(load16(buf.data()+129) == 0x3c00 && load16(buf.data()+131) == 0x3c00);
    CHECK(load16(buf.data()+133) == 0x3c01);
    CHECK(QsaFp8::unpack(buf,read) && read[1] == x[1]);
    buf[2] = 127;
    CHECK(!QsaFp8::unpack(buf,read));
    x[4] = NAN;
    CHECK(!QsaFp8::pack(x,buf));
}

static void split(MlaFp8Split layout, unsigned size) {
    std::array<float,512> x{}, result{};
    std::vector<uint8_t> buf(size,255);
    CHECK(layout.vector_bytes() == size);
    const auto n = layout.nope_dim;
    for (unsigned i = 0; i < n; ++i) x[i] = i < 64 ? 0 : (i%2 ? 448.1f : -0.5f);
    for (unsigned i = n; i < 512; ++i) x[i] = from_bf16(0xc100+i);
    CHECK(pack_mla(layout,x,buf));
    if (n) {
        CHECK(buf[n] == 127);
        for (unsigned i = 1; i < ceil_div(n,64); ++i) CHECK(buf[n+i] == 128);
        for (unsigned i = ceil_div(n,64); i < 8; ++i) CHECK(!buf[n+i]);
    }
    CHECK(unpack_mla(layout,buf,result));
    for (unsigned i = n; i < 512; ++i) {
        CHECK(result[i] == x[i]);
        CHECK(load16(buf.data()+size-2*(512-i)) == 0xc100+i);
    }
    if (n == 448) {
        buf[n+7] = 1;
        CHECK(!unpack_mla(layout,buf,result));
    }
    x[511] = INFINITY;
    CHECK(!pack_mla(layout,x,buf));
}

int main() {
    conversion();
    scales();
    split({512,0},520);
    split({448,64},584);
    split({447,65},585);
    split({0,512},1024);
    CHECK((!MlaFp8Split{448,63}.valid()));
    std::cout << "FP8 and BF16 passed conversion, ties, scales, QSA and MLA\n";
}
