// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

namespace mixed {
constexpr unsigned local=192, topk=6, layers=40;
using Codes=std::array<std::array<unsigned,2>,local>;
inline Codes read(std::istream& input) {
    Codes table{};
    for (auto& pair:table) for (auto& c:pair)
        if (!(input>>c) || c>8) throw std::runtime_error("bad expert code");
    return table;
}
// A separate stress layer pools genuine (gate,down) pairs across
// depths. The 40 measured layers retain their original EP ordering.
using Tables=std::array<std::array<Codes,2>,layers+1>;
inline Tables load(std::istream& input) {
    Tables t{};
    for (unsigned l=0;l<layers;++l) for (auto& rank:t[l]) rank=read(input);
    for (unsigned r=0;r<2;++r) {
        unsigned masks[2]{};
        for (unsigned e=0;e<local;++e) {
            const unsigned i=e*layers+r;
            const auto pair=t[i/local][r][i%local];
            t[layers][r][e]=pair;
            for (unsigned p=0;p<2;++p) masks[p]|=1u<<pair[p];
        }
        if (masks[0]!=511 || masks[1]!=511) throw std::runtime_error("incomplete stress layer");
    }
    return t;
}
inline std::vector<int> routes(unsigned m,bool skew) {
    std::mt19937 gen(244);
    std::vector<double> zipf(local);
    for (unsigned i=0;i<local;++i) zipf[i]=1./std::pow(i+1,1.2);
    std::discrete_distribution<int> pick(zipf.begin(),zipf.end());
    std::vector<int> ids(m*topk);
    for (unsigned r=0;r<m;++r) {
        auto begin=ids.begin()+r*topk;
        for (unsigned j=0;j<3;++j) {
            int e=(r*3+j)%local;
            if (skew) do e=pick(gen); while (std::find(begin,begin+j,e)!=begin+j);
            begin[j]=e;
            begin[j+3]=local+e;
        }
    }
    return ids;
}
} // namespace mixed
