#include <mathurgy/core/binary.hpp>
#include <mathurgy/core/wide.hpp>
#include <algorithm>
#include <stdexcept>

namespace mathurgy {
namespace {
bool bit(const limbs128& x, int i) {
    return i >= 0 && i < 128 && ((x[static_cast<unsigned>(i)/16] >> (i%16)) & 1u);
}
int width(const limbs128& x) {
    for (int i = 127; i >= 0; --i)
        if (bit(x,i)) return i+1;
    return 0;
}
bool any_below(const limbs128& x, int n) {
    for (int i = 0; i < std::min(n,128); ++i)
        if (bit(x,i)) return true;
    return false;
}
std::uint64_t extract(const limbs128& x, int shift) {
    std::uint64_t out = 0;
    for (int i = 0; i < 64; ++i)
        if (bit(x,i+shift)) out |= std::uint64_t{1} << i;
    return out;
}
}

product multiply(format f, binary a, binary b) {
    const auto t = traits(f);
    const auto h = t.hidden_bit();
    const auto all = static_cast<std::uint16_t>(t.max_exponent_field());
    const auto valid = [&](binary x) { return x.exponent <= all && x.fraction < h; };
    if (!valid(a) || !valid(b)) throw std::invalid_argument("noncanonical binary encoding");
    const auto nan = [&](binary x) { return x.exponent == all && x.fraction != 0; };
    const auto snan = [&](binary x) { return nan(x) && !(x.fraction & (h >> 1)); };
    const auto inf = [&](binary x) { return x.exponent == all && x.fraction == 0; };
    const auto zero = [](binary x) { return x.exponent == 0 && x.fraction == 0; };
    const bool sign = a.sign != b.sign;
    if (nan(a) || nan(b))
        return {{false,all,h >> 1},{snan(a) || snan(b)}};
    if ((inf(a) && zero(b)) || (inf(b) && zero(a)))
        return {{false,all,h >> 1},{true}};
    if (inf(a) || inf(b)) return {{sign,all,0},{}};
    if (zero(a) || zero(b)) return {{sign,0,0},{}};

    const int emin = 1-t.bias();
    const int emax = t.bias();
    const auto significand = [&](binary x) { return x.fraction | (x.exponent ? h : 0); };
    const auto scale = [&](binary x) {
        return std::max(1,static_cast<int>(x.exponent))-t.bias()-(t.precision-1);
    };
    const auto exact = multiply_wide(significand(a),significand(b));
    const int scale_sum = scale(a)+scale(b);
    int exponent = std::max(emin,scale_sum+width(exact)-1);
    const int shift = exponent-(t.precision-1)-scale_sum;
    auto rounded = extract(exact,shift);
    const bool guard = bit(exact,shift-1);
    const bool sticky = any_below(exact,shift-1);
    const bool inexact = guard || sticky;
    if (guard && (sticky || (rounded & 1u))) {
        ++rounded;
        const bool carry = t.precision == 64 ? rounded == 0 : rounded == (h << 1);
        if (carry) {
            rounded = h;
            ++exponent;
        }
    }
    if (exponent > emax) return {{sign,all,0},{false,true,false,true}};
    if (rounded < h) return {{sign,0,rounded},{false,false,inexact,inexact}};
    return {{sign,static_cast<std::uint16_t>(exponent+t.bias()),rounded-h},
            {false,false,false,inexact}};
}
}
