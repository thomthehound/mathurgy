#include <mathurgy/core/fixed.hpp>
#include <mathurgy/core/wide.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>

namespace mathurgy {
namespace {
template<std::size_t N>
using limbs = std::array<std::uint16_t,N>;
using working = limbs<12>;

template<std::size_t N>
bool bit(const limbs<N>& x, int i) {
    return i >= 0 && i < static_cast<int>(16*N) &&
        ((x[static_cast<unsigned>(i)/16] >> (i%16)) & 1u);
}
template<std::size_t N>
int width(const limbs<N>& x) {
    for (int i = static_cast<int>(N)-1; i >= 0; --i)
        if (x[i]) return 16*i+std::bit_width(x[i]);
    return 0;
}
template<std::size_t N>
bool any_below(const limbs<N>& x, int n) {
    for (int i = 0; i < std::min(n,static_cast<int>(16*N)); ++i)
        if (bit(x,i)) return true;
    return false;
}
template<std::size_t N>
std::uint64_t extract(const limbs<N>& x, int shift) {
    std::uint64_t out = 0;
    for (int i = 0; i < 64; ++i)
        if (bit(x,i+shift)) out |= std::uint64_t{1} << i;
    return out;
}

struct semantics {
    format_traits t;
    std::uint64_t h;
    std::uint16_t all;
    explicit semantics(format f)
        : t(traits(f)), h(t.hidden_bit()), all(static_cast<std::uint16_t>(t.max_exponent_field())) {}
    void validate(binary x) const {
        if (x.exponent > all || x.fraction >= h)
            throw std::invalid_argument("noncanonical binary encoding");
    }
    bool nan(binary x) const { return x.exponent == all && x.fraction != 0; }
    bool snan(binary x) const { return nan(x) && !(x.fraction & (h >> 1)); }
    bool inf(binary x) const { return x.exponent == all && x.fraction == 0; }
    static bool zero(binary x) { return x.exponent == 0 && x.fraction == 0; }
    arithmetic_result quiet(bool invalid) const { return {{false,all,h >> 1},{invalid}}; }
    arithmetic_result infinity(bool sign) const { return {{sign,all,0},{}}; }
    std::uint64_t significand(binary x) const { return x.fraction | (x.exponent ? h : 0); }
    int scale(binary x) const {
        return std::max(1,static_cast<int>(x.exponent))-t.bias()-(t.precision-1);
    }
};

limbs128 unpack(const semantics& s, binary x) {
    const auto m = s.significand(x);
    limbs128 out{};
    for (unsigned i = 0; i < 4; ++i) out[i] = static_cast<std::uint16_t>(m >> (16*i));
    return out;
}

template<std::size_t N>
arithmetic_result round(const semantics& s, bool sign, const limbs<N>& exact, int scale) {
    const int n = width(exact);
    if (!n) return {{sign,0,0},{}};
    const int emin = 1-s.t.bias();
    int exponent = std::max(emin,scale+n-1);
    const int shift = exponent-(s.t.precision-1)-scale;
    auto rounded = extract(exact,shift);
    const bool guard = bit(exact,shift-1);
    const bool sticky = any_below(exact,shift-1);
    const bool inexact = guard || sticky;
    if (guard && (sticky || (rounded & 1u))) {
        ++rounded;
        const bool carry = s.t.precision == 64 ? rounded == 0 : rounded == (s.h << 1);
        if (carry) {
            rounded = s.h;
            ++exponent;
        }
    }
    if (exponent > s.t.bias()) return {{sign,s.all,0},{false,true,false,true}};
    if (rounded < s.h) return {{sign,0,rounded},{false,false,inexact,inexact}};
    return {{sign,static_cast<std::uint16_t>(exponent+s.t.bias()),rounded-s.h},
            {false,false,false,inexact}};
}

struct term {
    limbs128 magnitude;
    int scale;
    bool sign;
};

working align(const term& x, int scale) {
    working out{};
    const int shift = x.scale-scale;
    for (int i = 0; i < 192; ++i)
        if (bit(x.magnitude,i-shift))
            out[i/16] |= static_cast<std::uint16_t>(1u << (i%16));
    if (any_below(x.magnitude,-shift)) out[0] |= 1;
    return out;
}

int compare(const working& a, const working& b) {
    for (int i = 11; i >= 0; --i)
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    return 0;
}
working sum(const working& a, const working& b) {
    working out{};
    std::uint32_t carry = 0;
    for (unsigned i = 0; i < out.size(); ++i) {
        const std::uint32_t x = std::uint32_t(a[i])+b[i]+carry;
        out[i] = static_cast<std::uint16_t>(x);
        carry = x >> 16;
    }
    return out;
}
working difference(const working& a, const working& b) {
    working out{};
    std::uint32_t borrow = 0;
    for (unsigned i = 0; i < out.size(); ++i) {
        const std::uint32_t sub = std::uint32_t(b[i])+borrow;
        out[i] = static_cast<std::uint16_t>(std::uint32_t(a[i])-sub);
        borrow = std::uint32_t(a[i]) < sub;
    }
    return out;
}

arithmetic_result combine(const semantics& s, term a, term b) {
    const int wa = width(a.magnitude), wb = width(b.magnitude);
    if (!wa && !wb) return {{a.sign && b.sign,0,0},{}};
    if (!wa) return round(s,b.sign,b.magnitude,b.scale);
    if (!wb) return round(s,a.sign,a.magnitude,a.scale);
    // Reserve one carry bit. Both terms are exact in the cancellation region;
    // a discarded tail can only occur when the smaller term cannot cancel leading bits.
    const int scale = std::max(a.scale+wa,b.scale+wb)-191;
    const auto x = align(a,scale), y = align(b,scale);
    if (a.sign == b.sign) return round(s,a.sign,sum(x,y),scale);
    const int order = compare(x,y);
    if (!order) return {{false,0,0},{}};
    return order > 0 ? round(s,a.sign,difference(x,y),scale)
                     : round(s,b.sign,difference(y,x),scale);
}
}

arithmetic_result multiply(format f, binary a, binary b) {
    const semantics s(f);
    s.validate(a); s.validate(b);
    const bool sign = a.sign != b.sign;
    if (s.nan(a) || s.nan(b)) return s.quiet(s.snan(a) || s.snan(b));
    if ((s.inf(a) && s.zero(b)) || (s.inf(b) && s.zero(a))) return s.quiet(true);
    if (s.inf(a) || s.inf(b)) return s.infinity(sign);
    return round(s,sign,multiply_wide(s.significand(a),s.significand(b)),s.scale(a)+s.scale(b));
}

arithmetic_result add(format f, binary a, binary b) {
    const semantics s(f);
    s.validate(a); s.validate(b);
    if (s.nan(a) || s.nan(b)) return s.quiet(s.snan(a) || s.snan(b));
    if (s.inf(a) && s.inf(b) && a.sign != b.sign) return s.quiet(true);
    if (s.inf(a)) return s.infinity(a.sign);
    if (s.inf(b)) return s.infinity(b.sign);
    return combine(s,{unpack(s,a),s.scale(a),a.sign},{unpack(s,b),s.scale(b),b.sign});
}

arithmetic_result subtract(format f, binary a, binary b) {
    b.sign = !b.sign;
    return add(f,a,b);
}

arithmetic_result fma(format f, binary a, binary b, binary c) {
    const semantics s(f);
    s.validate(a); s.validate(b); s.validate(c);
    const bool sign = a.sign != b.sign;
    const bool invalid_product = (s.inf(a) && s.zero(b)) || (s.inf(b) && s.zero(a));
    if (s.nan(a) || s.nan(b) || s.nan(c))
        return s.quiet(invalid_product || s.snan(a) || s.snan(b) || s.snan(c));
    if (invalid_product) return s.quiet(true);
    if (s.inf(a) || s.inf(b)) {
        if (s.inf(c) && sign != c.sign) return s.quiet(true);
        return s.infinity(sign);
    }
    if (s.inf(c)) return s.infinity(c.sign);
    return combine(s,{multiply_wide(s.significand(a),s.significand(b)),s.scale(a)+s.scale(b),sign},
                     {unpack(s,c),s.scale(c),c.sign});
}

arithmetic_result convert(format to, fp16_dot_accumulator x) {
    const bool sign = (x.words.back() >> 31) != 0;
    limbs128 magnitude{};
    std::uint32_t carry = sign;
    for (unsigned i = 0; i < x.words.size(); ++i) {
        const auto word = x.words[i];
        const auto m = sign ? ~word + carry : word;
        carry = sign && carry && m == 0;
        magnitude[2*i] = static_cast<std::uint16_t>(m);
        magnitude[2*i+1] = static_cast<std::uint16_t>(m >> 16);
    }
    return round(semantics(to), sign, magnitude, fp16_dot_accumulator::exponent);
}

namespace {
template<format F>
arithmetic_result round_bands(format to, const banded_dot_accumulator<F>& x) {
    // Four additional limbs accommodate even arbitrary signed 64-bit
    // coefficients, including the final sign extension.
    limbs<banded_dot_accumulator<F>::band_count + 4> magnitude{};
    std::int64_t carry = 0;
    for (unsigned i = 0; i < magnitude.size(); ++i) {
        const auto coefficient = i < x.bands.size() ? x.bands[i] : std::int64_t{0};
        const auto low = (coefficient & 0xffff) + carry;
        magnitude[i] = static_cast<std::uint16_t>(low);
        carry = (coefficient >> 16) + (low >> 16);
    }
    const bool sign = (magnitude.back() & 0x8000u) != 0;
    if (sign) {
        std::uint32_t c = 1;
        for (auto& digit : magnitude) {
            const auto m = (0xffffu ^ digit) + c;
            digit = static_cast<std::uint16_t>(m);
            c = m >> 16;
        }
    }
    return round(semantics(to), sign, magnitude, banded_dot_accumulator<F>::exponent);
}
}

arithmetic_result convert(format to, const bf16_dot_accumulator& x) {
    return round_bands(to, x);
}
arithmetic_result convert(format to, const fp32_dot_accumulator& x) {
    return round_bands(to, x);
}

arithmetic_result convert(format from, format to, binary x) {
    const semantics src(from), dst(to);
    src.validate(x);
    if (src.nan(x)) return dst.quiet(src.snan(x));
    if (src.inf(x)) return dst.infinity(x.sign);
    return round(dst,x.sign,unpack(src,x),src.scale(x));
}
}
