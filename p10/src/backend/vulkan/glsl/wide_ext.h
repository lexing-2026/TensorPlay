/*
 * A count wider than a word has no register to hold it and no texel format to
 * name, so every step below keeps the value as a pair of 32-bit words, low one
 * first, and hands the carry between them by hand.  Nothing here asks a shader
 * for 64-bit arithmetic, which a phone driver is not obliged to provide.
 *
 * The words are read as unsigned: two's complement addition, subtraction and
 * the low half of a product come out the same whichever sign the payload
 * carries, and the sign is only ever the caller's interpretation.
 */

// Sum of a pair.  A low word that wraps backwards has handed one to the high
// word; a total past every word lands where the counts it added would land.
uvec2 wide_add(const uvec2 x, const uvec2 y) {
  const uint low = x.x + y.x;
  const uint high = x.y + y.y + (low < x.x ? 1u : 0u);
  return uvec2(low, high);
}

// Difference of a pair, borrowing the other way: a low word that goes below
// nothing has taken one from the high word.
uvec2 wide_sub(const uvec2 x, const uvec2 y) {
  const uint low = x.x - y.x;
  const uint high = x.y - y.y - (x.x < y.x ? 1u : 0u);
  return uvec2(low, high);
}

// Product of two single-word factors as a pair.  Each of the four 16-bit
// partial products fits a word exactly, and they are combined 16 bits at a
// time, so no step of the walk ever needs more than a word.
uvec2 wide_mul_words(const uint x, const uint y) {
  const uint xl = x & 0xFFFFu;
  const uint xh = x >> 16u;
  const uint yl = y & 0xFFFFu;
  const uint yh = y >> 16u;
  const uint w0 = xl * yl;
  const uint w1 = xl * yh;
  const uint w2 = xh * yl;
  const uint w3 = xh * yh;
  // The two middle terms share the bits 16..31; carrying them by hand keeps
  // their sum inside a word, which the widest case proves it can be.
  const uint k1 = (w0 >> 16u) + (w2 & 0xFFFFu) + w1;
  const uint k2 = (k1 >> 16u) + (w2 >> 16u) + w3;
  return uvec2((w0 & 0xFFFFu) | (k1 << 16u), k2);
}

// Product of two pairs, keeping the low 64 bits.  The two cross terms are each
// weighted by 2^32, so only their low halves reach the answer, and anything
// weighted by 2^64 or beyond leaves it entirely.
uvec2 wide_mul(const uvec2 x, const uvec2 y) {
  const uvec2 base = wide_mul_words(x.x, y.x);
  const uint cross = x.x * y.y + x.y * y.x;
  return uvec2(base.x, base.y + cross);
}

// Two's complement negation: every bit turns, then one count comes back.
uvec2 wide_neg(const uvec2 x) {
  return wide_add(~x, uvec2(1u, 0u));
}

// Magnitude of a pair: a negative count answers with its negation, and the
// high word alone carries the sign.
uvec2 wide_abs(const uvec2 x) {
  return (x.y >> 31u) == 0u ? x : wide_neg(x);
}

// Order between two counts, decided word against word: the high word carries
// the sign and settles it on its own, and the low word only breaks a tie
// between them - where it counts without a sign, because the sign has already
// been settled above it.
bool wide_less(const uvec2 x, const uvec2 y) {
  return int(x.y) < int(y.y) || (x.y == y.y && x.x < y.x);
}

bool wide_less_equal(const uvec2 x, const uvec2 y) {
  return !wide_less(y, x);
}

bool wide_greater(const uvec2 x, const uvec2 y) {
  return wide_less(y, x);
}

bool wide_greater_equal(const uvec2 x, const uvec2 y) {
  return !wide_less(x, y);
}

bool wide_equal(const uvec2 x, const uvec2 y) {
  return x.x == y.x && x.y == y.y;
}

bool wide_not_equal(const uvec2 x, const uvec2 y) {
  return !wide_equal(x, y);
}

// Greater of two counts.
uvec2 wide_max(const uvec2 x, const uvec2 y) {
  return wide_less(x, y) ? y : x;
}

// Lesser of two counts, the same walk turned around.
uvec2 wide_min(const uvec2 x, const uvec2 y) {
  return wide_greater(x, y) ? y : x;
}

// One, none or a taken-away one as a count: a pair is zero only when both of
// its words are, and the sign again lives in the high word.
uvec2 wide_sign(const uvec2 x) {
  if (x.x == 0u && x.y == 0u) {
    return uvec2(0u, 0u);
  }
  return (x.y >> 31u) == 0u
      ? uvec2(1u, 0u)
      : uvec2(0xFFFFFFFFu, 0xFFFFFFFFu);
}

// Order between two magnitudes, decided word against word from the high end.
bool wide_less_unsigned(const uvec2 x, const uvec2 y) {
  return x.y < y.y || (x.y == y.y && x.x < y.x);
}

// Both answers of a division of magnitudes, since one walk produces them
// together: the remainder collects the dividend one bit at a time, and takes
// the divisor away whenever it fits, which sets the quotient's matching bit.
// A zero divisor leaves the dividend in the remainder and every quotient bit
// set, which is the all-ones answer a word division gives.
void wide_udivmod(
    const uvec2 n,
    const uvec2 d,
    out uvec2 q,
    out uvec2 r) {
  q = uvec2(0u, 0u);
  r = uvec2(0u, 0u);
  for (int i = 63; i >= 0; --i) {
    const uint bit =
        i >= 32 ? ((n.y >> uint(i - 32)) & 1u) : ((n.x >> uint(i)) & 1u);
    r = uvec2((r.x << 1u) | bit, (r.y << 1u) | (r.x >> 31u));
    if (!wide_less_unsigned(r, d)) {
      r = wide_sub(r, d);
      q = i >= 32 ? uvec2(q.x, q.y | (1u << uint(i - 32)))
                  : uvec2(q.x | (1u << uint(i)), q.y);
    }
  }
}

uvec2 wide_udiv(const uvec2 n, const uvec2 d) {
  uvec2 q;
  uvec2 r;
  wide_udivmod(n, d, q, r);
  return q;
}

uvec2 wide_umod(const uvec2 n, const uvec2 d) {
  uvec2 q;
  uvec2 r;
  wide_udivmod(n, d, q, r);
  return r;
}

// Quotient of two counts rounded toward zero: the magnitudes divide and the
// sign of the answer is the sign either operand carries.
uvec2 wide_trunc_div(const uvec2 x, const uvec2 y) {
  const uvec2 q = wide_udiv(wide_abs(x), wide_abs(y));
  return ((x.y ^ y.y) >> 31u) != 0u ? wide_neg(q) : q;
}

// Quotient rounded toward the lower neighbour: a truncated quotient sits one
// above the floor exactly when the remainder keeps the dividend's sign, which
// disagrees with the divisor's.
uvec2 wide_floor_div(const uvec2 x, const uvec2 y) {
  uvec2 q = wide_trunc_div(x, y);
  const uvec2 r = wide_sub(x, wide_mul(q, y));
  if ((r.x != 0u || r.y != 0u) && ((r.y ^ y.y) >> 31u) != 0u) {
    q = wide_sub(q, uvec2(1u, 0u));
  }
  return q;
}

// What a division leaves over, with the divisor's sign: a negative dividend
// against a positive divisor answers a count below the divisor's magnitude,
// and the pair's signs decide which side of zero the answer sits on.
uvec2 wide_remainder(const uvec2 x, const uvec2 y) {
  const uvec2 r = wide_umod(wide_abs(x), wide_abs(y));
  const bool x_negative = (x.y >> 31u) != 0u;
  const bool y_negative = (y.y >> 31u) != 0u;
  if (x_negative != y_negative && (r.x != 0u || r.y != 0u)) {
    const uvec2 lifted = wide_sub(wide_abs(y), r);
    return y_negative ? wide_neg(lifted) : lifted;
  }
  return y_negative ? wide_neg(r) : r;
}

// What a division leaves over, with the dividend's sign: the magnitude of the
// answer is the magnitude's remainder, and the sign follows the dividend.
uvec2 wide_fmod(const uvec2 x, const uvec2 y) {
  const uvec2 r = wide_umod(wide_abs(x), wide_abs(y));
  return (x.y >> 31u) != 0u ? wide_neg(r) : r;
}
