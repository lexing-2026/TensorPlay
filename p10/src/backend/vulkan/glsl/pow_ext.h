/*
 * `pow` leaves several questions unanswered here.  A base of nothing has no
 * answer for a zero exponent, although it still names one, and none for a
 * negative exponent, which names a magnitude no finite word holds.  A base of
 * one has no answer for an exponent past every word either, although nothing
 * multiplied by itself ever leaves one, and neither does its negative, which
 * turns back on itself every other time.  Every other case is the hardware
 * power, so a caller wraps the expression it already has instead of restating
 * it.
 *
 * A texel carries four lanes and each decides on its own.  The selects below
 * weigh no branch against another, so the not-a-number a corner leaves behind
 * cannot spread into a lane that asked for nothing.
 */

// The two masks of a corner as lanes of 0.0 or 1.0 -- a base of nothing, and an
// exponent below nothing.  Their product names where both hold at once.
vec4 zero_base_corner(const vec4 base, const vec4 exponent) {
  return step(abs(base), vec4(0.0)) * (vec4(1.0) - step(vec4(0.0), exponent));
}

// Float corners.  Inverting the power of the opposite exponent is how the
// magnitude past every finite value reads: a nothing base drives it there.
vec4 pow_guard(const vec4 base, const vec4 exponent, const vec4 value) {
  const vec4 past_reach = 1.0 / pow(base, -exponent);
  const vec4 lowered =
      mix(value, past_reach, notEqual(zero_base_corner(base, exponent),
                                      vec4(0.0)));
  const vec4 raised = mix(lowered, vec4(1.0), equal(exponent, vec4(0.0)));
  const vec4 pair = mix(raised, vec4(1.0), equal(abs(base), vec4(1.0)));
  // An exponent that leaves nothing of itself to divide one by is past every
  // word, and only the bases that are their own reciprocals settle there.
  return mix(raised, pair, equal(vec4(1.0) / abs(exponent), vec4(0.0)));
}

// The linear writer covers one exponent per element, so the corners are plain
// scalar decisions and a select needs no mask.
float pow_guard(const float base, const float exponent, const float value) {
  if (exponent == 0.0 || base == 1.0) {
    return 1.0;
  }
  if (base == -1.0 && 1.0 / abs(exponent) == 0.0) {
    return 1.0;
  }
  return (base == 0.0 && exponent < 0.0) ? 1.0 / pow(base, -exponent) : value;
}

/*
 * A count raised to a count, taken the way a word multiplies: the exponent is
 * spent one bit at a time, squaring the base along the way, so a whole power
 * lands on the number it names rather than on the single-precision estimate of
 * it -- an estimate is already half a count away from the truth by the time the
 * exponent reaches the top of a word.  Past the top the product wraps.  An
 * exponent of nothing spends nothing, which is how nothing raised to nothing
 * still names one.
 *
 * A fraction of a count keeps a word only where the base is its own reciprocal:
 * the one word is itself, the negative one turns with whether the exponent is
 * odd or even, and anything wider has nothing to give back.
 */
int pow_count(const int base, const int exponent) {
  if (exponent < 0) {
    if (base == 1) {
      return 1;
    }
    if (base == -1) {
      return mod(exponent, 2) != 0 ? -1 : 1;
    }
    return 0;
  }
  int result = 1;
  int value = base;
  int remaining = exponent;
  while (remaining != 0) {
    if ((remaining & 1) != 0) {
      result *= value;
    }
    value *= value;
    remaining >>= 1;
  }
  return result;
}

// One count power per lane of the texel.
ivec4 pow_count(const ivec4 base, const ivec4 exponent) {
  return ivec4(pow_count(base.x, exponent.x),
               pow_count(base.y, exponent.y),
               pow_count(base.z, exponent.z),
               pow_count(base.w, exponent.w));
}

/*
 * The length of the pair (x, y) without squaring either side past the range of
 * a word: the larger magnitude is factored out, so the answer is that magnitude
 * times the root of one plus the squared ratio.  A lane with an endless side is
 * endless -- even when the other side is not a number, since no finite length
 * describes it.  Two zeroes give zero, and a pair with a not-a-number side and
 * no endless side stays not a number.
 */
float tp_hypot(const float x, const float y) {
  const float ax = abs(x);
  const float ay = abs(y);
  if (isinf(ax) || isinf(ay)) {
    return isinf(ax) ? ax : ay;
  }
  if (isnan(ax) || isnan(ay)) {
    return x + y;
  }
  const float big = max(ax, ay);
  if (big == 0.0f) {
    return 0.0f;
  }
  const float ratio = min(ax, ay) / big;
  return big * sqrt(1.0f + ratio * ratio);
}

vec4 tp_hypot(const vec4 x, const vec4 y) {
  return vec4(tp_hypot(x.x, y.x),
              tp_hypot(x.y, y.y),
              tp_hypot(x.z, y.z),
              tp_hypot(x.w, y.w));
}

/*
 * The magnitude of x carrying the sign bit of y.  The sign is a word of its
 * own, so it is taken from the bits rather than from an arithmetic comparison:
 * a y of nothing still has a sign, and a y that is not a number has one too.
 */
float tp_copysign(const float x, const float y) {
  return intBitsToFloat((floatBitsToInt(x) & 0x7fffffff) |
                        (floatBitsToInt(y) & int(0x80000000u)));
}

vec4 tp_copysign(const vec4 x, const vec4 y) {
  return intBitsToFloat((floatBitsToInt(x) & ivec4(0x7fffffff)) |
                        (floatBitsToInt(y) & ivec4(int(0x80000000u))));
}
