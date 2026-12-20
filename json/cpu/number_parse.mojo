# Number scanning and conversion for the JSON grammar.
#
# One tokenizer serves both readers. Stage 2 calls it while walking the
# structural index; the typed reader calls it while walking bytes. They
# used to disagree about what a number is, which is how a bare `-`
# parsed as 0 on one path and raised on the other.
#
# Grammar (RFC 8259 section 6), enforced exactly:
#
#   number = [ "-" ] int [ frac ] [ exp ]
#   int    = "0" / ( digit1-9 *DIGIT )
#   frac   = "." 1*DIGIT
#   exp    = ("e" / "E") [ "-" / "+" ] 1*DIGIT
#
# So `-`, `01`, `1.`, `.5`, `+1`, `1e`, `1e+`, `0.e1`, `1eE2` and
# `0e+-1` are all rejected, and the scanner stops at the first byte
# that cannot continue the production without consuming it -- `1+2`
# yields the number `1` and leaves `+` for the caller, which is what
# lets the caller report "expected ',' or ']'" rather than a number
# error.
#
# Conversion
# ----------
# Digits are accumulated as they are validated, in one pass. A 20-digit
# run is re-accumulated afterwards with a checked multiply, because 20
# digits may or may not fit `UInt64`. Anything longer is a float.
#
# Floats take Clinger's fast path when the significand and the
# exponent are both small enough that `Float64` arithmetic is exact --
# a significand under 2**53 and |exponent| within the exactly
# representable powers of ten. That covers the shapes documents
# actually carry: prices, coordinates, durations, anything with at
# most fifteen significant digits.
#
# Everything else goes to `strtod`, which is correctly rounded.
# Eisel-Lemire would be the faster answer and the stdlib exposes an
# implementation, but it disagrees with a correctly rounded parser by
# one unit in the last place on about one random double in a thousand
# -- `9.884471094837134e+17` reads back as `...133e+17` -- so a value
# written by this library would not always read back as itself. The
# differential test in `tests/test_number_parse.mojo` is what caught
# that and is what will catch it if the fast path is ever widened
# incorrectly.
#
# `strtod` reads the decimal point from the process locale, so the
# conversions call `strtod_l` with a C locale made once.
#
# `strtod` needs a NUL terminator, which a span does not have, so the
# token is copied into a stack buffer first. Only a token longer than
# that buffer allocates, and at that length the number is already
# carrying more digits than a `Float64` can hold.
#
# A value that overflows to infinity is an error rather than `inf`:
# `inf` is not JSON, so accepting it produces a document that cannot be
# serialized back.

from std.bit import count_leading_zeros
from std.collections.string._parsing_numbers.parsing_floats import (
    can_use_clinger_fast_path,
    clinger_fast_path,
)
from std.ffi import _Global, c_int, external_call
from std.memory import bitcast, unsafe_memcpy
from std.sys import CompilationTarget
from std.utils.numerics import isinf

from .pow5_table import POW5_MAX_EXP, POW5_MIN_EXP, pow5_128

comptime _STRTOD_BUFFER = 64
"""Stack bytes for the `strtod` copy; longer tokens allocate."""

# --- token kinds -----------------------------------------------------------

comptime NUM_INT: UInt8 = 0
"""Integer grammar, value fits `Int64`."""
comptime NUM_UINT: UInt8 = 1
"""Integer grammar, value exceeds `Int64.MAX` but fits `UInt64`."""
comptime NUM_FLOAT: UInt8 = 2
"""Has a fraction or exponent, or an integer too large for `UInt64`."""
comptime NUM_INVALID: UInt8 = 3
"""Not a number; `end` is the offset of the offending byte."""

# --- rejection reasons -----------------------------------------------------

comptime NUM_ERR_NONE: UInt8 = 0
comptime NUM_ERR_GRAMMAR: UInt8 = 1
"""A byte appeared where the grammar does not allow it."""
comptime NUM_ERR_LEADING_ZERO: UInt8 = 2
"""`01`, `-00`: a zero followed by another digit."""

comptime _MAX_EXP = 1000000
"""Exponents saturate here; past it the result is zero or an error anyway."""


@fieldwise_init
struct NumberToken(Copyable):
    """One scanned number: its kind, its value, and where it ended."""

    var kind: UInt8
    var err: UInt8
    var end: Int
    var int_value: Int64
    var uint_value: UInt64
    var float_value: Float64

    @staticmethod
    def invalid(reason: UInt8, at: Int) -> NumberToken:
        return NumberToken(NUM_INVALID, reason, at, 0, 0, 0.0)


@always_inline
def _is_digit(c: UInt8) -> Bool:
    return c >= UInt8(ord("0")) and c <= UInt8(ord("9"))


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


struct _CNumericLocale(Movable):
    """A `locale_t` whose `LC_NUMERIC` is "C", made once per process.

    `strtod` reads the decimal point from the process locale, which a host
    (Python, a GUI toolkit) may set to a comma: `1.5` would then read as
    `1`. The `_l` conversions take this locale instead.
    """

    var address: Int
    """The `locale_t`, or 0 when `newlocale` failed."""

    def __init__(out self, address: Int):
        self.address = address

    @staticmethod
    def make() -> Self:
        # LC_NUMERIC_MASK: 1 << 4 in Darwin's xlocale, 1 << LC_NUMERIC (1) in
        # glibc.
        comptime mask = (1 << 4) if CompilationTarget.is_macos() else (1 << 1)
        var name = String("C")
        _ = name.as_c_string_span()
        return Self(
            external_call["newlocale", Int](
                c_int(mask), name.unsafe_ptr(), Int(0)
            )
        )


comptime _C_NUMERIC_LOCALE = _Global[
    "json_c_numeric_locale", _CNumericLocale.make
]


def _c_numeric_locale() raises -> Int:
    var address = _C_NUMERIC_LOCALE.get_or_create_ptr()[].address
    if address == 0:
        raise Error("number conversion: no C numeric locale")
    return address


def _strto[
    dtype: DType
](bytes: Span[UInt8, _], start: Int, end: Int) raises -> Scalar[dtype]:
    """Correctly rounded conversion of an already-validated token, by
    `strtod_l` for `Float64` and `strtof_l` for `Float32`, in the C locale
    whatever the process locale is.

    The token is NUL-terminated in a stack buffer so the common case
    does not allocate.

    Raises:
        If the conversion stops short of the token's end, which would
        otherwise drop its tail silently.
    """
    comptime assert (
        dtype == DType.float64 or dtype == DType.float32
    ), "_strto converts to float64 or float32"
    comptime function = "strtod_l" if dtype == DType.float64 else "strtof_l"
    var locale = _c_numeric_locale()
    var n = end - start
    if n < _STRTOD_BUFFER:
        var buffer = Array[UInt8, _STRTOD_BUFFER](uninitialized=True)
        unsafe_memcpy(
            dest=buffer.unsafe_ptr(),
            src=bytes.unsafe_ptr().unsafe_offset(start),
            count=n,
        )
        buffer[n] = 0
        # Where the conversion stopped, as an address.
        var stop = 0
        var value = external_call[function, Scalar[dtype]](
            buffer.unsafe_ptr(), Pointer(to=stop), locale
        )
        if stop != Int(buffer.unsafe_ptr()) + n:
            raise Error("number conversion stopped short of the number")
        return value
    var text = String(unsafe_from_utf8=bytes[start:end])
    # `as_c_string_span` is what appends the nul terminator `strtod` needs.
    # Its `.ptr()` does not compile on Mojo 1.2 ("recursive reference to
    # declaration 'CStringSpan.ptr'"), so read the bytes through the string.
    _ = text.as_c_string_span()
    var stop = 0
    var value = external_call[function, Scalar[dtype]](
        text.unsafe_ptr(), Pointer(to=stop), locale
    )
    if stop != Int(text.unsafe_ptr()) + n:
        raise Error("number conversion stopped short of the number")
    return value


@always_inline
def _eisel_lemire(
    negative: Bool, significand: UInt64, exponent: Int64
) -> Tuple[Float64, Bool]:
    """Exact 0-ULP Eisel-Lemire conversion of `significand * 10**exponent`.

    Returns `(value, True)` when exact rounding is proven, or `(0.0, False)`
    for the rare ~0.1% ambiguous halfway/subnormal cases so the caller defers
    to `strtod`.
    """
    if significand == 0:
        return (-0.0 if negative else 0.0, True)
    var q = Int(exponent)
    if q < POW5_MIN_EXP or q > POW5_MAX_EXP:
        return (0.0, False)

    var lz = Int(count_leading_zeros(significand))
    var w = significand << UInt64(lz)
    var p5 = pow5_128(q)
    var hi = p5[0]
    var lo = p5[1]

    var prod = UInt128(w) * UInt128(hi)
    var u_hi = UInt64(prod >> 64)
    var u_lo = UInt64(prod & UInt128(UInt64.max))

    if (u_hi & 0x1FF) == 0x1FF:
        var prod2 = UInt128(w) * UInt128(lo)
        var add = UInt64(prod2 >> 64)
        var new_lo = u_lo + add
        if new_lo < u_lo:
            u_hi += 1
            if u_hi == 0:
                return (0.0, False)
        u_lo = new_lo
        if (u_hi & 0x1FF) == 0x1FF and u_lo == UInt64.max:
            return (0.0, False)

    var upper_bit = Int(u_hi >> 63)
    var shift = upper_bit + 9
    var mant = u_hi >> UInt64(shift)

    # Guard exact halfway ties so we never deviate by even 1 ULP.
    if (mant & 1) == 1 and (u_hi & ((UInt64(1) << UInt64(shift)) - 1)) == 0:
        return (0.0, False)

    var exp2 = ((q * 217706) >> 16) + 63 - lz + upper_bit + 1023
    if exp2 <= 0 or exp2 >= 2047:
        return (0.0, False)

    mant = (mant + 1) >> 1
    if mant >= (UInt64(1) << 53):
        mant >>= 1
        exp2 += 1
        if exp2 >= 2047:
            return (0.0, False)

    var sign_bit = UInt64(1) << 63 if negative else UInt64(0)
    var bits = (
        sign_bit | (UInt64(exp2) << 52) | (mant & ((UInt64(1) << 52) - 1))
    )
    return (bitcast[DType.float64](bits), True)


def _to_float(
    negative: Bool,
    significand: UInt64,
    exponent: Int64,
    truncated: Bool,
    bytes: Span[UInt8, _],
    start: Int,
    end: Int,
) raises -> Float64:
    """Combine a scanned (significand, power of ten) into a `Float64`."""
    var value: Float64
    if not truncated and can_use_clinger_fast_path(significand, exponent):
        value = clinger_fast_path(significand, exponent)
        if negative:
            value = -value
    elif not truncated:
        var el = _eisel_lemire(negative, significand, exponent)
        if el[1]:
            value = el[0]
        else:
            value = _strto[DType.float64](bytes, start, end)
    else:
        # `strtod` reads the sign off the token itself.
        value = _strto[DType.float64](bytes, start, end)
    if isinf(value):
        raise Error("number out of range")
    return value


def _checked_uint(
    bytes: Span[UInt8, _], start: Int, end: Int
) -> Tuple[UInt64, Bool]:
    """Re-accumulate a digit run, reporting whether it fits `UInt64`.

    Only the 20-digit case needs this: 19 digits always fit, 21 never
    do, and 20 sometimes do.
    """
    var acc: UInt64 = 0
    for i in range(start, end):
        var d = UInt64(bytes[i]) - UInt64(ord("0"))
        if acc > (UInt64.max - d) // 10:
            return (UInt64(0), False)
        acc = acc * 10 + d
    return (acc, True)


# ---------------------------------------------------------------------------
# The scanner
# ---------------------------------------------------------------------------


def scan_number(
    bytes: Span[UInt8, _], start: Int, limit: Int
) raises -> NumberToken:
    """Scan one JSON number from `start`, stopping at the first byte
    that cannot extend it.

    Args:
        bytes: The document.
        start: Offset of the first byte of the number.
        limit: One past the last byte the scanner may read.

    Returns:
        A token whose `kind` says how to read the value, or `NUM_INVALID`
        with `end` pointing at the byte that broke the grammar.

    Raises:
        If the magnitude overflows `Float64`.
    """
    var pos = start
    var negative = False
    if pos < limit and bytes[pos] == UInt8(ord("-")):
        negative = True
        pos += 1
    if pos >= limit:
        return NumberToken.invalid(NUM_ERR_GRAMMAR, pos)

    # Digits are accumulated as they are validated. Walking them twice
    # -- once for the grammar, once for the value -- was most of what
    # scanning a short number cost, and the second walk re-read bytes
    # the first had just touched.
    #
    # Leading zeros do not count toward significance, which is why the
    # counter only advances once the accumulator is non-zero.
    var significand: UInt64 = 0
    var digits = 0
    var truncated = False
    var exponent: Int64 = 0

    # --- int ---------------------------------------------------------------
    var int_start = pos
    var c = bytes[pos]
    if c == UInt8(ord("0")):
        pos += 1
        if pos < limit and _is_digit(bytes[pos]):
            return NumberToken.invalid(NUM_ERR_LEADING_ZERO, pos)
    elif _is_digit(c):
        while pos < limit:
            var d = bytes[pos]
            if not _is_digit(d):
                break
            if digits < 19:
                significand = significand * 10 + UInt64(d) - UInt64(ord("0"))
                if significand != 0:
                    digits += 1
            else:
                truncated = True
                exponent += 1
            pos += 1
    else:
        return NumberToken.invalid(NUM_ERR_GRAMMAR, pos)
    var int_end = pos

    # --- frac --------------------------------------------------------------
    var is_float = False
    if pos < limit and bytes[pos] == UInt8(ord(".")):
        is_float = True
        pos += 1
        if pos >= limit or not _is_digit(bytes[pos]):
            return NumberToken.invalid(NUM_ERR_GRAMMAR, pos)
        while pos < limit:
            var d = bytes[pos]
            if not _is_digit(d):
                break
            if digits < 19:
                significand = significand * 10 + UInt64(d) - UInt64(ord("0"))
                if significand != 0:
                    digits += 1
                exponent -= 1
            else:
                truncated = True
            pos += 1

    # --- exp ---------------------------------------------------------------
    if pos < limit and (
        bytes[pos] == UInt8(ord("e")) or bytes[pos] == UInt8(ord("E"))
    ):
        is_float = True
        pos += 1
        var exp_negative = False
        if pos < limit and (
            bytes[pos] == UInt8(ord("+")) or bytes[pos] == UInt8(ord("-"))
        ):
            exp_negative = bytes[pos] == UInt8(ord("-"))
            pos += 1
        if pos >= limit or not _is_digit(bytes[pos]):
            return NumberToken.invalid(NUM_ERR_GRAMMAR, pos)
        var acc: Int64 = 0
        while pos < limit and _is_digit(bytes[pos]):
            if acc < _MAX_EXP:
                acc = acc * 10 + Int64(Int(bytes[pos]) - ord("0"))
            pos += 1
        exponent += -acc if exp_negative else acc

    if is_float:
        var f = _to_float(
            negative, significand, exponent, truncated, bytes, start, pos
        )
        return NumberToken(NUM_FLOAT, NUM_ERR_NONE, pos, 0, 0, f)

    # --- integer -----------------------------------------------------------
    var run = int_end - int_start
    if run > 19:
        if run == 20:
            var checked = _checked_uint(bytes, int_start, int_end)
            if checked[1]:
                significand = checked[0]
                truncated = False
            else:
                truncated = True
        else:
            truncated = True

    if truncated:
        # Beyond `UInt64`. RFC 8259 leaves the range to the
        # implementation; the widely compatible answer is the nearest
        # `Float64`, which is what a JavaScript reader would produce.
        var f = _to_float(
            negative, significand, exponent, True, bytes, start, pos
        )
        return NumberToken(NUM_FLOAT, NUM_ERR_NONE, pos, 0, 0, f)

    if negative:
        if significand > UInt64(1) << 63:
            var f = _to_float(
                negative, significand, exponent, False, bytes, start, pos
            )
            return NumberToken(NUM_FLOAT, NUM_ERR_NONE, pos, 0, 0, f)
        if significand == UInt64(1) << 63:
            return NumberToken(NUM_INT, NUM_ERR_NONE, pos, Int64.min, 0, 0.0)
        return NumberToken(
            NUM_INT, NUM_ERR_NONE, pos, -Int64(significand), 0, 0.0
        )

    if significand > UInt64(Int64.max):
        return NumberToken(NUM_UINT, NUM_ERR_NONE, pos, 0, significand, 0.0)
    return NumberToken(NUM_INT, NUM_ERR_NONE, pos, Int64(significand), 0, 0.0)


# ---------------------------------------------------------------------------
# Typed wrappers
# ---------------------------------------------------------------------------


def parse_float_span[
    dtype: DType = DType.float64
](bytes: Span[UInt8, _], start: Int, limit: Int) raises -> Tuple[
    Scalar[dtype], Int
]:
    """Read one number as a float of `dtype`, rounded once from the
    decimal. Returns (value, end offset).

    A `Float32` or `Float16` is not the `Float64` cast down: that rounds
    twice, and `1.0000001788139343` would read as `0x3f800002` rather
    than `0x3f800001`. See `_narrow`.

    Raises:
        If the token is not a number, or its value overflows `dtype`.
    """
    comptime assert (
        dtype == DType.float64
        or dtype == DType.float32
        or dtype == DType.float16
    ), "parse_float_span reads float64, float32 or float16"
    var token = scan_number(bytes, start, limit)
    if token.kind == NUM_INVALID:
        raise Error("invalid number")
    var value: Float64
    if token.kind == NUM_FLOAT:
        value = token.float_value
    elif token.kind == NUM_UINT:
        value = Float64(token.uint_value)
    else:
        value = Float64(token.int_value)
        if token.int_value == 0 and bytes[start] == UInt8(ord("-")):
            # `-0` is an integer token, and Int64 has no negative zero.
            value = -0.0
    comptime if dtype == DType.float64:
        return (rebind[Scalar[dtype]](value), token.end)
    else:
        var narrow = _narrow[dtype](value, bytes, start, token.end)
        if isinf(narrow):
            raise Error("number out of range")
        return (narrow, token.end)


def _narrow[
    dtype: DType
](value: Float64, bytes: Span[UInt8, _], start: Int, end: Int) raises -> Scalar[
    dtype
]:
    """The token `bytes[start:end]`, whose correctly rounded `Float64` is
    `value`, rounded once to `dtype`.

    Casting `value` rounds a second time, which can pick the other
    neighbour only when `value` sits exactly on the midpoint between two
    `dtype` values, or below `dtype`'s smallest normal, where the
    midpoint's bit moves with the exponent. Those re-read the token.
    """
    comptime mantissa = 23 if dtype == DType.float32 else 10
    comptime min_normal_exponent = -126 if dtype == DType.float32 else -14
    comptime min_normal = UInt64(1023 + min_normal_exponent) << 52
    comptime half = UInt64(1) << UInt64(52 - mantissa - 1)
    comptime mask = (half << 1) - 1
    var bits = bitcast[DType.uint64](value)
    var magnitude = bits & ~(UInt64(1) << 63)
    var subnormal = magnitude != 0 and magnitude < min_normal
    if not subnormal and (bits & mask) != half:
        return value.cast[dtype]()
    var single = _strto[DType.float32](bytes, start, end)
    comptime if dtype == DType.float32:
        return rebind[Scalar[dtype]](single)
    else:
        return rebind[Scalar[dtype]](_half_of(single, bytes, start, end))


def _half_of(
    single: Float32, bytes: Span[UInt8, _], start: Int, end: Int
) -> Float16:
    """The token, whose correctly rounded `Float32` is `single`, rounded
    once to `Float16`.

    Rounding `single` again is exact unless `single` is itself a midpoint
    between two `Float16` values; then the token is compared with that
    midpoint exactly.
    """
    var nearest = single.cast[DType.float16]()
    var nearest_magnitude = _half_magnitude(nearest)
    var magnitude = abs(single)
    if nearest_magnitude == magnitude or magnitude > 65536:
        return nearest
    var nearest_bits = bitcast[DType.uint16](nearest) & 0x7FFF
    var other_bits = (
        nearest_bits + 1 if nearest_magnitude < magnitude else nearest_bits - 1
    )
    var other = bitcast[DType.float16](
        other_bits | (bitcast[DType.uint16](nearest) & 0x8000)
    )
    var midpoint = (nearest_magnitude + _half_magnitude(other)) / 2
    if magnitude != midpoint:
        return nearest
    var side = _compare_with(bytes, start, end, midpoint)
    if side == 0:
        # A tie, which the cast broke to even.
        return nearest
    var upper = side > 0
    if upper == (nearest_magnitude > midpoint):
        return nearest
    return other


def _half_magnitude(value: Float16) -> Float32:
    """`|value|` as a `Float32`, with infinity standing for 2^16, the value
    the next binade would start at: what rounding to infinity compares
    against."""
    if isinf(value):
        return Float32(65536.0)
    return abs(value.cast[DType.float32]())


def _compare_with(
    bytes: Span[UInt8, _], start: Int, end: Int, midpoint: Float32
) -> Int:
    """The sign of `|token| - midpoint`, computed exactly in decimal.

    `midpoint` lies between two `Float16` values, so it is `k * 2^e` with
    `k` under 2^12 and `e` in [-25, 5]: its exact decimal expansion fits a
    `UInt128` significand.
    """
    # The midpoint's exact decimal digits and its decimal exponent: the
    # value is 0.DIGITS * 10^point.
    var mid_bits = bitcast[DType.uint32](midpoint)
    var k = UInt128((mid_bits & 0x7FFFFF) | 0x800000)
    var e = Int((mid_bits >> 23) & 0xFF) - 127 - 23
    while (k & 1) == 0 and e < 0:
        k >>= 1
        e += 1
    var places = 0
    if e >= 0:
        k <<= UInt128(e)
    else:
        for _ in range(-e):
            k *= 5
        places = -e
    var mid_digits = String(k)
    var mid_point = mid_digits.byte_length() - places

    # The token's significant digits and decimal exponent, the same way.
    var digits = List[UInt8]()
    var point = 0
    var leading = True
    var i = start
    if bytes[i] == UInt8(ord("-")):
        i += 1
    var in_fraction = False
    while i < end:
        var c = bytes[i]
        if c == UInt8(ord(".")):
            in_fraction = True
        elif _is_digit(c):
            if leading and c == UInt8(ord("0")):
                if in_fraction:
                    point -= 1
            else:
                leading = False
                digits.append(c)
                if not in_fraction:
                    point += 1
        else:
            break
        i += 1
    if i < end:
        # The exponent, saturated: past it the comparison is decided.
        i += 1
        var negative = False
        if bytes[i] == UInt8(ord("-")) or bytes[i] == UInt8(ord("+")):
            negative = bytes[i] == UInt8(ord("-"))
            i += 1
        var exponent = 0
        while i < end:
            if exponent < _MAX_EXP:
                exponent = exponent * 10 + Int(bytes[i] - UInt8(ord("0")))
            i += 1
        point += -exponent if negative else exponent
    while len(digits) > 0 and digits[len(digits) - 1] == UInt8(ord("0")):
        _ = digits.pop()
    if len(digits) == 0:
        return -1
    if point != mid_point:
        return 1 if point > mid_point else -1
    var mid = mid_digits.as_bytes()
    var n = max(len(digits), len(mid))
    for j in range(n):
        var a = digits[j] if j < len(digits) else UInt8(ord("0"))
        var b = mid[j] if j < len(mid) else UInt8(ord("0"))
        if a != b:
            return 1 if a > b else -1
    return 0


def parse_int_checked[
    dtype: DType
](bytes: Span[UInt8, _], start: Int, limit: Int) raises -> Tuple[
    Scalar[dtype], Int
]:
    """Read one number as an integer of `dtype`, or raise.

    A fractional or exponent part is a type error, not a truncation:
    silently turning `1.5` into `1` loses data the caller asked to
    keep. A magnitude outside `dtype` is an error for the same reason.

    Parameters:
        dtype: The integer type to produce.

    Args:
        bytes: The document.
        start: Offset of the first byte of the number.
        limit: One past the last byte the scanner may read.

    Returns:
        The value and the offset one past the number.

    Raises:
        If the token is not an integer or does not fit `dtype`.
    """
    comptime assert (
        dtype.is_integral()
    ), "parse_int_checked needs an integer type"
    var token = scan_number(bytes, start, limit)
    if token.kind == NUM_INVALID:
        raise Error("invalid number")
    if token.kind == NUM_FLOAT:
        raise Error(
            "expected an integer, got a number with a fraction or exponent"
        )

    comptime if dtype.is_signed():
        var v: Int64
        if token.kind == NUM_UINT:
            raise Error("integer out of range for " + String(dtype))
        v = token.int_value
        if v < Int64(Scalar[dtype].min_finite) or v > Int64(
            Scalar[dtype].max_finite
        ):
            raise Error("integer out of range for " + String(dtype))
        return (Scalar[dtype](v), token.end)
    else:
        var u: UInt64
        if token.kind == NUM_UINT:
            u = token.uint_value
        else:
            if token.int_value < 0:
                raise Error("negative integer in an unsigned field")
            u = UInt64(token.int_value)
        if u > UInt64(Scalar[dtype].max_finite):
            raise Error("integer out of range for " + String(dtype))
        return (Scalar[dtype](u), token.end)
