MASK64 = 0xFFFFFFFFFFFFFFFF


class XorShift64Generator:
    """Implementation from <https://en.wikipedia.org/wiki/Xorshift#xorshift*>.

    We use this generator to ensure generated numbers are stable."""

    # default seed
    def __init__(self, seed: int = 0x9E3779B97F4A7C15):
        self.s: int = seed & MASK64

    def next_random(self) -> int:
        s: int = self.s
        s ^= (s >> 12) & MASK64
        s ^= (s << 25) & MASK64
        s ^= (s >> 27) & MASK64
        self.s = s
        return (s * 0x2545F4914F6CDD1D) & MASK64


# this default seed works well
def gen_random_numbers(n: int, seed: int = 0x9E3779B97F4A7C15):
    rng = XorShift64Generator(seed)
    return [rng.next_random() for _ in range(n)]


# Zobrist keys needed:
#     - 6x6x4 = 144 for the pieces
#     - 6x6x2 = 72 for the totems
# Total = 216
# other information (turn, remaining pieces count) is redundant with the above
_ZOBRIST_NUMBERS: list[int] = gen_random_numbers(216)
ZOBRIST_PIECES_KEYS: dict[str, tuple[list[int], list[int]]] = {
    "O": (_ZOBRIST_NUMBERS[0:36], _ZOBRIST_NUMBERS[36:72]),  # idx: 0 for pink, 1 for black
    "X": (_ZOBRIST_NUMBERS[72:108], _ZOBRIST_NUMBERS[108:144]),
}
ZOBRIST_TOTEM_KEYS: dict[str, list[int]] = {
    "O": _ZOBRIST_NUMBERS[144:180],
    "X": _ZOBRIST_NUMBERS[180:216],
}
