import os
import sys

# Exact Shikaku solver (Python 3.13, stdlib only).
#
# Each puzzle: a grid of clues; partition it into axis-aligned
# rectangles so every rectangle holds exactly one clue and the
# rectangle's area equals the clue's number. Output: H lines of W
# characters, one distinct label per rectangle.
#
# Method (following the reference's shape, which is known fast
# enough): enumerate every candidate rectangle for every clue
# (area == clue, inside the grid, containing no other clue), then
# depth-first search choosing the uncovered clue with the fewest
# still-clear candidates, pruning when some uncovered cell is
# covered by no remaining candidate, and stopping at the first
# full cover.

sys.setrecursionlimit(10000)

# 90 printable, non-whitespace label characters (puzzles have <= 85
# rectangles). The checker only needs one distinct character per
# rectangle within a puzzle.
LABELS = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    "!@#$%^&*()-_=+[]{};:,.<>?/~`"
    "\\|"
)


def _candidate_rectangles(h, w, clue_r, clue_c, area, clue_ps):
    """All rectangles of `area` containing the clue cell and no
    other clue. clue_ps is a 2D prefix sum of clue positions.
    Returns a list of (r1, c1, r2, c2, bitmask)."""
    rects = []
    for height in range(1, area + 1):
        if area % height:
            continue
        width = area // height
        if width > w:
            continue
        # Top edge can be at most clue_r and at least
        # clue_r - height + 1; same for the left edge.
        r1_lo = max(0, clue_r - height + 1)
        r1_hi = min(clue_r, h - height)
        c1_lo = max(0, clue_c - width + 1)
        c1_hi = min(clue_c, w - width)
        for r1 in range(r1_lo, r1_hi + 1):
            r2 = r1 + height - 1
            for c1 in range(c1_lo, c1_hi + 1):
                c2 = c1 + width - 1
                cnt = (
                    clue_ps[r2 + 1][c2 + 1]
                    - clue_ps[r1][c2 + 1]
                    - clue_ps[r2 + 1][c1]
                    + clue_ps[r1][c1]
                )
                if cnt != 1:
                    continue
                row_bits = ((1 << (c2 - c1 + 1)) - 1) << c1
                mask = 0
                for r in range(r1, r2 + 1):
                    mask |= row_bits << (r * w)
                rects.append((r1, c1, r2, c2, mask))
    return rects


def _solve_puzzle(h, w, clues):
    """clues: list of (r, c, area). Returns a list of H label rows
    (strings), or None if unsolvable (should not happen for the
    generated puzzles, each of which comes from a real partition)."""
    clue_ps = [[0] * (w + 1) for _ in range(h + 1)]
    for r, c, _area in clues:
        clue_ps[r + 1][c + 1] = 1
    for r in range(h):
        row_sum = 0
        for c in range(w):
            row_sum += clue_ps[r + 1][c + 1]
            clue_ps[r + 1][c + 1] = clue_ps[r][c + 1] + row_sum

    n = len(clues)
    cand = [
        _candidate_rectangles(h, w, r, c, area, clue_ps)
        for r, c, area in clues
    ]
    if any(not cands for cands in cand):
        return None
    full = (1 << (h * w)) - 1
    placed = [None] * n  # clue index -> chosen (r1, c1, r2, c2)

    def search(covered, remaining):
        if remaining == 0:
            return covered == full
        # Pick the uncovered clue with the fewest viable candidates;
        # accumulate the union of all viable candidates for the
        # coverage prune.
        best = -1
        best_viable = None
        best_len = 1 << 30
        union = 0
        for idx in range(n):
            if placed[idx] is not None:
                continue
            viable = []
            for rect in cand[idx]:
                if rect[4] & covered == 0:
                    viable.append(rect)
                    union |= rect[4]
            if not viable:
                return False
            if len(viable) < best_len:
                best = idx
                best_viable = viable
                best_len = len(viable)
                if best_len == 1:
                    break
        if best_len != 1 and union | covered != full:
            return False
        for rect in best_viable:
            placed[best] = rect
            if search(covered | rect[4], remaining - 1):
                return True
            placed[best] = None
        return False

    if not search(0, n):
        return None
    grid = [["?"] * w for _ in range(h)]
    for idx, rect in enumerate(placed):
        label = LABELS[idx % len(LABELS)]
        r1, c1, r2, c2, _mask = rect
        for r in range(r1, r2 + 1):
            row = grid[r]
            for c in range(c1, c2 + 1):
                row[c] = label
    return ["".join(row) for row in grid]


def _or_masks(rects):
    out = 0
    for rect in rects:
        out |= rect[4]
    return out


def _parse_and_solve(data):
    tokens = data.split()
    pos = 0
    t = int(tokens[pos])
    pos += 1
    out_lines = []
    for _ in range(t):
        h = int(tokens[pos])
        w = int(tokens[pos + 1])
        pos += 2
        clues = []
        for r in range(h):
            for c in range(w):
                tok = tokens[pos]
                pos += 1
                if tok != ".":
                    clues.append((r, c, int(tok)))
        solved = _solve_puzzle(h, w, clues)
        if solved is None:
            # Fallback (should not happen): label each clue cell with
            # its own letter and fill the rest with '?' so the shape
            # is at least right; the checker will reject it.
            grid = [["?"] * w for _ in range(h)]
            for i, (r, c, _a) in enumerate(clues):
                grid[r][c] = LABELS[i % len(LABELS)]
            solved = ["".join(row) for row in grid]
        out_lines.extend(solved)
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
    if len(names) != 1:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "r") as fh:
        data = fh.read()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write(_parse_and_solve(data))


if __name__ == "__main__":
    main()
