"""Return a sparse proposal mask (0 unchanged, 1 neuropil)."""


def suggest_gaps(probability, labels, width, height):
    if len(probability) != width * height or len(labels) != len(probability):
        raise ValueError("Tile dimensions do not match")
    # Human foreground can close a contour. Human background vetoes a fill.
    inside = [label == 1 or (label == 0 and p >= 128)
              for p, label in zip(probability, labels)]
    seen = bytearray(len(inside))
    draft = bytearray(len(inside))
    for seed, foreground in enumerate(inside):
        if foreground or seen[seed]:
            continue
        group = [seed]
        seen[seed] = 1
        enclosed = True
        ambiguous = False
        for i in group:
            x, y = i % width, i // width
            if x in (0, width - 1) or y in (0, height - 1) or labels[i] == 2:
                enclosed = False
            ambiguous |= probability[i] >= 90
            for nx, ny in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                j = ny * width + nx
                if 0 <= nx < width and 0 <= ny < height and not seen[j] and not inside[j]:
                    seen[j] = 1
                    group.append(j)
        if enclosed and ambiguous and len(group) <= 64:
            for i in group:
                draft[i] = 1
    return bytes(draft)
