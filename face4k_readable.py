# Readable version of face4k.py: same algorithm and weights, with comments, longer names and base64 weights (so it is larger).
# landmarks(X): X is a 192x192 grayscale crop with the face box centred and half as wide as the crop.
# Returns 68 complex numbers: real is x, imaginary is y.
import base64
import numpy as np

WEIGHTS = base64.b64decode("""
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
""")

# ---- 1. Unpack: read the weight bytes as one huge integer and decode small integers from it (adaptive arithmetic coding) ----
number, span = 0, 1
for byte in WEIGHTS:
    number = number * 242 + byte - 14
    span *= 242
counts = {}                                   # how often 0 and 1 have been seen in each context


def read_bit(*key):
    global number, span
    c = counts.setdefault(key, [1, 1])
    cut = span * c[1] // (c[0] + c[1])
    bit = number < cut
    c[bit] += 2
    if bit:
        span = cut
    else:
        number -= cut
        span -= cut
    return bit


def read_int(key):                            # magnitude first (a run of ones), then the sign
    v = 0
    while read_bit(key, min(v, 9)):
        v += 1
    return -v if v and read_bit() else v


# ---- 2. Face shapes: a mean face and 20 ways it can change. Half a face is stored; symmetry gives the rest ----
MIRROR, total = [], 0                         # MIRROR[l]: the point that l becomes in a mirrored face
for l in range(68):
    total += read_int(99)
    MIRROR.append(total - l)

shapes = []
for k in range(17):
    pos, half = 0, np.zeros(68, complex)
    for l in range(68):
        if l <= MIRROR[l]:
            pos += read_int(k) + 1j * read_int(k)
            half[l] = pos
    full = half - (-1) ** k * np.conj(half[MIRROR])
    shapes.append(full / np.sqrt(np.vdot(full, full)))
MEAN = shapes[0]
MODES = np.array(shapes[1:] + [MEAN, 1j * MEAN, MEAN**0 / 8, MEAN**0 / 8j])   # last four: scale, rotation, x shift, y shift

# ---- 3. One weight table per round: 20 shape changes x 293 inputs ----
TABLES = 0.0097 * np.reshape([read_int(k) for k in range(21, 101) for _ in range(293)], (4, 20, 293))

freq = np.fft.fftfreq(128)
GRID = freq + 1j * freq[:, None]              # both the 128x128 sampling grid and the frequency grid


def blur(image, amount, extra=1):             # Gaussian blur; extra=GRID also takes the gradient (edges)
    return np.fft.ifft2(np.fft.fft2(image) * extra * np.exp(-amount * abs(GRID) ** 2))


def pixel(q, size):                           # complex position -> pixel index
    return np.int_(q.imag) % size, np.int_(q.real) % size


def move(X, z, table, amount):                # look at the image once and decide how far to move the 68 points
    centre = z.mean()
    pose = np.vdot(MEAN, z - centre)          # current size and tilt of the face
    u = (z - centre) / pose                   # the 68 points, straightened
    edge = blur(X[pixel(centre + pose * 0.534 * GRID, 192)], 2, GRID)
    strength = abs(edge) + 0.284
    edge /= (strength * blur(strength, 1000)) ** 0.5          # cancel lighting
    inputs = []
    for j in range(4):                        # edges in 4 directions; the mirrored view adds the other 4
        one = (edge * 1j ** (j / 2 + 0.25)).real.clip(0)
        inputs.append(blur(one, amount)[pixel(u * 240, 128)])
    inputs = np.append(inputs, [*(MODES @ np.conj(u - MEAN)).real * 2.5, 0.0556])
    return pose * (table @ inputs @ MODES)


# ---- 4. Main loop: start from the mean face at 3 sizes, correct each 4 times, average the results ----
def landmarks(X):
    result = 0
    for size in 263, 278, 293:
        z = 95.9 + 103j + size * MEAN
        amount = 1360                         # blur shrinks every round: rough position first, detail later
        for table in TABLES:
            amount /= 2.24
            here = move(X, z, table, amount)
            flipped = move(X[:, ::-1], 192 - np.conj(z[MIRROR]), table, amount)
            z = z + here - np.conj(flipped[MIRROR])
        result += z / 3
    return result
