# Tiny Face Landmarks

A 68-point face landmark detector in **4070 bytes of Python, weights included**. It needs only NumPy. There is no neural net and no gradient descent.

There are also 1 KB and 16 KB versions. All three were written by a coding agent (Claude Opus 5.6), following the idea in Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/).

![Error against total size](error_vs_size.svg)

## Results

Error on the official 300-W test set, as a percentage of the distance between the pupils. Lower is better.

| Method | Code + weights | Common (554) | Challenging (135) | Full (689) | Time per image |
| --- | ---: | ---: | ---: | ---: | ---: |
| [`face1k.py`](face1k.py) | 1,021 B | 8.96% | 18.37% | 10.80% | 13 ms |
| [`face4k.py`](face4k.py) | **4,070 B** | **5.93%** | **12.69%** | **7.26%** | 53 ms |
| [`face16k.py`](face16k.py) | 15,076 B | 5.22% | 11.06% | 6.36% | 103 ms |
| SDM (2013) | 10.1 MB | 5.57% | 15.40% | 7.50% | |
| PFLD 0.25X (2019) | 2.1 MB | 3.38% | 6.83% | 4.02% | |

- The three files were frozen before the test set was opened, and the test set was run once.
- SDM and PFLD numbers, including model sizes, come from the [PFLD paper](https://arxiv.org/pdf/1902.10859). I use the dlib face boxes shipped with the dataset, which may differ from the boxes in that paper, so the comparison is approximate.
- Time is for one CPU thread.

## Try it on your webcam

Download [`demo.html`](demo.html) and open it in Chrome. All three versions run in the browser, and no video is uploaded. If the browser blocks the camera, serve the folder locally:

~~~sh
python3 -m http.server
# then open http://localhost:8000/demo.html
~~~

## Use it in Python

`f(X)` takes a 192 × 192 grayscale crop, with the face box centred and half as wide as the crop. It returns 68 complex numbers, where real is x and imaginary is y. The points follow the usual 300-W order.

~~~python
import cv2, numpy as np
from face4k import f

img = cv2.imread("photo.jpg", 0)
x, y, w, h = 100, 80, 200, 200                 # a face box from any detector

k = 192 / (w + h)                              # scale the box to 96 pixels
M = np.float32([[k, 0, 96 - k * (x + w / 2)], [0, k, 96 - k * (y + h / 2)]])
z = f(cv2.warpAffine(img, M, (192, 192)))

points = np.stack([(z.real - M[0, 2]) / k, (z.imag - M[1, 2]) / k], 1)   # back to photo pixels
~~~

## How it works

1. Start from an average face and correct it four times (three in the 1 KB version, five in the 16 KB one).
2. Each round straightens the face, measures edge strength in 8 directions, and reads those values at the current 68 points.
3. A table of small integers turns the readings into the next move. The tables are solved directly with least squares, then rounded one number at a time to save bytes.
4. Left-right symmetry halves the stored weights, and arithmetic coding packs them into one string.

[`face4k_readable.py`](face4k_readable.py) is the same program with comments and longer names. It gives the same output as `face4k.py`.

The small files look garbled in an editor because the weights are stored as raw Latin-1 characters. Do not re-save them as UTF-8. The 1 KB version also compresses its own source.

## Limits

- It does not find faces. You need a face box first.
- Large head turns, strong expressions and occlusion are still hard, as the Challenging column shows.
- The weights were fitted on [300-W](https://ibug.doc.ic.ac.uk/resources/300-W/), which is for research use only. Please do not use them commercially. The dataset is not included here.
