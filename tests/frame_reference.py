"""Independent, small-frame numerical oracles for the RGB48 worker tests."""
import math


def yuv444(rgb, hdr):
    kr, kb = (0.2627, 0.0593) if hdr else (0.2126, 0.0722)
    r, g, b = [v / 65535 for v in rgb]
    y = kr * r + (1 - kr - kb) * g + kb * b

    def chroma(v):
        return 32768 + int(math.copysign(math.floor(28672 * abs(v) + 0.5), v))

    return math.floor(4096.5 + 56064 * y), chroma((b - y) / (1 - kb)), chroma((r - y) / (1 - kr))


def pu(nits):
    a = min(10000, max(0.005, nits)) ** 0.9062562627
    ratio = (0.353487901 + 0.3734658629 * a) / (1 + 8.277049286e-5 * a)
    return max(0, 596.3148142 * (ratio ** 0.09150303166 - 0.9099517204))


def pq_light(code):
    p = (code / 65535) ** (32 / 2523)
    return 10000 * (max(0, 4096 * p - 3424) / (32 * (2413 - 2392 * p))) ** (16384 / 2610)


def pu_luma(rgb):
    return pu(sum(c * k for c, k in zip(rgb, (2627, 6780, 593))) / 10000)


def psnr(a, b, peak):
    sq = [(x - y) ** 2 for left, right in zip(a, b) for x, y in zip(left, right)]
    mse = math.fsum(sq) / len(sq)
    return 10 * math.log10(peak ** 2 / mse) if mse else math.inf


def similarity(a, b, w, h, peak):
    # Direct 2D Gaussian windows. Use centered moments to avoid cancellation.
    weights = [math.exp(-(x*x + y*y) / 4.5) for y in range(-5, 6) for x in range(-5, 6)]
    total = sum(weights)
    kernel = [x / total for x in weights]
    c1, c2 = (peak * 0.01)**2, (peak * 0.03)**2

    def mean(samples):
        return math.fsum(x * k for x, k in zip(samples, kernel))

    def pool(image):
        return [sum(image[y*w+x] for y in (y0, y0+1) for x in (x0, x0+1)
                    if 0 <= y < h and 0 <= x < w) / 4
                for y0 in range(-(h % 2), h, 2) for x0 in range(-(w % 2), w, 2)]

    product = 1
    for level, weight in enumerate((0.0448, 0.2856, 0.3001, 0.2363, 0.1333)):
        values, cs_values = [], []
        for y in range(h - 10):
            for x in range(w - 10):
                indices = [(y+j)*w+x+i for j in range(11) for i in range(11)]
                mx, my = mean(a[i] for i in indices), mean(b[i] for i in indices)
                cov = mean((a[i] - mx) * (b[i] - my) for i in indices)
                var = mean((a[i] - mx)**2 + (b[i] - my)**2 for i in indices)
                cs = (2 * cov + c2) / (var + c2)
                cs_values.append(cs)
                values.append(cs * (2 * mx * my + c1) / (mx*mx + my*my + c1))
        ssim = math.fsum(values) / len(values)
        if level == 0:
            single = ssim
        if level == 4 or min(w, h) <= 20:
            return single, product * max(0, ssim)**weight
        product *= max(0, math.fsum(cs_values) / len(cs_values))**weight
        a, b = pool(a), pool(b)
        w, h = (w + 1) // 2, (h + 1) // 2
