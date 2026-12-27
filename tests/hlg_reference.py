"""Independent BT.2100-3 Tables 4/5 reference vectors for both projects.

No FFmpeg, PixVQA, NumPy or display code is used. Values are calculated
at 50 decimal digits with the published log-branch continuity relation.
Run with --write to regenerate the checked-in full-range 16-bit fixtures.
"""
from decimal import Decimal as D, ROUND_HALF_UP, localcontext
from pathlib import Path
import sys

FIXTURE = Path(__file__).with_name("fixtures") / "hlg_pq.tsv"


def gamma(peak):
    ratio = D(peak) / 1000
    if 400 <= peak <= 2000:
        return D("1.2") + D("0.42") * ratio.log10()
    return D("1.2") * D("1.111") ** (ratio.ln() / D(2).ln())


def scene(signal):
    if signal <= D("0.5"):
        return signal * signal / 3
    if signal == 1:
        return D(1)
    a = D("0.17883277")
    b = 1 - 4 * a
    c = D("0.5") - a * (4 * a).ln()
    return (((signal - c) / a).exp() + b) / 12


def display(rgb, peak, system_gamma):
    linear = tuple(scene(D(v) / 65535) for v in rgb)
    y = sum(x * k for x, k in zip(linear, (2627, 6780, 593))) / 10000
    if not y:
        return (D(0),) * 3
    # Compute display Y first and preserve the scene ratios.
    light = D(peak) * y ** system_gamma
    return tuple(light * v / y for v in linear)


def pq(nits):
    m1 = D(2610) / 16384
    m2 = D(2523) * 128 / 4096
    c1, c2, c3 = D(3424) / 4096, D(2413) * 32 / 4096, D(2392) * 32 / 4096
    norm = min(D(1), nits / 10000) ** m1
    code = ((c1 + c2 * norm) / (1 + c3 * norm)) ** m2
    return int((65535 * code).to_integral_value(rounding=ROUND_HALF_UP))


def vectors():
    with localcontext() as ctx:
        ctx.prec = 50
        yield "peak\tgamma\tr\tg\tb\tr_nits\tg_nits\tb_nits\tpq_r\tpq_g\tpq_b"
        for peak in (1, 100, 399, 400, 600, 1000, 2000, 2001, 4000, 10000):
            g = gamma(peak)
            for rgb in [(0, 0, 0), (1, 1, 1), (32767,)*3, (32768,)*3, (49151,)*3,
                        (65535,)*3, (65535, 0, 0), (0, 65535, 0), (0, 0, 65535),
                        (8192, 32768, 61440), (65535, 49151, 32767), (62000, 25, 1000)]:
                nits = display(rgb, peak, g)
                fields = [peak, f"{g:.16f}", *rgb, *(f"{v:.16f}" for v in nits), *map(pq, nits)]
                yield "\t".join(map(str, fields))


if __name__ == "__main__":
    for peak, target in ((1000, "203.152146"), (600, "137.948918")):
        actual = D(peak) * scene(D("0.75")) ** gamma(peak)
        if abs(actual - D(target)) > D("0.000001"):
            raise SystemExit(f"Unexpected HLG white {actual} for {peak}")
    expected = "\n".join(vectors()) + "\n"
    if sys.argv[1:] == ["--write"]:
        FIXTURE.write_bytes(expected.encode("ascii"))
    if expected != FIXTURE.read_text(encoding="ascii"):
        raise SystemExit("HLG fixture differs from the independent reference")
    print("PASS 120 HLG display-light and PQ reference vectors")
