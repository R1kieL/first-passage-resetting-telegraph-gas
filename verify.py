"""Stationary rightmost particle in a first-passage resetting telegraph gas.

Exact finite-population quadratures, an independent continuous-time regenerative
simulation, and the figures in the manuscript. Time and length are dimensionless.
"""

import argparse
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
from scipy import integrate, special

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
_z, _w = special.roots_legendre(56)
NODES, WEIGHTS = (_z + 1) / 2, _w / 2


class HitLaw(NamedTuple):
    plus: float
    minus: float
    plus_tail: float
    minus_tail: float


def i2_scaled(z):
    """The recurrence avoids the large-argument cutoff of the AMOS routine."""
    result = np.empty_like(z)
    small = z < 8
    result[small] = special.ive(2, z[small])
    result[~small] = special.i0e(z[~small]) - 2 * special.i1e(z[~small]) / z[~small]
    return result


@lru_cache(maxsize=8192)
def hit_law(distance, time):
    """CDFs and survival probabilities for starts toward and away from a wall."""
    if distance < 0 or time < 0:
        raise ValueError("Distance and time must be nonnegative")
    if time < distance:
        return HitLaw(0., 0., 1., 1.)
    if distance == 0:
        tail = special.i0e(time) + special.i1e(time)
        return HitLaw(1., 1-tail, 0., tail)
    atom = math.exp(-distance)
    if time == distance:
        return HitLaw(atom, 0., 1-atom, 1.)
    if time > 4 * (1+distance)**2:
        # Integrate the positive density from time to infinity, using s=time/u^2.
        s = time / NODES**2
        ratio = distance / s
        z = s * np.sqrt((1-ratio) * (1+ratio))
        jacobian = 2 * time / NODES**3
        measure = WEIGHTS * jacobian * np.exp(-distance * ratio / (1 + z/s))
        i1_over_z = special.i1e(z) / z
        plus_tail = np.dot(measure, distance * i1_over_z)
        minus_tail = np.dot(measure, i1_over_z + distance * i2_scaled(z) / (s+distance))
        return HitLaw(1-plus_tail, 1-minus_tail, plus_tail, minus_tail)
    # For small hitting probabilities integrate from the ballistic atom forward.
    # s=d*cosh(h), z=d*sinh(h) avoids the endpoint square root.
    upper = 2 * np.arcsinh(np.sqrt((time-distance)/(2*distance)))
    h = upper * NODES
    z = distance * np.sinh(h)
    measure = upper * WEIGHTS * np.exp(-distance * np.exp(-h))
    i1 = special.i1e(z)
    plus = atom + np.dot(measure, distance * i1)
    minus = np.dot(measure, i1 + distance * np.tanh(h/2) * i2_scaled(z))
    return HitLaw(plus, minus, 1-plus, 1-minus)


def log_kernel(wall, position, time):
    """Log of the killed positional CDF for one symmetric particle (a.e. in time)."""
    near = hit_law(abs(position), time)
    image = hit_law(2*wall-position, time)
    if position >= 0:
        loss = (near.plus + image.minus) / 2
        if loss < 0.5:
            return math.log1p(-loss)
        kernel = (near.plus_tail + image.minus_tail) / 2
    elif near.plus <= 0.5:
        kernel = (near.plus - image.minus) / 2
    else:
        kernel = (image.minus_tail - near.plus_tail) / 2
    return math.log(kernel) if kernel > 0 else -math.inf


def travel_map(z):
    """Inverse of the advancing front in logarithmic units."""
    return z if z <= 1 else (1+z*z)/2


def residence_after_start(n, wall, position, offset=0.):
    """Integrate the N-particle killed CDF after t=abs(position), in log scale."""
    start = abs(position)
    image = 2*wall-position
    log_size = math.log(n/2)
    cuts = {start, image}
    for distance in (start, image):
        cuts.add(max(start, log_size * travel_map(distance / log_size)))
    if position >= 0:
        edge_density = math.exp(-start) * (start + int(position == wall)) / 4
        if n * edge_density > 1:
            cuts.add(start + 4 / (n * edge_density))

    def kernel(t):
        return math.exp(n * log_kernel(wall, position, t) - offset)

    cuts = sorted(cuts)
    finite = sum(integrate.quad(kernel, a, b, epsabs=2e-11, epsrel=3e-9)[0]
                 for a, b in zip(cuts, cuts[1:]) if b > a)
    last = cuts[-1]
    tail = integrate.quad(lambda u: 2*last * kernel(last/u**2) / u**3,
                          0, 1, epsabs=2e-11, epsrel=3e-9, limit=150)[0]
    return finite + tail


@lru_cache(maxsize=None)
def mean_cycle(n, wall):
    if n < 1 or wall <= 0:
        raise ValueError("Use a positive population and a positive wall distance")
    if n <= 2:
        return math.inf
    return wall + residence_after_start(n, wall, wall)


def stationary_cdf(n, wall, position):
    if n <= 2 or wall <= 0:
        raise ValueError("A stationary gas requires N >= 3 and a positive wall distance")
    if position >= wall:
        return 1.
    tail = residence_after_start(n, wall, position)
    return (max(0., position) + tail) / mean_cycle(n, wall)


def crossover_cdf(c, y):
    if y <= 0:
        return 0.
    if y >= 1:
        return 1.
    return travel_map(c*y) / travel_map(c)


def brownian_cdf(n, y):
    """Independent Brownian benchmark with unit wall and variance equal to time."""
    def occupation(cut):
        def integrand(u):
            root = (1-u)/math.sqrt(2*u)
            value = (special.erf(cut*root) + special.erf((2-cut)*root))/2
            return (1+u) * value**n / (1-u)**3
        return integrate.quad(integrand, 0, 1, epsabs=3e-12, epsrel=1e-10)[0]
    return occupation(y) / occupation(1.)


class Cycles(NamedTuple):
    duration: np.ndarray
    reward: np.ndarray
    ballistic: np.ndarray


def sample_cycles(n, wall, positions, repetitions, seed):
    """Accumulate exact times below each cut during independent complete cycles."""
    rng = np.random.default_rng(seed)
    cuts = np.asarray(positions)
    times = np.zeros(repetitions)
    reward = np.zeros((repetitions, len(cuts)))
    ballistic = np.zeros(repetitions, dtype=bool)
    for start in range(0, repetitions, 1024):
        live = np.arange(start, min(start + 1024, repetitions))
        x = np.zeros((len(live), n))
        sign = rng.integers(0, 2, x.shape) * 2 - 1
        straight_right = sign == 1
        while len(live):
            right = np.max(np.where(sign > 0, x, -np.inf), axis=1)
            left = np.max(np.where(sign < 0, x, -np.inf), axis=1)
            next_flip = rng.exponential(1/n, len(live))
            wall_time = np.maximum(0., wall-right)
            hit = wall_time <= next_flip
            dt = np.minimum(wall_time, next_flip)
            lower = np.maximum(0., left[:, None] - cuts)
            upper = np.minimum(dt[:, None], cuts - right[:, None])
            reward[live] += np.maximum(0., upper-lower)
            times[live] += dt
            ballistic[live[hit]] = np.any(straight_right[hit], axis=1)
            keep = ~hit
            live = live[keep]
            x = x[keep] + sign[keep] * dt[keep, None]
            sign = sign[keep]
            straight_right = straight_right[keep]
            rows = np.arange(len(live))
            switched = rng.integers(n, size=len(live))
            sign[rows, switched] *= -1
            straight_right[rows, switched] = False
    return Cycles(times, reward, ballistic)


def check_one_particle():
    # Transform of the CDF at s, including the ballistic mass.
    errors = []
    for distance in (0.3, 2., 5.):
        for s in (0.12, 0.8, 2.):
            k = np.sqrt(s*(s+2))
            plus = np.exp(-distance*k)
            minus = plus / (1+s+k)
            for sign, answer in ((0, plus), (1, minus)):
                value = integrate.quad(lambda t: s*np.exp(-s*t)*hit_law(distance,t)[sign],
                                       distance, np.inf, epsabs=2e-13, epsrel=3e-11)[0]
                errors.append(abs(value/answer-1))
    print(f"Hitting transforms: {len(errors)} checks, maximum relative error {max(errors):.2e}")
    assert max(errors) < 3e-9
    for distance in (0.5, 2., 7.):
        h = hit_law(distance, distance)
        assert h.plus == math.exp(-distance) and h.minus == 0
        t = 1e8
        result = hit_law(distance, t)
        asymptote = math.sqrt(2/math.pi) * (distance+0.5)
        assert abs(math.sqrt(t)*(result.plus_tail + result.minus_tail)/2 / asymptote - 1) < 1e-6
    assert math.isinf(mean_cycle(1, 2.)) and math.isinf(mean_cycle(2, 2.))


def check_asymptotics():
    wall = 2.
    q = math.exp(-wall)/2
    f = q*(1+wall)/2
    print("Fixed wall a=2: conditional mean delay divided by (1-q)/(N*f)")
    ratios = []
    for n in (32, 128, 512, 2048):
        delay = residence_after_start(n, wall, wall, n*math.log1p(-q))
        ratios.append(delay * n*f / (1-q))
        print(f"  {n:4}: {ratios[-1]:.7f}")
    assert abs(ratios[-1]-1) < 0.003 and abs(ratios[-1]-1) < abs(ratios[0]-1)
    print("Critical timing: P{L(T-a)>1} at a=L+b")
    for b in (-0.5, 0., 1.):
        limit = math.exp(-math.exp(-b)*special.i0(math.sqrt(2.)))
        values = []
        for n in (100, 10**6, 10**18, 10**60):
            level = math.log(n/2)
            wall = level+b
            values.append(math.exp(n*log_kernel(wall, wall, wall+1/level)))
        print(f"  b={b:4}: " + "  ".join(f"{x:.7f}" for x in values) + f"  limit {limit:.7f}")
        assert abs(values[-1]-limit) < abs(values[0]-limit)
    print("Stationary probability P(M <= a/2), a=c*L")
    for c in (0.6, 1., 2., 4.):
        limit = crossover_cdf(c, .5)
        values = [stationary_cdf(n, c*math.log(n/2), .5*c*math.log(n/2))
                  for n in (100, 10**6, 10**18, 10**48)]
        print(f"  c={c:3}: " + "  ".join(f"{x:.7f}" for x in values) + f"  limit {limit:.7f}")
        assert abs(values[-1]-limit) <= abs(values[0]-limit) + 2e-10
    print("Brownian-first limit at fixed N and fractional position")
    for n, y in ((3, -.2), (4, .5), (8, .5), (12, .8)):
        reference = brownian_cdf(n, y)
        values = [stationary_cdf(n, a, y*a) for a in (10., 100., 1000.)]
        print(f"  N={n:2}, y={y:4}: " + "  ".join(f"{x:.7f}" for x in values)
              + f"  Brownian {reference:.7f}")
        assert abs(values[-1]-reference) < abs(values[0]-reference)
        assert abs(values[-1]-reference) < 0.001
    a = 1.
    ratios = [residence_after_start(n, a, 0., -n*math.log(2))/(2*mean_cycle(n,a))
              for n in (16, 64, 256, 1024)]
    print("Origin probability divided by 2^(1-N), a=1: "
          + "  ".join(f"{x:.7f}" for x in ratios))
    assert 1 < ratios[-1] < 1.015 and ratios[-1] < ratios[0]


def check_simulation(n, wall, repetitions, seed):
    positions = wall * np.array([-.15, 0., .25, .5, .8, .95])
    sample = sample_cycles(n, wall, positions, repetitions, seed)
    mean = np.mean(sample.duration)
    expected = mean_cycle(n, wall)
    cycle_se = np.std(sample.duration, ddof=1) / math.sqrt(repetitions)
    atom = -math.expm1(n*math.log1p(-math.exp(-wall)/2))
    hit_se = math.sqrt(atom*(1-atom)/repetitions)
    print(f"N={n}, a={wall:g}, {repetitions} independent cycles")
    print(f"  mean duration: exact {expected:.7f}, sampled {mean:.7f}, SE {cycle_se:.7f}")
    print(f"  ballistic cycles: exact {atom:.7f}, sampled {np.mean(sample.ballistic):.7f}")
    assert abs(mean-expected) < 5*cycle_se
    assert abs(np.mean(sample.ballistic)-atom) < 5*hit_se
    probabilities = np.sum(sample.reward, axis=0)/np.sum(sample.duration)
    residuals = sample.reward - sample.duration[:, None]*probabilities
    standard_errors = np.std(residuals, axis=0, ddof=1)/(math.sqrt(repetitions)*mean)
    for x, observed, se in zip(positions, probabilities, standard_errors):
        target = stationary_cdf(n, wall, x)
        z = (observed-target)/se
        print(f"  x/a={x/wall:5.2f}  exact {target:.8f}  sampled {observed:.8f}  "
              f"SE {se:.7f}  z={z:+.2f}")
        assert abs(z) < 5
    return positions/wall, probabilities, standard_errors


def make_figure(sample):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.1), layout="constrained")
    ax = axes[0]
    palette = ("#ac4a2a", "#287b70", "#425f99")
    ys = np.linspace(-0.25, 1., 51)
    for n, color in zip((3, 8, 32), palette):
        ax.plot(ys, [stationary_cdf(n, 2., 2*y) for y in ys],
                color=color, lw=1.55, label=f"$N={n}$")
    ax.plot(ys, np.maximum(0, ys), "--", color="#232a32", lw=1.25, label="Uniform limit")
    x, probability, se = sample
    ax.errorbar(x, probability, 1.96*se, fmt="o", mfc="white", color=palette[1],
                ms=4, capsize=2, zorder=5, lw=1)
    ax.set(ylabel="Stationary cumulative probability",
           xlabel="Position / wall distance", xlim=(-0.25,1))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax = axes[1]
    ys = np.linspace(0, 1, 151)
    for c, color in zip((.6, 2, 4), palette):
        ax.plot(ys, [crossover_cdf(c, y) for y in ys], color=color, lw=1.65,
                label=rf"$c={c:g}$")
    ax.plot(ys, ys**2, "--", color="#232a32", lw=1.25, label="Brownian limit")
    y_finite = np.array([.15, .3, .45, .6, .75, .9])
    n = 10**12
    a = 2*math.log(n/2)
    ax.plot(y_finite, [stationary_cdf(n, a, a*y) for y in y_finite],
            "o", mfc="white", mec=palette[1], ms=4)
    ax.set(xlabel="Position / wall distance", xlim=(0,1))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    titles = ("(a)  Fixed wall, $a=2$", r"(b)  Wall at $a=c\log(N/2)$")
    for ax, title in zip(axes, titles):
        ax.set_ylim(0,1.02)
        ax.grid(axis="y", color="#dce1e3", lw=0.55)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    path = ROOT / "paper" / "figures" / "stationary_leader.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Rebuilt {path.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true", help="rebuild the manuscript figure")
    args = parser.parse_args()
    check_one_particle()
    check_asymptotics()
    points = check_simulation(8, 2., 100_000, 98231)
    check_simulation(12, 3., 60_000, 54083)
    if args.figure:
        make_figure(points)
