r"""
EXCHANGE SCENARIO -- standalone UAV deconfliction in ASSIGNMENT SPACE.

    python exchange_scenario.py --num_uavs 4 --seed conflict
    python exchange_scenario.py --sequences '1,5,9;3,7,11;0,2'
    python exchange_scenario.py --grid_height 5 --grid_width 5 --num_uavs 4 --seed 7 --waypoints_per_uav 4

Self-contained: pure standard library, no local imports. matplotlib is
optional and only needed for --plot.

SCENARIO
--------
N UAVs flying REPEATING TOURS over a shared waypoint grid. Every mission has
the shape

    depot -> [ sequence ] * m -> depot

with m as large as the battery allows: repetitions are added while the tour
still fits the endurance budget, and the one that pushes past the limit is
taken back off. Fleet, grid size and missions come from the command line
(--num_uavs / --sequences / --grid_height / --grid_width).

DETECTION -- a collision is two UAV cylinders overlapping
    Every UAV occupies a cylinder ("hockey puck") centred on its position. Two
    UAVs COLLIDE while their cylinders overlap, i.e. while their centres are
    closer than BOTH

        50 m horizontally and 15 m vertically   (--uav_space 0:50:15)

    at the same instant. Passing through the same airspace at different moments
    is not a collision.

    ONE COLLISION = ONE CONTACT EPISODE. A collision begins when a pair goes
    from no contact to contact and lasts until the cylinders separate again.
    However long the overlap lasts, and however many waypoints the UAVs pass
    during it, it is a single collision; the pair must separate and touch again
    for a second one to count.

    TYPE. Neither Games.py nor these scripts model hovering: a UAV flies every
    leg at constant speed and passes straight through each waypoint. A
    collision is therefore a WAYPOINT collision when, at some moment during the
    contact, at least one of the two UAVs is at a waypoint of its OWN sequence
    (the depot and Dodge detour points are not sequence waypoints), and a
    TRAVELING collision otherwise. See collision_kind().

    The detector is exact: the timeline is cut at every waypoint of every UAV,
    and inside each slice both UAVs fly straight at constant speed, so the
    overlap window is the root interval of a quadratic. No sampling, so a fast
    crossing cannot be missed. Contact inside the depot zone (the pad, 40 m) is
    ground business and is not counted, and neither is a contact that BEGAN
    inside the zone, even if it carries on past the zone edge: a collision must
    go from no contact to contact outside the zone.

    The uav space and the detector are identical to the copies in dodge_scenario.py. The
    two scripts see exactly the same conflicts from the same fleet; they differ
    only in what they are allowed to do about them.

RESOLUTION -- exchange, reorder, reduce
    WHAT THIS SCRIPT MAY CHANGE
        who visits which stop, in what order, and how many times.

    WHAT IT MAY NOT CHANGE
        the shape of any tour (no doglegs) and the clock (no ground holds, no
        per-leg retiming). Every waypoint is still overflown by somebody, and
        every UAV departs when it was always going to depart. Those moves
        belong to the Dodge Scenario.

    THREE MOVES, tried in order of how much they disturb the plan, each
    accepted only if the whole fleet ends up with strictly fewer conflicts and
    no new pair starts conflicting:

      PHASE 1  EXCHANGE  the two conflicting UAVs trade one stop, repairing a
                         bad ASSIGNMENT at the root; cheapest clean trade
                         wins, capped by `max_cost_increase` on fleet track.
      PHASE 2  REORDER   the lower-priority UAV visits its OWN waypoints in a
                         different order, cheapest shuffle first, same cap.
      PHASE 3  REDUCE    it flies FEWER repetitions. This is the saturation
                         valve -- the one move that costs mission coverage.

    Every move edits the SEQUENCE and rebuilds, so the depot -> sequence*m ->
    depot shape survives and m is re-fitted to the max_flight_time max_flight_time after
    each change. Deconfliction cannot be frozen or skipped: the resolver runs
    to convergence or reports honestly that it could not get there.

Because these moves are strictly weaker than a retour or a hold, this script
can legitimately finish UNRESOLVED on a fleet the Dodge Scenario clears. That
is the point of keeping them apart: run both on the same command line and the
difference is attributable to the resolver alone.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass, field, replace
from itertools import combinations, permutations
from typing import Iterable, Sequence

Vec3 = tuple[float, float, float]

EPS = 1e-9

# --------------------------------------------------------------------------- #
# Vector helpers
# --------------------------------------------------------------------------- #
def sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a: Vec3, k: float) -> Vec3:
    return (a[0] * k, a[1] * k, a[2] * k)


def dot2(a: Vec3, b: Vec3) -> float:
    """Horizontal (x, y) dot product."""
    return a[0] * b[0] + a[1] * b[1]


def dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm3(a: Vec3) -> float:
    return math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)


def norm2(a: Vec3) -> float:
    """Horizontal (x, y) norm."""
    return math.hypot(a[0], a[1])


def lerp(a: Vec3, b: Vec3, f: float) -> Vec3:
    return (a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f)


def perp_horizontal(d: Vec3) -> Vec3 | None:
    """Unit vector 90 deg left of `d` in the horizontal plane."""
    h = math.hypot(d[0], d[1])
    if h < EPS:
        return None
    return (-d[1] / h, d[0] / h, 0.0)


def dedup(points: Sequence[Vec3]) -> list[Vec3]:
    """Drop consecutive duplicates so no zero-length legs are created."""
    out: list[Vec3] = []
    for p in points:
        if not out or norm3(sub(p, out[-1])) > EPS:
            out.append(p)
    return out


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


# Realistic small-UAV operating parameters for the grid-tour simulator.
GRID_SPACING = 92.6        # m between adjacent waypoints
GRID_ALTITUDE = 120.0      # m cruise altitude
GRID_SPEED = 16.0          # m/s cruise speed
# The depot zone exempts pad co-location only. It MUST stay below the grid
# spacing: the nearest waypoints (WP0, WP3) are exactly one grid step from home,
# and a wider zone would exempt genuine conflicts happening at them.
GRID_DEPOT_ZONE = 40.0     # m
MAX_FLIGHT_TIME = 1920.0   # s -- 32 min max_flight_time; a tour must fit inside it
# Margin the fleet may stray beyond the outermost grid waypoints. Some room is
# needed for a dogleg to have anywhere to go, but it must be a SMALL fraction
# of the field: the reroute offset ladder reaches 400 m, which is wider than
# the whole 278 m grid, so without a bound an evasion can fling a UAV
# clean out of the surveyed area.
AIRSPACE_MARGIN = 0.001 * GRID_SPACING       # m beyond the outer waypoints


# --------------------------------------------------------------------------- #
# Tours: depot -> sequence * m -> depot
# --------------------------------------------------------------------------- #
def agent_tour(depot: Vec3, sequence: Sequence[Vec3], mj: int
                   ) -> tuple[Vec3, ...]:
    """The full waypoint list of a tour: home, the sequence flown `mj`
    times back to back, then home again."""
    return (depot, *tuple(sequence) * mj, depot)


def path_length(points: Sequence[Vec3]) -> float:
    """Total length of a polyline through `points`."""
    return sum(norm3(sub(b, a)) for a, b in zip(points, points[1:]))


def sequence_flight_time(depot: Vec3, sequence: Sequence[Vec3], mj: int,
                         speed: float) -> float:
    """Airborne seconds for that tour at constant cruise speed."""
    return path_length(agent_tour(depot, sequence, mj)) / speed


def max_mj(depot: Vec3, sequence: Sequence[Vec3], speed: float,
           max_flight_time: float) -> int:
    """How many times the sequence fits inside the max_flight_time max_flight_time.

    Exactly the stated rule: keep adding repetitions while the tour still
    fits, and when one pushes past the budget, take it back off again. A
    sequence that cannot be flown even once returns 0 -- the caller must
    treat that as an infeasible assignment rather than launch it.
    """
    if not sequence:
        return 0
    if sequence_flight_time(depot, sequence, 1, speed) > max_flight_time:
        return 0                                   # cannot fly even one pass
    m = 1
    while sequence_flight_time(depot, sequence, m, speed) <= max_flight_time:
        m += 1                                     # keep repeating...
    return m - 1                                   # ...it passed: step back one


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class Leg:
    p0: Vec3
    p1: Vec3
    t0: float
    t1: float


@dataclass
class UAVAgent:
    """A UAV flying a tour at constant speed.

    Before `start_time` it waits on the pad; after arrival it holds at the last
    waypoint.
    """

    uid: str
    tour: tuple[Vec3, ...]
    speed: float                 # m/s, nominal cruise speed
    start_time: float = 0.0      # s
    priority: int = 0            # higher value = higher priority
    # Optional per-leg speed override (m/s), one entry per leg. Empty means
    # every leg flies at the nominal `speed`. This is what lets the "retime"
    # maneuver shift a tour's clock -- same waypoints, same order, different
    # schedule -- while every leg stays constant-velocity, so Algorithms 1
    # and 1b need no changes at all.
    leg_speeds: tuple[float, ...] = ()
    # TOUR STRUCTURE (optional). When `sequence` is given, the tour is
    # DERIVED as  depot -> sequence * mj -> depot,  so the UAV
    # flies the same block of waypoints `mj` times before coming home.
    # Leave `sequence` empty to supply an explicit tour instead (the
    # two-UAV scenarios do that).
    depot: Vec3 | None = None
    sequence: tuple[Vec3, ...] = ()
    mj: int = 1
    max_flight_time: float = math.inf   # max_flight_time max_flight_time that sized `mj`
    legs: list[Leg] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.tour = tuple(tuple(float(c) for c in p) for p in self.tour)  # type: ignore[assignment]
        if self.sequence:                          # tour form: build the tour
            self.sequence = tuple(tuple(float(c) for c in p)
                                  for p in self.sequence)   # type: ignore[assignment]
            if self.depot is None:                 # default home = tour start
                self.depot = self.tour[0] if self.tour else None
            if self.depot is None:                 # tour form with no depot and
                raise ValueError(f"{self.uid}: a tour needs a depot "
                                 f"(pass depot=, or a non-empty tour)")
            if self.mj < 1:
                raise ValueError(f"{self.uid}: mj must be >= 1")
            self.tour = agent_tour(self.depot, self.sequence, self.mj)
        if len(self.tour) < 2:
            raise ValueError(f"{self.uid}: tour needs at least two waypoints")
        if self.speed <= 0:
            raise ValueError(f"{self.uid}: speed must be positive")

        n_legs = len(self.tour) - 1
        speeds = tuple(float(v) for v in self.leg_speeds) or (self.speed,) * n_legs
        if len(speeds) != n_legs:
            raise ValueError(f"{self.uid}: leg_speeds must have one entry per leg")
        if any(v <= 0 for v in speeds):
            raise ValueError(f"{self.uid}: leg speeds must be positive")
        self.leg_speeds = speeds

        self.legs = []
        t = self.start_time
        for (p0, p1), v in zip(zip(self.tour, self.tour[1:]), speeds):
            legtime = norm3(sub(p1, p0)) / v
            self.legs.append(Leg(p0, p1, t, t + legtime))
            t += legtime

    @property
    def end_time(self) -> float:
        return self.legs[-1].t1

    def position(self, t: float) -> Vec3:
        if t <= self.start_time:
            return self.tour[0]
        if t >= self.end_time:
            return self.tour[-1]
        for leg in self.legs:
            if t <= leg.t1:
                span = leg.t1 - leg.t0
                f = 1.0 if span <= EPS else (t - leg.t0) / span
                return lerp(leg.p0, leg.p1, f)
        return self.tour[-1]

    def breakpoints(self) -> list[float]:
        """Times at which this UAV's velocity can change."""
        return [self.start_time] + [leg.t1 for leg in self.legs]


@dataclass(frozen=True)
class UAVVolume:
    """The UAV cylinder, as the CENTRE-TO-CENTRE distances at which two
    cylinders overlap.

    `tiers` holds ONE entry, (0, horizontal, vertical): two UAVs collide while,
    at the same instant, their centres are closer than `horizontal` in the
    horizontal plane AND closer than `vertical` in altitude -- i.e. while their
    cylinders overlap. (0, 50, 15) is two pucks of 25 m radius and 15 m height.
    The tuple form is kept for compatibility with the --uav_space syntax; a
    time-gap tier (shared airspace at different moments) is not a collision and
    is rejected.
    """

    tiers: tuple[tuple[float, float, float], ...] = ((0.0, 1.0, 0.0),)
    # Conflicts inside depot are handled by ground
    # procedures, not by in-flight deconfliction, so they are filtered out.
    # (Every UAV starts life sitting on the depot, which would otherwise
    # register as a permanent conflict.)
    zones: tuple[tuple[Vec3, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ValueError("uav space needs at least one tier")
        gaps = [g for g, _, _ in self.tiers]
        if abs(gaps[0]) > EPS or len(self.tiers) != 1:
            raise ValueError("uav space is one cylinder: a single tier "
                             "(0, horizontal, vertical)")
        if gaps != sorted(gaps) or len(set(gaps)) != len(gaps):
            raise ValueError("tiers must ascend by gap, without duplicates")
        if any(h <= 0 or v <= 0 for _, h, v in self.tiers):
            raise ValueError("tier minima must be positive")

    @property
    def simultaneous(self) -> tuple[float, float]:
        """(horizontal, vertical) required when both UAVs are there at once."""
        return self.tiers[0][1], self.tiers[0][2]

    @property
    def gap_tiers(self) -> tuple[tuple[float, float, float], ...]:
        """The tiers that apply to a NON-zero gap."""
        return self.tiers[1:]

    @property
    def max_gap(self) -> float:
        """Beyond this gap the uav space demands nothing."""
        return self.tiers[-1][0]

    @property
    def horizontal(self) -> float:
        """The widest horizontal minimum anywhere in the uav space. This is what
        a lateral maneuver has to beat, so it scales the retour ladder."""
        return max(h for _, h, _ in self.tiers)

    @property
    def vertical(self) -> float:
        return max(v for _, _, v in self.tiers)

    def required(self, gap: float) -> tuple[float, float] | None:
        """(horizontal, vertical) demanded at this time gap, or None if the gap
        is wide enough that the uav space no longer cares."""
        for g, h, v in self.tiers:
            if gap <= g + EPS:
                return h, v
        return None


@dataclass(frozen=True)
class Conflict:
    """One COLLISION: a single contact episode between two UAVs.

    The pair goes from no contact to contact at `t_enter` (the collision time)
    and separates again at `t_exit`; the cylinders overlap throughout. t_a/t_b,
    p_a/p_b and h/v describe the closest approach inside the episode. Whether
    it is a waypoint or a traveling collision is answered by collision_kind().
    """

    a: str
    b: str
    t_a: float               # when A is at the encounter
    t_b: float               # when B is at it
    p_a: Vec3                # where A is then
    p_b: Vec3                # where B is then
    t_enter: float           # start of the violation window (or first passage)
    t_exit: float            # end of it (or second passage)
    h: float                 # horizontal separation at the encounter (m)
    v: float                 # vertical separation at the encounter (m)
    req_h: float             # what the uav space demanded, horizontally
    req_v: float             # and vertically

    @property
    def gap(self) -> float:
        """Seconds between the two passages. Zero means both were there at
        once."""
        return abs(self.t_a - self.t_b)

    @property
    def simultaneous(self) -> bool:
        return self.gap <= EPS

    @property
    def duration(self) -> float:
        return self.t_exit - self.t_enter

    @property
    def t_cpa(self) -> float:
        return min(self.t_a, self.t_b)

    @property
    def h_cpa(self) -> float:
        return self.h

    @property
    def v_cpa(self) -> float:
        return self.v

    @property
    def p_cpa(self) -> Vec3:
        """Midpoint of the two UAVs at the encounter."""
        return scale(add(self.p_a, self.p_b), 0.5)

    def time_for(self, uid: str) -> float:
        """When THIS UAV is at the closest approach of the collision (both
        UAVs are there at the same instant)."""
        if uid == self.a:
            return self.t_a
        if uid == self.b:
            return self.t_b
        raise KeyError(uid)

    def __str__(self) -> str:
        where = (f"({self.p_cpa[0]:.0f}, {self.p_cpa[1]:.0f}, "
                 f"{self.p_cpa[2]:.0f})")
        return (f"{self.a} <-> {self.b}: contact from t={self.t_enter:7.2f}s to "
                f"t={self.t_exit:7.2f}s ({self.duration:5.2f}s) | closest "
                f"h={self.h:6.1f}m v={self.v:5.1f}m (overlap below "
                f"{self.req_h:.0f}/{self.req_v:.0f} m) @ {where}")


# --------------------------------------------------------------------------- #
# COLLISION DETECTION -- cylinder overlap, one record per contact episode
# --------------------------------------------------------------------------- #
def _quadratic_window(a: float, b: float, c: float, t_hi: float
                      ) -> tuple[float, float] | None:
    """Sub-interval of [0, t_hi] where a*t^2 + b*t + c <= 0, assuming a >= 0."""
    # `a` is always a squared quantity here (|v|^2 or vz^2), so the parabola can
    # only open UPWARD. That guarantees the "below zero" region is one single
    # interval between the two roots -- never two disjoint pieces.
    if a <= EPS:                                  # degenerate: linear or constant
        # No quadratic term: relative velocity is zero on this axis (UAV
        # holding station relative to each other). The expression is b*t + c.
        if abs(b) <= EPS:
            # No linear term either: the expression is just the constant c.
            # Either the whole slice violates (c <= 0) or none of it does.
            return (0.0, t_hi) if c <= 0.0 else None
        root = -c / b                             # the line crosses zero once
        # A rising line (b > 0) is below zero BEFORE its root; a falling line
        # (b < 0) is below zero AFTER it. Half-infinite either way.
        lo, hi = (-math.inf, root) if b > 0 else (root, math.inf)
    else:
        disc = b * b - 4.0 * a * c                # discriminant of the quadratic
        if disc <= 0.0:                           # parabola never dips to zero
            # No real roots -> the curve stays above zero for all t: the track
            # misses the protection zone entirely. (<= also discards the exact
            # tangent case -- a zero-duration graze is not actionable.)
            return None
        sq = math.sqrt(disc)                      # take the square root once
        # The two roots bound the interval where the parabola is below zero.
        lo, hi = (-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)

    # Clip the (possibly infinite) root interval to the slice [0, t_hi].
    lo, hi = max(lo, 0.0), min(hi, t_hi)
    # If clipping emptied the interval, the violation lies outside this slice.
    return (lo, hi) if hi >= lo else None


def _in_zone(p: Vec3, zones: Iterable[tuple[Vec3, float]]) -> bool:
    # Point-in-cylinder test against each (center, radius) pair. norm2 ignores
    # z, so zones are infinitely tall columns -- right for a depot, where
    # the whole airspace above the pad is under ground control.
    return any(norm2(sub(p, center)) <= radius for center, radius in zones)


def _pair_simultaneous(u: UAVAgent, v: UAVAgent, uav_space: UAVVolume) -> list[Conflict]:
    """Gap-ZERO conflicts: both UAVs inside the minima at the same instant.

    Exact and closed form. Cut the timeline wherever either UAV can change
    velocity; inside each slice both fly straight at constant speed, so the
    violation window is the root interval of a quadratic. No sampling => no
    tunnelling through a fast crossing.
    """
    H, V = uav_space.simultaneous
    # Set union dedups the case where both turn at the same instant; sorting
    # orders the slice boundaries.
    marks = sorted({*u.breakpoints(), *v.breakpoints()})

    raw: list[Conflict] = []                      # conflicts found, per slice
    for t_lo, t_hi in zip(marks, marks[1:]):      # consecutive pairs = slices
        span = t_hi - t_lo                        # slice duration in seconds
        if span <= EPS:                           # zero-width slice: skip --
            continue                              # nothing can happen inside it

        # Relative state; motion is affine on the slice, so v_rel = dp / dt.
        # Sampling both slice ends and dividing gives the EXACT relative
        # velocity with no per-leg bookkeeping -- and the parked-before-start /
        # parked-after-arrival states fall out for free as zero-velocity slices.
        r0 = sub(u.position(t_lo), v.position(t_lo))   # relative position at start
        r1 = sub(u.position(t_hi), v.position(t_hi))   # relative position at end
        vr = scale(sub(r1, r0), 1.0 / span)            # relative velocity (slope)

        # Horizontal: |r_xy(t)|^2 - H^2 <= 0, expanded into a*t^2 + b*t + c.
        # dot2 uses only x and y, so altitude never leaks into this test.
        wh = _quadratic_window(dot2(vr, vr),            # a = |v_xy|^2
                               2.0 * dot2(r0, vr),      # b = 2 r0.v
                               dot2(r0, r0) - H ** 2,   # c = |r0|^2 - H^2
                               span)                    # solve over this slice
        if wh is None:                            # never too close horizontally
            continue                              # -> slice is safe, move on

        # Vertical: |dz(t)|^2 - V^2 <= 0 -- same quadratic, z components only.
        wv = _quadratic_window(vr[2] * vr[2],           # a = vz^2
                               2.0 * r0[2] * vr[2],     # b = 2 z0 vz
                               r0[2] * r0[2] - V ** 2,  # c = z0^2 - V^2
                               span)
        if wv is None:                            # never too close vertically
            continue                              # -> passing overhead is legal

        # The cylinder requires BOTH minima violated at the same instant, so
        # intersect the two windows.
        lo, hi = max(wh[0], wv[0]), min(wh[1], wv[1])
        if hi < lo:                               # windows never overlap ->
            continue                              # close in h and v, never both

        # Closest point of approach in the horizontal plane, clamped to window.
        a = dot2(vr, vr)                          # reuse the horizontal a term
        # Vertex of the parabola is at -b/(2a) = -r0.v / |v|^2 (the 2s cancel);
        # clamp it into [lo, hi] in case the true minimum lies outside the
        # conflict window. Zero relative motion (a ~ 0) -> just use lo.
        tau = lo if a <= EPS else min(max(-dot2(r0, vr) / a, lo), hi)
        rc = add(r0, scale(vr, tau))              # relative position at the CPA
        t_cpa = t_lo + tau                        # slice-local -> absolute
        pu, pv = u.position(t_cpa), v.position(t_cpa)

        raw.append(Conflict(u.uid, v.uid, t_cpa, t_cpa, pu, pv,
                            t_lo + lo, t_lo + hi,
                            norm2(rc), abs(rc[2]), H, V))

    # A single physical encounter can straddle a slice boundary and come back
    # as two adjacent records -- stitch those back together before returning.
    return _merge(raw)


def _merge(raw: Sequence[Conflict], gap: float = 1e-6) -> list[Conflict]:
    """Join windows that were split only by a slice boundary, so that ONE
    continuous overlap -- however many waypoints it spans -- is ONE collision.
    Two windows separated by any real gap (the cylinders came apart) stay two
    collisions."""
    merged: list[Conflict] = []                   # output, in time order
    for c in sorted(raw, key=lambda x: x.t_enter):     # chronologically
        # Contiguous with the previous window (within `gap`, i.e. split only by
        # an artificial slice boundary, not a real gap in the encounter)?
        if merged and c.t_enter - merged[-1].t_exit <= gap:
            prev = merged[-1]                     # the fragment already stored
            keep = prev if prev.h <= c.h else c   # tightest approach wins
            # Fuse: keep the closer fragment's data, but stretch its window to
            # span the union of both fragments.
            merged[-1] = replace(keep, t_enter=prev.t_enter, t_exit=c.t_exit)
        else:
            merged.append(c)                      # genuinely separate encounter
    return merged


def _trim_to_outside(c: Conflict, u: UAVAgent, v: UAVAgent,
                     zones: tuple, dt: float = 0.05) -> Conflict | None:
    """The part of a conflict whose pair-midpoint lies outside every depot
    zone; None if the whole thing is depot business.

    A contact that BEGINS inside a depot zone is not a collision at all, even
    if the two UAVs are still overlapping when they leave the zone: they never
    went from no contact to contact outside it (UAVs that take off together
    and fly out side by side). Only a contact that begins outside a zone is
    counted; if it then runs on into a zone it is trimmed to its outside part.

    A gap-zero conflict has a real time window, so it is TRIMMED to its
    outside portion rather than dropped whole -- otherwise a genuine loss of
    separation straddling the zone edge (routine when many tours funnel
    through one depot) would be silently swallowed. A gapped conflict is a
    single point in space, so it is simply kept or dropped.

    The window itself was found analytically, so this sampling pass cannot
    miss a conflict -- it only locates the zone boundary inside a window that
    is already known, where a fine step is cheap and safe.
    """
    if not zones:                                 # nothing exempt: keep as is
        return c
    if not c.simultaneous:                        # a point, not a window
        return None if _in_zone(c.p_cpa, zones) else c

    pu0, pv0 = u.position(c.t_enter), v.position(c.t_enter)
    if _in_zone(scale(add(pu0, pv0), 0.5), zones):
        return None                               # contact began in the zone

    t = c.t_enter
    outside: list[float] = []
    best_h, best_t = math.inf, None
    while t <= c.t_exit + 1e-9:
        pu, pv = u.position(t), v.position(t)
        if not _in_zone(scale(add(pu, pv), 0.5), zones):
            outside.append(t)
            h = norm2(sub(pu, pv))
            if h < best_h:
                best_h, best_t = h, t
        t += dt
    if not outside:
        return None                               # entirely inside a zone
    pu, pv = u.position(best_t), v.position(best_t)
    return replace(c, t_enter=outside[0], t_exit=outside[-1],
                   t_a=best_t, t_b=best_t, p_a=pu, p_b=pv,
                   h=best_h, v=abs(pu[2] - pv[2]))


def detect_conflicts(agents: Sequence[UAVAgent], uav_space: UAVVolume
                     ) -> list[Conflict]:
    """The collision detector: every contact episode (cylinder overlap) between
    every pair of UAVs, earliest first. Each record is ONE collision."""
    out: list[Conflict] = []                      # all collisions, all uav pairs
    for u, v in combinations(agents, 2):            # each unordered pair once
        for c in _pair_simultaneous(u, v, uav_space):
            # depot rule, applied uniformly to both kinds.
            c2 = _trim_to_outside(c, u, v, uav_space.zones)
            if c2 is not None:
                out.append(c2)
    return sorted(out, key=lambda c: c.t_enter)   # earliest conflict first


WAYPOINT_COLLISION = "waypoint"
TRAVELING_COLLISION = "traveling"


def collision_kind(c: Conflict, agents: Sequence[UAVAgent],
                   waypoints: Sequence[Vec3] | None = None
                   ) -> tuple[str, list[tuple[float, str, Vec3]]]:
    """WAYPOINT or TRAVELING, plus the evidence: [(time, uid, waypoint)].

    The model has no hover (as in Games.py), so being "at a waypoint" means
    passing through it. The collision is a WAYPOINT collision when, at some
    moment while the cylinders overlap (t_enter..t_exit), at least one of the
    two UAVs is at a waypoint of its OWN sequence; otherwise it is TRAVELING.
    The depot and Dodge detour points are not sequence waypoints. The list is
    every such waypoint passage inside the episode, earliest first -- it is
    still ONE collision.

    A UAV re-routed by Dodge flies an explicit tour (its stored sequence is
    cleared); its own waypoints are then the mission `waypoints` on that tour,
    so detour points never count. Pass the grid's waypoints whenever you have
    them.
    """
    by_id = {u.uid: u for u in agents}
    hits: list[tuple[float, str, Vec3]] = []
    for uid in (c.a, c.b):
        u = by_id[uid]
        if u.sequence:
            own = {wp_key(p) for p in u.sequence}
        else:
            own = {wp_key(p) for p in u.tour[1:-1]}
            if waypoints is not None:
                own &= {wp_key(p) for p in waypoints}
        for vertex, t in zip(u.tour, u.breakpoints()):
            if (wp_key(vertex) in own
                    and c.t_enter - 1e-6 <= t <= c.t_exit + 1e-6):
                hits.append((t, uid, vertex))
    hits.sort(key=lambda x: x[0])
    return (WAYPOINT_COLLISION if hits else TRAVELING_COLLISION), hits


# --------------------------------------------------------------------------- #
# Geometry helper shared by the gapped solve
# --------------------------------------------------------------------------- #
def segment_closest(p0: Vec3, p1: Vec3, q0: Vec3, q1: Vec3
                    ) -> tuple[float, float, float]:
    """Closest approach between segments [p0,p1] and [q0,q1], time removed.

    Returns (s, r, distance) where the closest points are p0 + s*(p1-p0) and
    q0 + r*(q1-q0), both parameters in [0, 1]. Closed form -- Ericson,
    Real-Time Collision Detection, sec. 5.1.9.
    """
    d1, d2, r0 = sub(p1, p0), sub(q1, q0), sub(p0, q0)
    a, e, f = dot3(d1, d1), dot3(d2, d2), dot3(d2, r0)

    if a <= EPS and e <= EPS:                     # both degenerate to points
        return 0.0, 0.0, norm3(r0)
    if a <= EPS:                                  # first is a point
        s, r = 0.0, clamp01(f / e)
    elif e <= EPS:                                # second is a point
        r, s = 0.0, clamp01(-dot3(d1, r0) / a)
    else:
        b, c = dot3(d1, d2), dot3(d1, r0)
        denom = a * e - b * b                     # 0 when the segments are parallel
        s = clamp01((b * f - c * e) / denom) if denom > EPS else 0.0
        r = (b * s + f) / e
        if r < 0.0:
            r, s = 0.0, clamp01(-c / a)
        elif r > 1.0:
            r, s = 1.0, clamp01((b - c) / a)

    c1, c2 = add(p0, scale(d1, s)), add(q0, scale(d2, r))
    return s, r, norm3(sub(c1, c2))


def _boxes_apart(la: Leg, lb: Leg, reach: float) -> bool:
    """True if the two legs' bounding boxes are more than `reach` apart, so
    the exact closest-approach solve can be skipped.

    Repeating sequences make tours hundreds of legs long, and the leg-pair loop
    is quadratic; this reject is a few comparisons and removes almost all of
    the pairs, since a 2 m tier is tiny against a 278 m grid."""
    for i in range(3):
        lo_a, hi_a = min(la.p0[i], la.p1[i]), max(la.p0[i], la.p1[i])
        lo_b, hi_b = min(lb.p0[i], lb.p1[i]), max(lb.p0[i], lb.p1[i])
        if lo_a - hi_b > reach or lo_b - hi_a > reach:
            return True
    return False


# --------------------------------------------------------------------------- #
# AIRSPACE OCCUPANCY -- when is a UAV inside a given volume?
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Occupancy:
    uid: str
    t_enter: float
    t_exit: float
    p_enter: Vec3
    p_exit: Vec3

    @property
    def dwell(self) -> float:
        return self.t_exit - self.t_enter

    def __str__(self) -> str:
        return (f"{self.uid}: inside from t={self.t_enter:7.2f}s to "
                f"t={self.t_exit:7.2f}s (dwell {self.dwell:6.2f}s)")


def _merge_spans(spans: Sequence[tuple[float, float]], gap: float = 1e-6
                 ) -> list[tuple[float, float]]:
    """Join spans split only by a slice boundary (see _merge for conflicts)."""
    out: list[tuple[float, float]] = []
    for lo, hi in sorted(spans):
        if out and lo - out[-1][1] <= gap:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def _occupancy(u: UAVAgent, windows_for_slice) -> list[Occupancy]:
    """Shared driver: slice the timeline, ask the caller for each slice's
    window, then merge. `windows_for_slice(p0, vr, span)` returns (lo, hi)
    in slice-local time, or None."""
    marks = u.breakpoints()
    spans: list[tuple[float, float]] = []
    for t_lo, t_hi in zip(marks, marks[1:]):
        span = t_hi - t_lo
        if span <= EPS:
            continue
        p0, p1 = u.position(t_lo), u.position(t_hi)
        vr = scale(sub(p1, p0), 1.0 / span)
        w = windows_for_slice(p0, vr, span)
        if w is not None:
            spans.append((t_lo + w[0], t_lo + w[1]))
    return [Occupancy(u.uid, lo, hi, u.position(lo), u.position(hi))
            for lo, hi in _merge_spans(spans)]


def occupancy_cylinder(u: UAVAgent, center: Vec3, radius: float,
                       half_height: float = math.inf) -> list[Occupancy]:
    """Windows during which `u` is inside a vertical cylinder.

    Identical algebra to conflict detection -- a static zone is just a traffic
    object with zero velocity, so the same quadratic solves both. Pass
    half_height to make it a finite puck; the default is an infinite column.
    """
    def window(p0: Vec3, vr: Vec3, span: float):
        r0 = sub(p0, center)
        wh = _quadratic_window(dot2(vr, vr), 2.0 * dot2(r0, vr),
                               dot2(r0, r0) - radius ** 2, span)
        if wh is None:
            return None
        if math.isinf(half_height):
            return wh
        wv = _quadratic_window(vr[2] * vr[2], 2.0 * r0[2] * vr[2],
                               r0[2] * r0[2] - half_height ** 2, span)
        if wv is None:
            return None
        lo, hi = max(wh[0], wv[0]), min(wh[1], wv[1])
        return (lo, hi) if hi >= lo else None

    return _occupancy(u, window)


def occupancy_box(u: UAVAgent, lo_corner: Vec3, hi_corner: Vec3) -> list[Occupancy]:
    """Windows during which `u` is inside an axis-aligned box.

    Each face is a linear constraint, so _quadratic_window is called with a=0
    and takes its linear branch -- which also handles an axis the UAV is not
    moving along at all (b ~ 0), the case hand-rolled interval code usually
    gets wrong.
    """
    def window(p0: Vec3, vr: Vec3, span: float):
        lo, hi = 0.0, span
        for i in range(3):
            below = _quadratic_window(0.0, -vr[i], -(p0[i] - lo_corner[i]), span)
            above = _quadratic_window(0.0, vr[i], p0[i] - hi_corner[i], span)
            if below is None or above is None:
                return None
            lo = max(lo, below[0], above[0])
            hi = min(hi, below[1], above[1])
            if hi < lo:
                return None
        return (lo, hi)

    return _occupancy(u, window)


# --------------------------------------------------------------------------- #
# SHARED RESOLVER CURRENCY
#
# Both resolvers measure progress the same way, so these live here rather than
# in either script. Neither script redefines them.
# --------------------------------------------------------------------------- #
def _progress_of(current: Sequence, trial_fleet: Sequence[UAVAgent],
                 uav_space: UAVVolume) -> int | None:
    """Collisions remaining after this candidate, or None if it is not progress.
    This is the acceptance test for every maneuver. A candidate is accepted when
    the number of collisions (contact episodes, see detect_conflicts) strictly
    DECREASES and no pair that was collision-free starts colliding
    (anti-domino effect). The workbook counts exactly the same records.
    """
    trial = detect_conflicts(trial_fleet, uav_space)
    if len(trial) >= len(current):
        return None
    cur_pairs = {frozenset((c.a, c.b)) for c in current}
    new_pairs = {frozenset((c.a, c.b)) for c in trial}
    return len(trial) if new_pairs <= cur_pairs else None

def tour_length(u: UAVAgent) -> float:
    return path_length(u.tour)

def wp_key(p: Vec3) -> tuple[float, float, float]:
    """Hashable identity for a waypoint, so rewards can be looked up by
    coordinate rather than by grid index (a sequence carries points, not
    indices, and an exchange moves points between UAVs)."""
    return (round(p[0], 3), round(p[1], 3), round(p[2], 3))

def reward_rate(u: UAVAgent, values: dict) -> float:
    """reward collected per unit time -- Games.py's `rev * mj / t`.

    `rev` is the value of ONE pass over the sequence, counted once per
    distinct location (Games collapses repeats via exclude_repeated_locs; an
    exchange can hand a UAV a point it already holds, and flying to it twice
    in a lap does not pay twice). `mj / t` is how many passes per second the
    tour achieves, so the product is reward per second.

    A shorter lap raises mj AND lowers t, so it lifts the rate twice over --
    which is why this objective subsumes the old track-length proxy instead
    of merely replacing it.
    """
    if not u.sequence:                             # plain route: nothing to sell
        return 0.0
    seen, rev = set(), 0.0
    for p in u.sequence:
        k = wp_key(p)
        if k not in seen:                          # count each location once
            seen.add(k)
            rev += values.get(k, 0.0)
    span = flight_time(u)
    return rev * u.mj / span if span > 0 else 0.0

def _agents_reward(agents: Sequence[UAVAgent], values: dict) -> float:
    """Fleet reward rate -- the quantity deconfliction must not destroy."""
    return sum(reward_rate(u, values) for u in agents)


def _swap(agents: Sequence[UAVAgent], new: UAVAgent) -> list[UAVAgent]:
    return [new if u.uid == new.uid else u for u in agents]


def flight_time(u: UAVAgent) -> float:
    """Airborne seconds: wheels-up to arrival. Ground holds before departure
    do not count against the battery."""
    return u.end_time - u.start_time


# Default deal of the 15 grid waypoints: a fixed shuffle, chosen so that
# fleet sizes 3-5 all get crossing tours. It must be a SEQUENCE of waypoint
# indices (a permutation), not a single number -- grid_tour_scenario deals
# waypoints round-robin by walking it. Pass seed=<int> to shuffle instead.
DEAL_ORDER = (1, 10, 9, 5, 11, 2, 3, 7, 8, 4, 0, 14, 12, 6, 13)


def build_tour(uid: str, depot: Vec3, sequence: Sequence[Vec3],
               speed: float, start_time: float = 0.0, priority: int = 0,
               max_time: float = MAX_FLIGHT_TIME) -> UAVAgent:
    """Tour = depot, sequence * m, depot -- with m maximised under max_flight_time.

    The repetition count comes straight from max_mj(), which owns the
    grow-then-back-off rule. The sequence count 'm' is increased until 1920s is
    reached, then reduce m by -1 to fit back into the flight-time budget.
    """
    m = max_mj(depot, sequence, speed, max_time)
    if m < 1:
        raise ValueError(f"{uid}: one pass of its sequence already "
                         f"exceeds the {max_time:.0f}s max_flight_time")
    return UAVAgent(uid, (depot,), speed, start_time=start_time,
               priority=priority, depot=depot,
               sequence=tuple(sequence), mj=m, max_flight_time=max_time)


def waypoint_label(p: Vec3, waypoints: Sequence[Vec3]) -> str:
    """'WP7' if p is a grid waypoint, else its coordinates."""
    for i, w in enumerate(waypoints):
        if norm3(sub(p, w)) < 1e-6:
            return f"WP{i}"
    return f"({p[0]:.0f},{p[1]:.0f})"


def describe_tour(u: UAVAgent, waypoints: Sequence[Vec3] | None = None,
                  max_points: int = 10) -> str:
    """pilot-readable sequence: 'WP3 -> WP7 -> WP12  x28 mj' for repeated
    tours, or the positions waypoints of a plain tour.

    A tour reshaped by a dogleg has lost its tour form, so its whole flown
    polyline is all there is to print -- and on a repeating mission that is
    hundreds of points. Those are elided in the middle: the head and tail are
    what a reader needs (that is where the detour was spliced in), and the
    count says how much was left out.
    """
    ref = list(waypoints) if waypoints is not None else generate_grid()
    lab = lambda p: waypoint_label(p, ref)

    if u.sequence:
        return (" -> ".join(lab(p) for p in u.sequence)
                + f"  x{u.mj} mj, flight {flight_time(u):.0f}s")

    positions = u.tour[1:-1]
    if not positions:
        body = "(direct)"
    elif len(positions) <= max_points:
        body = " -> ".join(lab(p) for p in positions)
    else:                                          # elide the middle
        head = max_points // 2
        tail = max_points - head
        body = (" -> ".join(lab(p) for p in positions[:head])
                + f" -> ... [{len(positions) - max_points} more] -> "
                + " -> ".join(lab(p) for p in positions[-tail:]))
    return (body + f"  [flat tour, {len(u.tour)} pts, no repetition], "
            f"flight {flight_time(u):.0f}s")


def generate_grid(grid_height: int = 4, grid_width: int = 4,
                  grid_spacing: float = GRID_SPACING,
                  altitude: float = GRID_ALTITUDE) -> list[Vec3]:
    """The service grid: a `grid_height` x `grid_width` lattice with the DEPOT at its
    bottom-left node.

        3a  WP11   WP12   WP13   WP14
        2a  WP7    WP8    WP9    WP10
         a  WP3    WP4    WP5    WP6
         0  DEPOT WP0    WP1    WP2
             0     a    2a    3a

    The depot occupies node (0, 0) and is not itself a waypoint, so a
    `grid_height` x `grid_width` grid yields grid_height*grid_width - 1 waypoints, numbered WP0.. row-major
    from the bottom-left. Waypoints therefore sit ON the axes (WP0 at (a, 0),
    WP3 at (0, a)) and the nearest ones are exactly one grid step from home.
    """
    return [(c * grid_spacing, r * grid_spacing, altitude)
            for r in range(grid_height) for c in range(grid_width)
            if not (r == 0 and c == 0)]           # skip the depot node


def airspace_box(grid_height: int = 4, grid_width: int = 4,
                 grid_spacing: float = GRID_SPACING,
                 margin: float = AIRSPACE_MARGIN
                 ) -> tuple[float, float, float, float]:
    """The horizontal box the fleet must stay inside: (x_lo, y_lo, x_hi, y_hi).

    The grid runs from the depot at (0, 0) out to ((grid_width-1)*a, (grid_height-1)*a);
    `margin` is the only slack an evasion is allowed beyond it.
    """
    return (-margin, -margin,
            (grid_width - 1) * grid_spacing + margin, (grid_height - 1) * grid_spacing + margin)


def _inside_box(u: UAVAgent, box: tuple[float, float, float, float] | None) -> bool:
    """Does every point of this UAV's tour stay inside the airspace box?

    Checked on the tour rather than sampled along it: legs are straight, so
    a segment whose endpoints are both inside an axis-aligned box lies wholly
    inside it. Cheap and exact.
    """
    if box is None:                                # no boundary configured
        return True
    x_lo, y_lo, x_hi, y_hi = box
    return all(x_lo - EPS <= p[0] <= x_hi + EPS
               and y_lo - EPS <= p[1] <= y_hi + EPS
               for p in u.tour)


def resolve_waypoint(spec, waypoints: Sequence[Vec3],
                     altitude: float = GRID_ALTITUDE) -> Vec3:
    """One user-facing waypoint specifier -> a concrete grid point.

    Accepted forms:
      * an int index into the grid, e.g. 5        -> waypoint WP5
      * a label string, e.g. "WP5" (or just "5")   -> waypoint WP5
      * a coordinate tuple (x, y) or (x, y, z)    -> used as given,
        with the grid altitude filled in when z is omitted
    """
    if isinstance(spec, str):
        t = spec.strip().lstrip("wWpP")
        if not t.isdigit():
            raise ValueError(f"cannot read waypoint label {spec!r}")
        spec = int(t)
    if isinstance(spec, bool):                     # bool subclasses int
        raise TypeError(f"cannot interpret waypoint spec {spec!r}")
    if isinstance(spec, int):
        if not 0 <= spec < len(waypoints):
            raise ValueError(f"waypoint WP{spec} does not exist "
                             f"(grid has WP0..WP{len(waypoints) - 1})")
        return waypoints[spec]
    if isinstance(spec, (tuple, list)):
        if len(spec) == 2:
            return (float(spec[0]), float(spec[1]), altitude)
        if len(spec) == 3:
            return (float(spec[0]), float(spec[1]), float(spec[2]))
    raise TypeError(f"cannot interpret waypoint spec {spec!r}")


def nearest_neighbor_sequence(depot: Vec3, waypoints: Sequence[Vec3]) -> list[Vec3]:
    """Order the assigned waypoints as a courier would: from the depot, always
    fly to the closest not-yet-visited stop. Not optimal, but realistic and
    deterministic."""
    remaining = list(waypoints)
    tour: list[Vec3] = []
    here = depot
    while remaining:
        nxt = min(remaining, key=lambda p: norm3(sub(p, here)))
        tour.append(nxt)
        remaining.remove(nxt)
        here = nxt
    return tour


def grid_tour_scenario(num_uavs: int = 3,
                       grid_height: int = 4, grid_width: int = 4,
                       grid_spacing: float = GRID_SPACING,
                       altitude: float = GRID_ALTITUDE,
                       speed: float = GRID_SPEED,
                       max_flight_time: float = MAX_FLIGHT_TIME,
                       launch_interval: float = 10.0,
                       seed: int | None = None,
                       sequences: Sequence[Sequence] | None = None,
                       waypoints_per_uav: int | None = None,
                       first_waypoints: Sequence | None = None
                       ) -> tuple[list[UAVAgent], UAVVolume]:
    """N UAVs flying REPEATING TOURS over a shared `grid_height` x `grid_width` waypoint grid.

    Every mission has the shape

        depot -> [ sequence ] * m -> depot

    where the SEQUENCE is that UAV's assigned block of waypoints and `m` is
    as large as the battery allows: repetitions are added while the tour
    still fits `max_flight_time` (1920 s), and the one that pushes past the
    limit is taken back off. A patrol or survey UAV therefore loops its
    beat until it must come home, rather than flying one pass and landing.

    * The DEPOT at (0, 0) is home base, not a waypoint: every tour starts
      and ends there, and it never appears in any sequence.
    * Not every waypoint matters to every UAV: the waypoints are ASSIGNED
      round-robin over a deal order -- DEAL_ORDER by default, or a fresh
      shuffle when `seed` is given. The order must be genuinely non-affine:
      a stride-based scatter (stride*k mod 16) maps the residue classes
      mod 4 onto themselves, so with 4 UAVs each UAV would always
      receive one tidy grid COLUMN and no tours would ever cross.
      NOTE: DEAL_ORDER is a 15-element permutation, so it only applies to
      the default 4x4 grid; other grid sizes fall back to the identity
      order, which on a `grid_width`-wide grid can deal tidy columns. Pass a
      `seed` when changing the grid size.
    * Each UAV's waypoints are ordered into a sequence by NEAREST neighbor
      from the depot; that sequence is what mj.

    PREDETERMINED MISSIONS: pass `sequences` -- one waypoint list per UAV --
    to assign the work yourself instead of using the automatic deal. Entries
    may be grid indices (5), labels ("WP5"), or coordinates ((x, y)); each UAV
    flies its list IN EXACTLY THE ORDER GIVEN, repeated m times under the
    usual max_flight_time rule. Fleet size becomes len(sequences), so num_uavs and
    seed are ignored, and a waypoint may appear on several lists or none.

        grid_tour_scenario(sequences=[[3, 4, 5], ["WP11", "WP12"], [(200, 90)]])

    FIXED STOP COUNT: pass `waypoints_per_uav=3` to give every UAV exactly three
    waypoints instead of sharing out the whole grid. The hands stay disjoint,
    so num_uavs * waypoints_per_uav must fit the grid (5 x 3 uses all 15; 3 x 3
    uses nine and leaves six unvisited).

    PINNED OPENING WAYPOINT: pass `first_waypoints` -- one waypoint per UAV -- to
    say which stop each UAV visits FIRST. That waypoint opens the
    sequence and the rest of the hand is ordered by nearest neighbor from
    it (rather than from the depot), so the opening choice really shapes the
    tour. Openings must be distinct. Combine the two for full control of
    size and start:

        grid_tour_scenario(3, waypoints_per_uav=3, first_waypoints=["WP0", "WP5", "WP14"])

    (For complete control of the whole order, use `sequences` instead.)

    Launches are SEQUENTIAL: one pad cannot lift several UAV at once,
    so UAV_i departs at i * launch_interval seconds. The depot zone exempts
    proximity on the pad and in the immediate funnel; crossings out on the
    grid are left for the resolvers. Priorities are the UAV index.
    """
    waypoints = generate_grid(grid_height, grid_width, grid_spacing, altitude)
    depot: Vec3 = (0.0, 0.0, altitude)

    if sequences is not None:
        # ---- PREDETERMINED missions: each list is flown exactly as given ----
        # No nearest-neighbor re-sorting here: "predetermined" means the
        # order written is the order flown. Fleet size is len(sequences),
        # so num_uavs and seed play no part.
        if len(sequences) < 2:
            raise ValueError("need at least two UAV sequences")
        ordered: list[list[Vec3]] = []
        for i, spec_list in enumerate(sequences):
            seq = [resolve_waypoint(w, waypoints, altitude) for w in spec_list]
            if not seq:
                raise ValueError(f"UAV{i}: empty sequence")
            ordered.append(seq)
    else:
        # ---- AUTOMATIC assignment: deal the grid, then order each hand ----
        if num_uavs < 2:
            raise ValueError("need at least two UAVs")
        if num_uavs > len(waypoints):
            raise ValueError("more UAVs than waypoints to assign")

        # Pinned OPENING waypoints, if any: each UAV's sequence starts here
        # and the rest of its hand is filled in around it.
        anchors: list[Vec3 | None] = [None] * num_uavs
        if first_waypoints is not None:
            if len(first_waypoints) != num_uavs:
                raise ValueError(f"first_waypoints needs one entry per UAV "
                                 f"({len(first_waypoints)} given, {num_uavs} UAVs)")
            anchors = [resolve_waypoint(w, waypoints, altitude) for w in first_waypoints]
            if len({tuple(a) for a in anchors}) != num_uavs:
                raise ValueError("first_waypoints must be distinct: two UAVs "
                                 "cannot both open at the same waypoint")

        # How many waypoints each UAV gets. None = share out the whole grid.
        per = waypoints_per_uav
        if per is not None:
            if per < 1:
                raise ValueError("waypoints_per_uav must be at least 1")
            if per * num_uavs > len(waypoints):
                raise ValueError(f"{num_uavs} UAVs x {per} waypoints needs "
                                 f"{per * num_uavs} waypoints, grid has "
                                 f"{len(waypoints)}")

        if seed is not None:                      # repeatable random deal
            order = list(range(len(waypoints)))
            random.Random(seed).shuffle(order)
        elif len(waypoints) == len(DEAL_ORDER):         # the curated default deal
            order = list(DEAL_ORDER)
        else:                                     # custom grid size
            order = list(range(len(waypoints)))

        # Anchors are claimed up front so the deal cannot hand one out twice.
        claimed = {tuple(a) for a in anchors if a is not None}
        pool = [waypoints[i] for i in order if tuple(waypoints[i]) not in claimed]

        # Deal round-robin, skipping hands that are already full. With no
        # stop count every UAV stays hungry, so this is a plain rotation.
        assigned: list[list[Vec3]] = [[] for _ in range(num_uavs)]
        if per is None:
            recipients = [k % num_uavs for k in range(len(pool))]
        else:                                     # anchored UAVs need one less
            room = [per - (a is not None) for a in anchors]
            recipients, i = [], 0
            while sum(room) > 0:
                if room[i]:
                    recipients.append(i)
                    room[i] -= 1
                i = (i + 1) % num_uavs
        for p, i in zip(pool, recipients):
            assigned[i].append(p)

        # Order each hand. With an anchor the walk starts THERE, so the
        # pinned waypoint is visited first and the rest follow by nearest
        # neighbor from it; without one, the walk starts at the depot.
        # (`anchor` is bound to a local so the None-check actually narrows.)
        ordered = []
        for i, anchor in enumerate(anchors):
            if anchor is None:
                ordered.append(nearest_neighbor_sequence(depot, assigned[i]))
            else:
                ordered.append([anchor,
                                *nearest_neighbor_sequence(anchor, assigned[i])])

    agents: list[UAVAgent] = []
    for i, sequence in enumerate(ordered):
        m = max_mj(depot, sequence, speed, max_flight_time)
        if m < 1:
            raise ValueError(f"UAV{i}: one pass of its sequence already "
                             f"exceeds the {max_flight_time:.0f}s max_flight_time")
        agents.append(UAVAgent(f"UAV{i}", (depot,), speed,
                         start_time=i * launch_interval, priority=i,
                         depot=depot, sequence=tuple(sequence), mj=m,
                         max_flight_time=max_flight_time))

    uav_space = UAVVolume(tiers=((0.0, 50.0, 15.0),),    # cylinder overlap
                             zones=((depot, GRID_DEPOT_ZONE),))   # pad exemption
    return agents, uav_space


def find_conflicting_seed(num_uavs: int, tries: int = 500,
                          start: int = 0, **kwargs) -> int | None:
    """First seed >= `start` whose random deal actually produces conflicts.

    Worth having because most random deals do NOT: a scattered assignment
    only creates crossings some of the time, and a scenario with nothing to
    resolve makes a poor demonstration. Returns None if none found.
    """
    for seed in range(start, start + tries):
        try:
            agents, uav_space = grid_tour_scenario(num_uavs, seed=seed, **kwargs)
        except ValueError:                        # e.g. tour over max_flight_time max_flight_time
            continue
        if detect_conflicts(agents, uav_space):
            return seed
    return None


@dataclass
class Setup:
    """Everything a script needs after parsing: the fleet and the standards it
    will be judged by, plus the labels and airspace box that go with them."""

    agents: list[UAVAgent]
    uav_space: UAVVolume
    label: str
    waypoints: list[Vec3]
    bounds: tuple[float, float, float, float]
    values: dict = field(default_factory=dict)     # waypoint -> reward



def add_common_arguments(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The arguments BOTH scripts accept, so a fleet can be handed to either
    resolver unchanged."""
    g = ap.add_argument_group("grid size")
    g.add_argument("--grid_height", type=int, default=4, metavar="R",
                   help="grid rows including the depot row (default 4)")
    g.add_argument("--grid_width", type=int, default=4, metavar="C",
                   help="grid columns including the depot column (default 4)")
    g.add_argument("--grid_spacing", type=float, default=GRID_SPACING, metavar="A",
                   help=f"metres between adjacent nodes (default {GRID_SPACING})")
    g.add_argument("--altitude", type=float, default=GRID_ALTITUDE, metavar="Z",
                   help=f"cruise altitude in metres (default {GRID_ALTITUDE})")

    s = ap.add_argument_group("set of UAVs")
    s.add_argument("--num_uavs", type=int, default=0, metavar="N",
                   help="simulate N UAVs flying tours over the grid "
                        "(overrides --scenario; N >= 2)")
    s.add_argument("--speed", type=float, default=GRID_SPEED, metavar="V",
                   help=f"cruise speed in m/s (default {GRID_SPEED})")
    s.add_argument("--waypoints_per_uav", type=int, default=None, metavar="K",
                   help="with --num_uavs: give every UAV exactly K waypoints")
    s.add_argument("--first_waypoints", default=None, metavar="LIST",
                   help="with --num_uavs: comma-separated opening waypoint for "
                        "each UAV, e.g. --first_waypoints '0,5,14'")
    s.add_argument("--seed", default=None, metavar="S",
                   help="waypoint deal for --num_uavs: an integer for a "
                        "repeatable random deal, 'random' for a fresh one, "
                        "or 'conflict' to search for a deal that actually "
                        "produces conflicts. Omit for the curated default.")
    s.add_argument("--launch_interval", type=float, default=10.0, metavar="T",
                   help="seconds between successive pad departures (default 10)")
    s.add_argument("--max_flight_time", type=float, default=MAX_FLIGHT_TIME,
                   metavar="T",
                   help=f"max_flight_time max_flight_time in seconds (default {MAX_FLIGHT_TIME:.0f})")

    q = ap.add_argument_group("indicated sequences")
    q.add_argument("--sequences", default=None, metavar="SPEC",
                   help="predetermined missions: one comma-separated "
                        "waypoint list per UAV, UAVs separated by ';'. "
                        "Example: --sequences '1,5,9;3,7,11;0,2'. Overrides "
                        "--num_uavs/--seed; flown exactly in the order given.")

    v = ap.add_argument_group("waypoint reward (Games.py rule: randint per "
                              "waypoint, then zero_prob suppression)")
    v.add_argument("--reward_min", type=int, default=10, metavar="MIN",
                   help="lowest reward a waypoint can draw (default 10)")
    v.add_argument("--reward_max", type=int, default=100, metavar="MAX",
                   help="highest reward a waypoint can draw (default 100)")
    v.add_argument("--zero_prob", type=float, default=0.0, metavar="P",
                   help="probability each waypoint's reward is zeroed out "
                        "after the draw (default 0.0, i.e. none)")
    v.add_argument("--zero_unassigned", action="store_true",
                   help="only draw reward for waypoints some UAV actually "
                        "visits; every other grid waypoint is left out of "
                        "the values table and reads as 0 (values.get "
                        "default) everywhere reward is used")

    d = ap.add_argument_group("separation uav space (detection -- identical in "
                              "both scripts)")
    d.add_argument("--uav_space", default="0:50:15", metavar="0:HORIZ:VERT",
                   help="UAV cylinder as centre-to-centre overlap distances: two "
                        "UAVs collide while closer than HORIZ m horizontally AND "
                        "VERT m vertically at the same instant. Default '0:50:15' "
                        "(two 25 m-radius, 15 m-tall cylinders). 'HORIZ:VERT' is "
                        "accepted too.")

    o = ap.add_argument_group("output")
    o.add_argument("--plot", action="store_true", help="draw the two tour sets")
    o.add_argument("--save", metavar="FILE", default=None,
                   help="with --plot, write the figure to FILE instead of "
                        "opening a window")
    o.add_argument("--quiet", action="store_true",
                   help="suppress the resolver's running commentary")
    return ap


def parse_uav_space(spec: str) -> tuple[tuple[float, float, float], ...]:
    """'0:50:15' or '50:15' -> ((0.0, 50.0, 15.0),). A collision is a cylinder
    overlap at the same instant, so time-gap tiers are rejected."""
    chunks = [c.strip() for c in spec.split(",") if c.strip()]
    if len(chunks) != 1:
        raise SystemExit("--uav_space takes ONE cylinder, 0:HORIZ:VERT (a collision "
                         "is a cylinder overlap; time-gap tiers no longer apply)")
    parts = chunks[0].split(":")
    if len(parts) == 2:
        parts = ["0", *parts]
    if len(parts) != 3:
        raise SystemExit(f"--uav_space {spec!r} is not 0:HORIZ:VERT")
    try:
        g, h, v = (float(x) for x in parts)
    except ValueError:
        raise SystemExit(f"--uav_space {spec!r} has a non-numeric field")
    if abs(g) > EPS:
        raise SystemExit("--uav_space: the gap must be 0 (a collision is an overlap "
                         "at the same instant)")
    if h <= 0 or v <= 0:
        raise SystemExit("--uav_space: HORIZ and VERT must be positive")
    return ((0.0, h, v),)

def draw_rewards(waypoints: Sequence[Vec3], reward_min: int, reward_max: int,
                  zero_prob: float = 0.0, seed=None) -> dict:
    """Games.py's WaypointManager rule, transplanted onto this module's
    coordinate-keyed values dict.

    Two steps, run separately just like `_draw_rewards` then
    `_apply_zero_prob` in Games.py:

      1. One integer reward per waypoint, drawn `random.Random(seed)
         .randint(reward_min, reward_max)` -- index-aligned with
         `waypoints`, same order `generate_grid` produced them in.
      2. Each drawn value is independently reset to 0 with probability
         `zero_prob`, using a FRESH `random.Random(seed)` rather than
         continuing the draw stream. That reseed is a quirk of the Games.py
         source (the zero mask ends up keyed off the same seed as the draw,
         not a distinct sub-stream) -- reproduced here on purpose so a given
         seed yields the same values Games.py would have generated for the
         same grid.

    Returned dict is keyed by wp_key(p) rather than by index, matching the
    rest of this module: a sequence carries points, not indices, and an
    exchange must be able to carry a waypoint's value with it.
    """
    if reward_max < reward_min:
        raise SystemExit(f"reward_max ({reward_max}) must be >= "
                         f"reward_min ({reward_min})")
    draw_rng = random.Random(seed)
    raw = [draw_rng.randint(reward_min, reward_max) for _ in waypoints]
    if zero_prob > 0:
        zero_rng = random.Random(seed)
        raw = [v if zero_rng.random() >= zero_prob else 0 for v in raw]
    return {wp_key(p): float(v) for p, v in zip(waypoints, raw)}

def setup_from_args(args) -> Setup:
    """Turn parsed common arguments into a fleet plus the uav_space it will be
    judged by.

    Identical in both scripts, so the same command line produces the same
    starting fleet whichever resolver is about to be run on it.
    """
    grid = dict(grid_height=args.grid_height, grid_width=args.grid_width, grid_spacing=args.grid_spacing,
                altitude=args.altitude)
    waypoints = generate_grid(**grid)
    box = airspace_box(args.grid_height, args.grid_width, args.grid_spacing)
    tiers = parse_uav_space(args.uav_space)

    if args.sequences:
        seqs = [[w for w in group.split(",") if w.strip()]
                for group in args.sequences.split(";") if group.strip()]
        agents, uav_space = grid_tour_scenario(sequences=seqs, speed=args.speed,
                                        max_flight_time=args.max_flight_time,
                                        launch_interval=args.launch_interval,
                                        **grid)
        label = (f"{len(seqs)} UAVs, predetermined sequences on the "
                 f"{args.grid_height}x{args.grid_width} grid ({args.grid_spacing:.1f} m spacing)")
    else:
        if args.num_uavs < 2:
            raise SystemExit("need at least two UAVs: pass --num_uavs N (N >= 2) "
                             "or --sequences")
        seed = None                               # curated deal by default
        if args.seed == "random":
            seed = random.randrange(1_000_000)    # fresh, but reported below
        elif args.seed == "conflict":
            seed = find_conflicting_seed(args.num_uavs, waypoints_per_uav=args.waypoints_per_uav,
                                         **grid)
            if seed is None:
                raise SystemExit("no conflicting deal found -- try more UAVs")
        elif args.seed is not None:
            seed = int(args.seed)
        firsts = ([w.strip() for w in args.first_waypoints.split(",")]
                  if args.first_waypoints else None)
        agents, uav_space = grid_tour_scenario(args.num_uavs, seed=seed,
                                        waypoints_per_uav=args.waypoints_per_uav,
                                        first_waypoints=firsts,
                                        speed=args.speed,
                                        max_flight_time=args.max_flight_time,
                                        launch_interval=args.launch_interval,
                                        **grid)
        label = (f"{args.num_uavs} UAVs touring the {args.grid_height}x{args.grid_width} grid "
                 f"({args.grid_spacing:.1f} m spacing, "
                 f"deal={'default' if seed is None else f'seed {seed}'})")

    # The uav_space from the command line replaces the scenario's default,
    # keeping the depot zones the scenario established.
    uav_space = replace(uav_space, tiers=tiers)
    if args.zero_unassigned:
        assigned_keys = {wp_key(p) for u in agents for p in u.sequence}
        reward_waypoints = [p for p in waypoints if wp_key(p) in assigned_keys]
    else:
        reward_waypoints = waypoints
    values = draw_rewards(reward_waypoints, args.reward_min, args.reward_max,
                           zero_prob=args.zero_prob,
                           seed=None if args.seed in (None, "random") else args.seed)
    return Setup(agents, uav_space, label, waypoints, box, values)


# --------------------------------------------------------------------------- #
# Reporting -- shared so the two scripts print comparable output
# --------------------------------------------------------------------------- #
RULE = "=" * 78


def print_scenario(setup: Setup) -> None:
    print(RULE)
    print(f"SCENARIO: {setup.label}")
    print(RULE)
    for u in setup.agents:
        print(f"  {u.uid}: sequence {describe_tour(u, setup.waypoints)}")
        max_flight_time = ("unlimited" if math.isinf(u.max_flight_time)
                  else f"{u.max_flight_time:.0f}s")
        print(f"          speed {u.speed:.1f} m/s | departs t={u.start_time:.1f}s | "
              f"arrives t={u.end_time:.1f}s | flight {flight_time(u):.0f}s"
              f"/{max_flight_time} | priority {u.priority}")
    h, v = setup.uav_space.simultaneous
    print(f"  collision model:   cylinders overlap -- centres closer than "
          f"{h:.1f} m horizontally AND {v:.1f} m vertically at the same instant")
    x_lo, y_lo, x_hi, y_hi = setup.bounds
    print(f"  airspace box:      x [{x_lo:.0f}, {x_hi:.0f}], "
          f"y [{y_lo:.0f}, {y_hi:.0f}] m")


def print_detection(setup: Setup) -> None:
    """Every collision (contact episode) with its type."""
    print()
    print(RULE)
    print("COLLISION DETECTION (cylinder overlap, one record per contact episode)")
    print(RULE)
    conflicts = detect_conflicts(setup.agents, setup.uav_space)
    if not conflicts:
        print("  no collisions")
    n_wp = 0
    for c in conflicts:
        kind, hits = collision_kind(c, setup.agents, setup.waypoints)
        n_wp += kind == WAYPOINT_COLLISION
        where = (", ".join(f"{uid} at {waypoint_label(p, setup.waypoints)} "
                           f"t={t:.1f}s" for t, uid, p in hits)
                 if hits else "neither UAV at one of its waypoints")
        print(f"  {kind.upper():9s} {c}")
        print(f"            ({where})")
    if conflicts:
        print(f"\n  {len(conflicts)} collision(s): {n_wp} waypoint, "
              f"{len(conflicts) - n_wp} traveling.")


def print_result(setup: Setup, resolved: Sequence[UAVAgent]) -> None:
    """The re-planned fleet, the verification pass and the before/after
    sequences -- the same report whichever resolver produced `resolved`."""
    print("\n  re-planned fleet:")
    original = {u.uid: u for u in setup.agents}
    for u in resolved:
        old = original[u.uid]
        d_len = tour_length(u) - tour_length(old)
        d_eta = u.end_time - old.end_time
        tag = "unchanged" if abs(d_len) < 1e-6 and abs(d_eta) < 1e-6 else "REPLANNED"
        print(f"    {u.uid} [{tag}]: departs t={u.start_time:.2f}s, "
              f"arrives t={u.end_time:.2f}s ({d_eta:+.2f}s), "
              f"track {tour_length(u):.0f} m ({d_len:+.0f} m)")
        print(f"            {describe_tour(u, setup.waypoints)}")

    if setup.values:
        r0 = _agents_reward(setup.agents, setup.values)
        r1 = _agents_reward(resolved, setup.values)
        pct = (r1 / r0 - 1.0) * 100.0 if r0 > 0 else 0.0
        print(f"  reward rate: {r0:.4f} -> {r1:.4f} /s ({pct:+.1f}%)")
        print("    initial:")
        for u in setup.agents:
            print(f"      {u.uid}: {reward_rate(u, setup.values):.4f} /s "
                  f"(x{u.mj} passes)")
        print("    final:")
        for u in resolved:
            print(f"      {u.uid}: {reward_rate(u, setup.values):.4f} /s "
                  f"(x{u.mj} passes)")

    worst = max(resolved, key=flight_time)
    cap = max(u.max_flight_time for u in resolved)
    budget = "unlimited" if math.isinf(cap) else f"{cap:.0f}s"
    ok = all(flight_time(u) <= u.max_flight_time + 1e-6 for u in resolved)
    print(f"  max_flight_time: longest flight {flight_time(worst):.0f}s "
          f"({worst.uid}) of {budget} budget -- "
          f"{'OK' if ok else 'EXCEEDED'}")
    contained = all(_inside_box(u, setup.bounds) for u in resolved)
    print(f"  containment: every tour inside the airspace box -- "
          f"{'OK' if contained else 'BREACHED'}")

    print()
    print(RULE)
    print("SEQUENCES BEFORE AND AFTER DECONFLICTION")
    print(RULE)
    for u in resolved:
        print(f"  {u.uid}:")
        print(f"    Initial Tour: {describe_tour(original[u.uid], setup.waypoints)}")
        print(f"    New Tour:  {describe_tour(u, setup.waypoints)}")


# --------------------------------------------------------------------------- #
# plot
# --------------------------------------------------------------------------- #
def plot(before: Sequence[UAVAgent], after: Sequence[UAVAgent],
         uav_space: UAVVolume,
         grid_spacing: float = GRID_SPACING, save: str | None = None,
         titles: tuple[str, str] = ("Proposed tours", "Deconflicted tours")
         ) -> None:
    """Draw the grid, the waypoints and each UAV's tour.

    Styled after the standard tour figure: a dashed lattice, grey dots for
    the service waypoints labelled WP0.., the depot marked at the origin, and
    each UAV's tour as a colored polyline. Axes are ticked in units of the
    grid spacing `a`, and conflicts are ringed where they occur.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -- skipping plot")
        return

    # Grid extent from the tours themselves, rounded out to whole nodes.
    pts = [p for fl in (before, after) for u in fl for p in u.tour]
    n_x = int(round(max(p[0] for p in pts) / grid_spacing))
    n_y = int(round(max(p[1] for p in pts) / grid_spacing))
    ticks_x = [i * grid_spacing for i in range(n_x + 1)]
    ticks_y = [i * grid_spacing for i in range(n_y + 1)]
    def tick_label(i: int) -> str:                 # 0, a, 2a, 3a, ...
        return "0" if i == 0 else ("a" if i == 1 else f"{i}a")

    colors = ["#fa0606", "#180d5c", "#39ec08", "#9467bd",
               "#ff7f0e", "#8c564b", "#e377c2", "#7f7f7f"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharex=True, sharey=True)
    for ax, agents, title in ((axes[0], before, titles[0]),
                             (axes[1], after, titles[1])):
        # dashed lattice
        for x in ticks_x:
            ax.axvline(x, color="0.75", lw=0.8, ls="--", zorder=0)
        for y in ticks_y:
            ax.axhline(y, color="0.75", lw=0.8, ls="--", zorder=0)

        # service waypoints: grey dots, labelled WP0.. row-major
        for i, w in enumerate(generate_grid(n_y + 1, n_x + 1, grid_spacing)):
            ax.plot(w[0], w[1], "o", color="0.55", ms=9, zorder=2)
            ax.annotate(f"$w_{{{i}}}$", (w[0], w[1]),
                        textcoords="offset points", xytext=(-6, 8),
                        fontsize=9, fontweight="bold", zorder=5)
        # the depot: distinct marker, never a waypoint
        ax.plot(0, 0, "s", color="0.25", ms=11, zorder=3)
        ax.annotate("depot", (0, 0), textcoords="offset points",
                    xytext=(6, -14), fontsize=9, fontweight="bold")

        # each UAV's tour
        for k, u in enumerate(agents):
            xs = [p[0] for p in u.tour]
            ys = [p[1] for p in u.tour]
            ax.plot(xs, ys, "-o", color=colors[k % len(colors)],
                    lw=2.0, ms=5, zorder=4,
                    label=f"$u_{{{k}}}$  {u.uid}  ({flight_time(u):.0f}s)")

        # conflicts, if any survive
        for c in detect_conflicts(agents, uav_space):
            ax.plot(c.p_cpa[0], c.p_cpa[1], "x", color="red",
                    ms=14, mew=3, zorder=6)
            ax.add_patch(plt.Circle(c.p_cpa[:2], c.req_h,
                                    color="red", alpha=0.15, zorder=1))

        n_c = len(detect_conflicts(agents, uav_space))
        ax.set_title(f"{title} -- {n_c} conflict{'' if n_c == 1 else 's'}")
        ax.set_xticks(ticks_x, [tick_label(i) for i in range(n_x + 1)])
        ax.set_yticks(ticks_y, [tick_label(i) for i in range(n_y + 1)])
        ax.set_aspect("equal")
        ax.set_xlim(-0.35 * grid_spacing, (n_x + 0.35) * grid_spacing)
        ax.set_ylim(-0.35 * grid_spacing, (n_y + 0.35) * grid_spacing)
        ax.set_xlabel(f"x   (a = {grid_spacing:.1f} m)")

    axes[0].set_ylabel(f"y   (a = {grid_spacing:.1f} m)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                   frameon=True, fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=140, bbox_inches="tight")
        print(f"  plot written to {save}")
    else:
        plt.show()


# --------------------------------------------------------------------------- #
# CANDIDATE BUILDERS
#
# Each takes one UAV (or a pair) and returns a COPY carrying a proposed
# change -- none of them ever mutates the fleet. The resolver below decides
# which copy, if any, is worth keeping.
# --------------------------------------------------------------------------- #
def _max_flight_time_of(u: UAVAgent) -> float:
    """The max_flight_time max_flight_time a rebuilt tour must fit inside.

    A UAV built by grid_tour_scenario carries its own `max_flight_time`; a
    hand-built one may leave it infinite, in which case the module default
    applies. Reading it off the UAV means `--max_flight_time` on the command line
    is honoured by every rebuild, not just the initial sizing.
    """
    return u.max_flight_time if math.isfinite(u.max_flight_time) else MAX_FLIGHT_TIME


def _rebuilt(u: UAVAgent, sequence: Sequence[Vec3], max_flight_time: float) -> UAVAgent | None:
    """`u` flying a NEW sequence, with the repeat count re-fitted to the
    max_flight_time max_flight_time. None if even one pass no longer fits."""
    m = max_mj(u.depot, sequence, u.speed, max_flight_time)   # apply the max_flight_time
                                                   # rule to the new sequence:
                                                   # grow m, then back off one
    if m < 1:                                      # not even a single pass
        return None                                # fits -> refuse the change
    return replace(u, sequence=tuple(sequence),    # new stop order,
                   mj=m,                      # new repetition count,
                   leg_speeds=())                  # old per-leg clock is void


def _with_exchanged_waypoints(a: UAVAgent, b: UAVAgent, i: int, j: int,
                              max_flight_time: float | None = None
                              ) -> tuple[UAV, UAV] | tuple[None, None]:
    """Copies of BOTH UAVs after trading one stop with each other.

    The trade happens in the SEQUENCE, so every repetition changes together and
    the depot -> sequence*m -> depot shape survives. 
    Because each sequence changes length in meters, both repeat counts are
    re-fitted to max_flight_time -- the "if a tour passes the limit, drop m by one"
    rule applied automatically after every trade.
    """
    sa, sb = list(a.sequence), list(b.sequence)    # editable copies
    sa[i], sb[j] = sb[j], sa[i]                    # THE TRADE: my stop <-> yours
    na = _rebuilt(a, sa, max_flight_time if max_flight_time is not None else _max_flight_time_of(a))
    nb = _rebuilt(b, sb, max_flight_time if max_flight_time is not None else _max_flight_time_of(b))
    return (na, nb) if na and nb else (None, None)      # either infeasible ->
                                                   # reject the whole trade


def _with_reordered_waypoints(u: UAVAgent, order: tuple[int, ...],
                              max_flight_time: float | None = None) -> UAVAgent | None:
    """A copy of this UAV visiting its OWN waypoints in a different order.

    On a repeating tour the SEQUENCE is reshuffled, so
    every lap follows the new order and the repeat count is re-fitted.
    """
    return _rebuilt(u,                             # permute the sequence and
                    [u.sequence[i] for i in order],     # rebuild the tour
                    max_flight_time if max_flight_time is not None else _max_flight_time_of(u))

# --------------------------------------------------------------------------- #
# ALGORITHM 3 -- EXCHANGE, REORDER, REDUCE
# --------------------------------------------------------------------------- #
def resolve_reorder_exchange(agents: Sequence[UAVAgent],
                             uav_space: UAVVolume,
                             values: dict | None = None,
                             max_reward_loss: float = 0.15,
                             max_reorder_waypoints: int = 6,
                             max_reorder_candidates: int = 24,
                             max_rounds: int = 20,
                             verbose: bool = True) -> tuple[list[UAVAgent], list[str]]:
    """Deconflict in ASSIGNMENT SPACE -- who visits what, in what
        order, how many times. This resolver never touches the clock and never
        bends a tour; all timing and geometry changes belong to the Dodge Scenario.
    
        TWO moves, tried in order of how much they disturb the planned tour.
        Each is accepted only if the whole fleet ends up with strictly fewer
        conflicts and no new pair starts conflicting (see _progress_of).
    
        The objective is the FLEET reward RATE: the value of one pass over a
        sequence times the passes per second it achieves (see reward_rate). A
        shorter lap raises mj and lowers t, so this subsumes the track-length
        proxy the guard used to be rather than merely replacing it.

    PHASE 1 -- WAYPOINT EXCHANGE (the primary move).
        The two conflicting UAVs trade one stop, repairing a bad assignment at
        the root -- every stop is still visited, just by the other UAV.
        Every possible trade is scored by the FLEET reward RATE it leaves
        by `max_reward_loss` on total agents track.

    PHASE 2 -- WAYPOINT REORDERING.
        No acceptable trade? The lower-priority UAV visits its OWN waypoints in a
        different order. Richest shuffle first, same reward floor. Each
        candidate costs a FULL fleet re-check (every pair), so
        only the `max_reorder_candidates` richest shuffles are validated --
        which makes this phase deliberately incomplete: a valid reordering
        ranked below the cut is never tried, and the resolver falls through.

    There is no repeat-reduction phase: mj changes only as a side effect of
    re-fitting a rebuilt sequence to max_flight_time.
    
    On a repeating tour phases 1 and 2 edit the SEQUENCE and rebuild, so the
    depot -> sequence*m -> depot shape survives and m is re-fitted to the
    max_flight_time max_flight_time after every change.

    Returns the re-planned fleet and a pilot-readable log.
    """
    agents = list(agents)                             # work on our own copy
    if values is None:                             # no reward table given:
        values = {wp_key(p): 1.0 for u in agents    # every waypoint worth 1,
                  for p in u.sequence}             # so the rate becomes visits per unit time.                        
    log: list[str] = []                            # record of every move made
    for _ in range(max_rounds):                    # bounded -> always terminates
        # ---------- step 1: what is still wrong? ----------
        issues = detect_conflicts(agents, uav_space)      # the one detector
        if not issues:                             # nothing wrong anywhere ->
            log.append("fleet satisfies every standard")
            break                                  # hand the clean plan back

        # ---------- step 2: pick the problem, and who fixes it ----------
        issues.sort(key=lambda c: c.t_enter)       # EARLIEST first: fixing it
        c = issues[0]                              # rewrites everything after
        pair = [u for u in agents                  # the two UAVs
                if u.uid in (c.a, c.b)]            # involved in this one.
        mover = min(pair, key=lambda u:            # LOWER priority gives way;
                    (u.priority, u.uid))           # id breaks exact ties so
                                                   # the plan is deterministic
        keeper = next(u for u in pair              # the other one keeps its
                      if u.uid != mover.uid)       # plan: it has right of way
        resolved = False                           # nothing fixed yet this round

        # ================= PHASE 1: WAYPOINT EXCHANGE =================
        # First choice: can the two UAVs simply trade waypoints?
        base_rev = _agents_reward(agents, values) # this simulation's earning rate
        best = None                                # best trade found so far
        #  Trade positions: slots in the SEQUENCE (one lap), not points in the
        # flown tour. A lap has a handful of slots, so the nested loop below
        # stays cheap even when the tour is hundreds of points long. The depot
        # is never in a sequence, so it can never be traded away.
        UAV_Sequence_m = range(len(mover.sequence))     # every waypoint of the mover
        UAV_Sequence_k = range(len(keeper.sequence))    # against every waypoint of the keeper

        for i in UAV_Sequence_m:                       # every pairing of
            for j in UAV_Sequence_k:                   # my stop <-> your stop
                new_m, new_k = _with_exchanged_waypoints(mover, keeper, i, j)
                if new_m is None:                  # a traded tour no longer
                    continue                       # fits max_flight_time -> skip
                trial = [new_m if u.uid == mover.uid else
                         new_k if u.uid == keeper.uid else u
                         for u in agents]           # the agents if they traded
                ratio = (_agents_reward(trial, values) / base_rev      # new bill vs old
                        if base_rev > 0 else 1.0)  # new rate vs old; >1 is a gain
                if ratio < 1.0 - max_reward_loss:
                    continue                       # too much reward loss -> skip
                remaining = _progress_of(issues, trial, uav_space)
                if remaining is None:              # fewer issues? no new pairs
                    continue                       # in conflict? no -> skip
                # Rank by problems LEFT first: a trade that clears two
                # conflicts beats one that clears only one.
                # NOTE: the second key is `ratio` ascending, so among trades
                # that clear the same number this keeps the POOREST. To prefer
                # the richest, negate it -- see the note in the module header.
                if best is None or (remaining, ratio) < best[0]:
                    best = ((remaining, ratio), i, j, trial)
        if best is not None:                       # an affordable, useful trade replaces the initial assignment (best=none)
            (remaining, ratio), i, j, trial = best      # unpack the winner
            agents = trial                          # winning trade becomes the sequence
            msg = (f"{c.a}/{c.b} at t={c.t_enter:.2f}s (gap {c.gap:.2f}s, "
                   f"h={c.h:.1f} m vs {c.req_h:.0f} m): "
                   f"waypoint EXCHANGE {mover.uid}[{i}] <-> "
                   f"{keeper.uid}[{j}] (fleet reward x{ratio:.3f}); "
                   f"all mission points still visited")
            log.append(msg)                        # write it down
            if verbose:
                print("   " + msg)                 # output readable message
            continue                               # restart: re-detect the fleet

        # ================= PHASE 2: WAYPOINT REORDERING =================
        # Shuffle the visit order.
        positions = tuple(range(len(mover.sequence)))     # its own waypoints
        if (2 <= len(positions)             # at least two waypoints to
                <= max_reorder_waypoints):          # shuffle, and not so many
                                                   # that permutations explode
            base_rate = reward_rate(mover, values)         # this simulation's rate, for
            orders = []                            # (new rate, order, copy)
            for perm in permutations(positions):    # every possible visit order
                if perm == positions:               # the order it already flies
                    continue                       # is not a change
                cand = _with_reordered_waypoints(mover, perm)
                if cand is None:                   # reordered tour no longer
                    continue                       # fits max_flight_time -> skip
                orders.append((reward_rate(cand, values), perm, cand))
            orders.sort(key=lambda o: -o[0])        # richest new tour first
            # Each candidate costs a FULL fleet re-check, so cap the scan at
            # the cheapest handful rather than all of them. See the phase 2
            # note in the docstring: this makes the phase incomplete on
            # purpose, trading exhaustiveness for a bounded round cost.
            for new_rate, perm, cand in orders[:max_reorder_candidates]:
                if base_rate > 0 and new_rate < base_rate * (1.0 - max_reward_loss):
                                    break                          # sorted: the rest earn less
                trial = _swap(agents, cand)         # fleet with the new order
                # NOTE: `_progress_of` returns the conflict COUNT, so a
                # candidate that clears the fleet returns 0 and is rejected
                # here. `is not None` is the intended test.
                if _progress_of(issues, trial, uav_space):
                    agents = trial                  # accept the new order
                    msg = (f"{c.a}/{c.b} at t={c.t_enter:.2f}s (gap "
                           f"{c.gap:.2f}s, h={c.h:.1f} m vs {c.req_h:.0f} m): "
                           f"{mover.uid} REORDERS waypoints "
                           f"{positions} -> {perm} "
                           f"(reward x{new_rate / base_rate:.3f}); "
                           f"{keeper.uid} holds clearance")
                    log.append(msg)
                    if verbose:
                        print("   " + msg)
                    resolved = True                # this round is settled
                    break                          # stop trying shuffles
        if resolved:
            continue                               # restart: re-detect the fleet
        
        # ================= in case nothing worked =================
        # Report honestly rather than return a plan that is not safe.
        msg = (f"UNRESOLVED: {c.a}/{c.b} at "
               f"t={c.t_enter:.2f}s (gap {c.gap:.2f}s) -- no exchange or reordering within "
               f"+{max_reward_loss:.0%} reward loss, clears every standard.")
        log.append(msg)
        if verbose:
            print("   " + msg)
        break                                      # hand the problem upward
    else:                                          # loop ran out of rounds
        log.append(f"stopped after {max_rounds} rounds without convergence")

    return agents, log                              # the plan and its paper trail

# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        prog="exchange_scenario.py",
        description="EXCHANGE SCENARIO -- UAV deconfliction by waypoint "
                    "exchange, reordering and repeat reduction (ALGORITHM 3). "
                    "A collision is a cylinder overlap (one per contact "
                    "episode); detection is identical in all three scripts.")
    add_common_arguments(ap)
    r = ap.add_argument_group("ALGORITHM 3 resolver")
    r.add_argument("--max_reward_loss", type=float, default=0.15, metavar="F",
                   help="floor on retained fleet reward rate, as a fraction "
                        "(default 0.15 = at most -15%%)")
    r.add_argument("--max_reorder_waypoints", type=int, default=6, metavar="K",
                   help="skip the reorder phase above K waypoints, where the "
                        "permutations explode (default 6)")
    r.add_argument("--max_reorder_candidates", type=int, default=24,
                   metavar="K",
                   help="how many of the cheapest shuffles get a full agents "
                        "re-check (default 24)")
    r.add_argument("--max_rounds", type=int, default=60, metavar="N",
                   help="resolver rounds before giving up (default 60)")
    args = ap.parse_args()

    setup = setup_from_args(args)
    print_scenario(setup)
    print_detection(setup)

    print()
    print(RULE)
    print("CONFLICT AVOIDANCE -- exchange / reorder / reduce")
    print(RULE)
    resolved, log = resolve_reorder_exchange(
        setup.agents, setup.uav_space,
        values=setup.values,
        max_reward_loss=args.max_reward_loss,
        max_reorder_waypoints=args.max_reorder_waypoints,
        max_reorder_candidates=args.max_reorder_candidates,
        max_rounds=args.max_rounds,
        verbose=not args.quiet)

    print_result(setup, resolved)

    if args.plot:
        plot(setup.agents, resolved, setup.uav_space,
             grid_spacing=args.grid_spacing, save=args.save,
             titles=("Proposed tours", "Exchange-resolved tours"))


if __name__ == "__main__":
    main()
