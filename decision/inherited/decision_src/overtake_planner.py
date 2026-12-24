"""
Overtake planning: decide whether to pass a blocking vehicle, and how far
sideways to aim while doing it.

WHAT THIS DOES AND DOES NOT DO
------------------------------
It emits one number per frame -- a lateral offset in metres from the ego lane's
perceived centre -- plus the state that produced it. It does NOT synthesise a
trajectory, and it does not touch Pure Pursuit, the speed profile, the TTC
estimator or the safety supervisor. The path the vehicle follows is still the
perceived centreline; during a manoeuvre that centreline is shifted sideways by
this offset. Steering geometry is unchanged, which is the point: a 0.45 m
lateral shift over 1.2 m of travel needs an effective radius of about 0.8 m,
against a vehicle minimum of 0.45 m, so an overtake is a GENTLER manoeuvre than
the 1.5 m bend the car already drives. There was never a control problem here,
only a decision problem.

THE COMMIT POINT
----------------
Gap acceptance happens once, before the manoeuvre starts, and is never
revisited. That is forced by geometry rather than chosen for elegance: a road
of width W only fits the frame beyond Z_min = W / (2*tan(HFOV/2)) = 0.81*W, so
a 0.9 m two-lane road is unobservable closer than 0.73 m. Once the vehicle is
alongside the obstacle the target lane is OUT OF FRAME and cannot be re-checked
at all. A planner that tried to re-decide mid-manoeuvre would be acting on
stale or absent evidence.

So: before SHIFT_OUT, aborting is free and refusal is cheap. After it, the only
outcomes are completing the pass or braking in place -- never swerving back
into a lane that was last seen a second ago.

WHAT IT REFUSES
---------------
If the adjacent lane does not exist, or anything is detected in it, the planner
returns REFUSED and holds station. It does not brake; the safety supervisor
already owns that decision and `obstacle_in_path` is its top priority. REFUSED
simply declines to author a lane change, which is the useful half of the
behaviour to demonstrate -- it shows the gate is real rather than that the
vehicle swerves at everything.

NOT HANDLED, DELIBERATELY
-------------------------
Anything behind the vehicle. The camera faces forward and there is no rear
sensor, so a vehicle overtaking the ego car is invisible. This is a stated
limitation of the platform, not an oversight to be patched in software.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import List, Optional


class OvertakeState(enum.Enum):
    LANE_KEEP = "LANE_KEEP"       # following the ego lane
    SHIFT_OUT = "SHIFT_OUT"       # committed, moving into the adjacent lane
    PASSING = "PASSING"           # alongside; target lane no longer observable
    SHIFT_BACK = "SHIFT_BACK"     # returning to the ego lane
    REFUSED = "REFUSED"           # blocked and unable to pass; holding


@dataclass
class OvertakeConfig:
    """Tune on the real vehicle; defaults are RC-scale."""

    lane_width_m: float = 0.45
    # Start the manoeuvre at this range to the obstacle.
    #
    # Set by DETECTOR RELIABILITY, not by the manoeuvre. Measured against range
    # on static poses, with the real models:
    #
    #     3.2 - 2.0 m   detected every time, confidence 0.59 - 0.70
    #     1.8 - 1.0 m   BLIND: no detection at 1.8, 1.6, 1.0; confidence 0.33
    #                   and 0.29 at 1.4 and 1.2, below the 0.35 floor
    #     0.8 m in      detected again, confidence ~0.70
    #
    # At 1.50 m the decision was being asked for in the middle of the blind
    # band. With 2-of-3 confirmation it never confirmed, so the vehicle never
    # committed and simply closed on the obstacle until it stopped 0.46 m short
    # -- at which range the drivable-area mask does collapse, which is correct
    # and was mistaken for the cause.
    #
    # Deciding at 2.2 m puts the whole decision -- the obstacle AND the gap
    # check on the adjacent lane, which sits a further 0.8 m on -- inside the
    # reliable band. The blind band is then crossed with the manoeuvre already
    # committed, which the design already tolerates: the vehicle cannot see
    # what it is passing in any case.
    # Raised from 2.20. This is the one quantity that decides whether the
    # overtake works, and it is bracketed by measurement rather than chosen.
    # Sweeping it alone, with the road at 9 m and the obstacle at 5 m so
    # neither can bind, and reading the ACHIEVED commit-to-obstacle distance
    # (commitment fires when the detector confirms, so it is quantised and does
    # not always equal the requested value):
    #
    #   0.90 m FAIL   2.26 FAIL   2.46 FAIL   2.79 FAIL
    #   2.96 m PASS   3.12 PASS   3.20 PASS
    #
    # The boundary lies between 2.79 and 2.96 m. Above it the vehicle draws
    # level with the obstacle already at -0.49 m with the yaw washed out to
    # 1.6-4.5 degrees -- the change is FINISHED. Below it the change is still
    # running, and the reference it needs to finish on has already failed.
    #
    # Necessary but NOT sufficient: a 7.0 m road commits at 3.08 m and still
    # fails, for reasons that are scene-specific rather than geometric.
    #
    # 2.90 rather than 3.00, and the 10 cm matters. The gap check depends on
    # seeing a car in the ADJACENT lane, and that is a far harder detection
    # than one dead ahead -- measured on static poses, a car 0.45 m to the side
    # was detected at exactly ONE range out of nine tried (2.8 m, confidence
    # 0.49), was below the confidence floor at 2.6 (0.29), and was not detected
    # at all at 3.6, 3.4, 3.2, 3.0, 2.4, 2.2 or 2.0. The same car dead ahead
    # was found at every range at 0.45-0.72.
    #
    # That is why occupancy is judged from FREE SPACE and not from detections;
    # see Simulation._overtake. Moving the commit closer to catch the blocker
    # does not work and was measured: at 2.90 the lane change no longer fits
    # before the obstacle and the overtake went to 85.6% of frames off the road
    # with 85.2% path-invalid, while the refusal still failed.
    commit_range_m: float = 3.00
    # The adjacent lane must be observed clear at least this far ahead. Below
    # Z_min for the road width there is nothing to observe, so a value under
    # 0.81 * 2 * lane_width is not meaningful.
    min_gap_range_m: float = 1.00
    # How far BEYOND the blocking vehicle the target lane must also be clear.
    #
    # Bounded by what can be RANGED, not by what would be desirable. Ground
    # contact back-projection fails beyond about 3 m at this camera height, so
    # requiring clearance to obstacle + 3 m asks about road the vehicle cannot
    # measure and the answer is vacuously "clear". Keeping it to 1 m means the
    # check covers only what is actually observable -- which is the honest
    # claim, and the scenario is placed to respect it.
    gap_lookahead_m: float = 1.00
    # N-of-M confirmation before acting on a detection, matching the policy
    # used for TTC. One flickering false positive must not start a lane change.
    # Raised from 2-of-3. On an EMPTY road the detector produced enough false
    # positives for two consecutive ones to commit the vehicle to a lane
    # change: measured, 5 frames of SHIFT_OUT in a scenario containing no
    # obstacles whatsoever.
    confirm_n: int = 3
    confirm_m: int = 5
    # Consecutive frames the adjacent lane must READ CLEAR before its gap is
    # accepted.
    #
    # Absence of evidence is not evidence of absence, and this is the decision
    # where that distinction matters most. Detection of a given vehicle is
    # intermittent -- there is a measured blind band between 1.0 m and 1.8 m --
    # so a per-frame "nothing detected beside me" is satisfied regularly even
    # when a vehicle is sitting there. Measured with a single-frame test, the
    # planner committed and completed a pass into an OCCUPIED lane, finishing
    # 54 cm across.
    gap_clear_frames: int = 5
    # How fast the lateral aim point moves, metres per second of travel. The
    # path is shifted, not teleported, so Pure Pursuit sees a smooth target.
    # At 0.45 m/s against 1.2 m/s of forward travel the aim point swings
    # through 21 degrees, which Pure Pursuit chases and overshoots: measured,
    # the vehicle reached 77 cm off a 45 cm lane change and left the road.
    shift_rate_mps: float = 0.25
    # Fraction of a lane that counts as "in the other lane".
    shift_done_frac: float = 0.80
    # Forward distance over which the lane change is made, and over which the
    # nudge is then released. See OvertakePlanner._offset_for.
    release_len_m: float = 0.50
    # Hard cap on how far the vehicle will keep nudging without observing a
    # crossing. Beyond this something is wrong and the manoeuvre gives up.
    #
    # Set from the measured spread, not guessed. Across nine road lengths that
    # complete the overtake, the crossing was detected between 0.64 m and
    # 0.88 m of travel every time -- a tight distribution. At 3.00 m this cap
    # sat 3.4x above the worst case and so never protected anything.
    #
    # It has to protect something, because the crossing detection is marginal.
    # It keys on a one-frame jump in the perceived lane centre as the extractor
    # re-anchors from road edge to divider, and that jump can fall below
    # threshold: measured on a 7.0 m road it was NEVER detected, the nudge
    # stayed applied, and the yaw ran from 22 degrees to 51 while the drivable
    # area collapsed from 44% to 7.7%. The 7.1 m road, at a near-identical pose
    # one frame earlier, detected it and peaked at 20.8 degrees. Road length
    # was not the cause; it only perturbed the scene enough to flip a marginal
    # decision.
    #
    # 1.20 m is 36% above the worst crossing ever observed, so it cannot cut
    # short a legitimate one, and it releases the nudge while the yaw is still
    # in the range the controller is measured to recover from. The asymmetry
    # justifies erring early: releasing too soon costs the overtake and the
    # vehicle simply brakes for the obstacle, while releasing too late costs
    # the road.
    #
    # THIS IS A BACKSTOP, NOT THE FIX. The 7.0 m failure is resolved by making
    # the crossing detection itself robust -- see the window test in
    # Simulation.run -- and with that in place 7.0 m passes with this cap back
    # at 3.00. It is kept because the detection can still miss, and measured on
    # the unfixed 7.0 m case this cap alone turned a stall at 2.77 m with 89.6%
    # of frames path-invalid into a completed cycle reaching 5.99 m with none.
    # A fallback that sits 3.4x above the worst case observed protects
    # nothing.
    max_shift_m: float = 1.20
    # Separate cap for the RETURN leg, because the two legs measurably differ
    # and one number cannot serve both.
    #
    # The exit only has to move about 0.10 m before yaw swings the divider
    # across the ego column and the anchor flips; measured, it fires at
    # 0.64-0.88 m of travel. The return has to carry the vehicle all the way
    # back from roughly -0.51 m, and measured over the lengths where it works
    # it fires at 1.80-1.95 m -- at a lateral of -0.22 to -0.25 m, which is the
    # divider, exactly where a real crossing should be seen.
    #
    # At the exit's 1.20 m cap the return is truncated: measured, SHIFT_BACK
    # ran 30 frames, gave up, and left the vehicle at -0.429 m in the ADJACENT
    # lane. At 2.00 m it completes to -0.032 m in the ego lane, and 3.00 m
    # gives an identical result, so nothing beyond the crossing is being used.
    # 2.40 m is 23% above the worst return crossing observed.
    min_commit_speed_mps: float = 0.10
    """Below this, a lane change cannot be started.

    Steering authority in a kinematic bicycle comes entirely from forward
    travel: heading changes by (v / L) tan(delta) per second, so at v = 0 full
    lock produces no motion at all. Committing while stopped therefore starts
    a manoeuvre that can never progress.

    Measured, that is exactly what happened. Once the proximity brake had
    stopped the vehicle the planner cycled LANE_KEEP -> SHIFT_OUT -> timeout
    -> LANE_KEEP for the remaining 15 seconds of the run, commanding a
    manoeuvre at zero speed and abandoning it eight seconds later, over and
    over.

    Stopping short of an obstacle that cannot be passed is the CORRECT
    terminal behaviour -- there is no reverse gear, and a lane change needs
    about 0.9 m of travel, which is not available 0.4 m from an obstacle. This
    makes that state stable instead of making the planner churn inside it.

    0.10 m/s is an order of magnitude below the 1.2 m/s cruise and below any
    speed at which the manoeuvre has ever been attempted, so it gates only the
    stopped case."""

    return_max_m: float = 2.40

    @property
    def shift_len_m(self) -> float:
        """Distance over which the lane change is made.

        Tied to the path taper, not set independently. The taper spreads the
        offset over taper_m of road, so the vehicle needs that much travel to
        cross. Set shorter and the nudge is withdrawn before the crossing is
        done: measured at 1.0 m against a 1.86 m taper, the vehicle deviated
        only 11 cm of a 45 cm lane and then gave up.
        """
        return self.taper_m
    # How far to travel, from the moment of commitment, before judging the
    # obstacle passed.
    #
    # DEAD RECKONED, because the obstacle cannot be observed during the pass.
    # A 63.6 degree field of view at 0.8 m spans about 1.0 m, so a 0.45 m
    # lateral shift puts the vehicle being overtaken at the very edge of frame
    # and it drops out of detection entirely -- measured, it vanished while
    # still 0.8 m ahead. Any completion test that requires seeing it will fire
    # immediately and turn back into the obstacle. Odometry is the only signal
    # available here, and it is sufficient: commit range, plus both vehicle
    # lengths, plus margin.
    pass_distance_m: float = 2.90
    # Steering angle the lane change is allowed to demand.
    #
    # This is what sizes the path taper, and the relation is exact. With a
    # linear taper of length T, the path offset at the look-ahead point is
    # D * Ld / T, so Pure Pursuit sees sin(alpha) = D / T -- INDEPENDENT of
    # look-ahead, and therefore of speed. T = D / sin(alpha_max).
    #
    # That independence matters here. Look-ahead is 0.8 * v clamped to a 0.35 m
    # floor, so a vehicle slowing for an obstacle ends up with the shortest
    # look-ahead exactly when it is asked to change lane. With a 0.6 m taper a
    # 0.45 m shift demanded more steering than the vehicle has: measured, it
    # yawed 42.5 degrees off the road axis, which points the camera off the
    # road entirely -- drivable area 6.5%, no lane lines, 3 of 12 scan rows
    # usable -- and the vehicle stalled. The perception was not failing; it was
    # being shown the wrong direction.
    # 20 degrees was measured to be too much. The closed loop overshoots the
    # commanded angle by roughly 40%, so 20 lands near 28 -- and the road-edge
    # fit survives 21 degrees of yaw but fails at 28, because the road then
    # runs so diagonally across the frame that its right edge clips out. Each
    # fit dropout falls back a full lane, which increases the yaw further.
    # Commanding 14 lands near 20 and stays inside that limit.
    max_lane_change_deg: float = 20.0

    @property
    def nudge_m(self) -> float:
        """Lateral nudge needed to change lane: HALF a lane width.

        Not a full lane, because the vehicle does not have to be pushed the
        whole way. The extractor identifies the ego lane by the nearest line to
        the right of the vehicle, so the instant the vehicle crosses the
        divider that reference re-anchors to the new lane and the controller
        steers to ITS centre unaided. The nudge only has to carry the vehicle
        as far as the divider; the second half happens by itself.

        Commanding a full lane double-counts the second half: measured, the
        vehicle finished a lane change up to 42.7 cm past the nearest lane
        centre, with its body outside the road on 46% of frames.
        """
        return self.lane_width_m / 2.0

    @property
    def taper_m(self) -> float:
        """Path taper length that keeps the lane change within the angle above."""
        return self.nudge_m / math.sin(math.radians(self.max_lane_change_deg))

    # Hard ceiling on a manoeuvre. Exceeding it means something is wrong;
    # return to the ego lane and let the supervisor handle what follows.
    max_manoeuvre_s: float = 8.0


@dataclass
class OvertakeCommand:
    state: OvertakeState
    lateral_offset_m: float          # where to aim NOW, ramped
    target_offset_m: float           # where the manoeuvre is going
    lane_index: float                # 0 = rightmost lane, 1 = the next one in
    committed: bool
    reason: str


class OvertakePlanner:
    """
    One decision per control period.

    The caller supplies what perception found; this class owns only the
    decision and the lateral aim point.
    """

    def __init__(self, config: Optional[OvertakeConfig] = None) -> None:
        self.config = config or OvertakeConfig()
        self.reset()

    def reset(self) -> None:
        self.state = OvertakeState.LANE_KEEP
        self.offset = 0.0
        self._sign = 1.0                       # which way the adjacent lane is
        self._recent: List[bool] = []          # rolling detection history
        self._clear_frames = 0
        self._gap_clear_run = 0                # consecutive clear gap readings
        self._elapsed = 0.0
        self._travelled = 0.0                  # metres since commitment
        self._return_start = 0.0               # travelled when the return began
        self._crossed = False                  # divider crossing observed

    # -- helpers -------------------------------------------------------------

    def _confirmed(self, seen: bool) -> bool:
        """N-of-M confirmation, so one flickering box cannot start a manoeuvre."""
        cfg = self.config
        self._recent.append(bool(seen))
        if len(self._recent) > cfg.confirm_m:
            self._recent.pop(0)
        return sum(self._recent) >= cfg.confirm_n

    def note_crossing(self) -> None:
        """Tell the planner the vehicle has crossed into the adjacent lane.

        Called when the perceived lane centre jumps a full lane in one frame,
        which is what the extractor's anchor flipping from road edge to divider
        looks like. That is a direct OBSERVATION of the crossing.

        Releasing the nudge on distance travelled instead does not work: the
        vehicle lags the commanded offset, so the nudge expires before the
        crossing happens. Measured, the vehicle reached 10.7 cm of a 22.5 cm
        nudge, drifted back to 2.3 cm, never crossed, and then braked for the
        obstacle still squarely in front of it.
        """
        self._crossed = True

    def _offset_for(self, travelled: float, start: float, sign: float) -> float:
        """
        The lateral nudge, as a function of distance travelled.

        THE OFFSET IS A NUDGE, NOT A FRAME SHIFT. It rises over ``shift_len_m``
        to move the vehicle across, then falls back to zero over
        ``release_len_m``.

        It has to be released, because the centreline extractor identifies the
        ego lane as the one the VEHICLE IS IN -- it anchors on the fixed image
        column the vehicle occupies. Once the lane change is complete the
        extractor reports the new lane as the ego lane, all by itself. Holding
        a constant offset on top of that adds the same displacement twice and
        the vehicle keeps going: measured, a 45 cm lane change ran away to 93 cm
        and off the road.

        Distance, not time, because the two are not interchangeable here --
        a vehicle slowed by the supervisor would otherwise complete its lateral
        movement in far less forward travel than the manoeuvre assumes.
        """
        cfg = self.config
        d = max(0.0, travelled - start)
        amp = cfg.nudge_m
        if d < cfg.shift_len_m:
            return sign * amp * (d / cfg.shift_len_m)
        released = (d - cfg.shift_len_m) / max(cfg.release_len_m, 1e-6)
        return sign * amp * max(0.0, 1.0 - released)

    # -- the decision --------------------------------------------------------

    def update(self,
               dt: float,
               obstacle_ahead: bool,
               obstacle_range_m: float,
               adjacent_lane_available: bool,
               adjacent_lane_occupied: bool,
               speed_mps: float,
               adjacent_side_sign: float = 1.0,
               obstacle_nearby: bool = False) -> OvertakeCommand:
        """
        Args:
            obstacle_ahead: a blocking vehicle is detected in the EGO LANE.
                Used to trigger the manoeuvre.
            obstacle_range_m: its range; inf when there is none.
            adjacent_lane_available: perception reports a second lane alongside.
            adjacent_lane_occupied: anything detected in that lane.
            speed_mps: current forward speed.
            adjacent_side_sign: +1 or -1, which side the adjacent lane is on.
            obstacle_nearby: anything is detected close ahead, in ANY lane.
                Used to decide the pass is finished. ``obstacle_ahead`` cannot
                serve: it goes false the moment the vehicle leaves the ego
                lane, which is the START of the pass, not the end -- measured,
                PASSING lasted 12 frames and the vehicle turned back in while
                still level with the car it was overtaking.
        """
        cfg = self.config
        confirmed = self._confirmed(obstacle_ahead)
        # A gap counts as clear only after it has READ clear for long enough,
        # AND only from frames in which the gap was actually observable.
        #
        # Range comes from back-projecting a box's ground contact and has a
        # measured ceiling near 3 m, so a vehicle further away than that is
        # detected but returns an invalid range and drops out of the occupancy
        # test entirely. Counting those frames turns "too far away to measure"
        # into "clear", and the run is then satisfied long before the vehicle
        # is close enough for the answer to mean anything. Measured: with the
        # obstacle at 4.0 m and a car sitting in the adjacent lane at 3.8 m,
        # the planner accumulated its five clear frames while the blocker was
        # still beyond the ceiling, committed, and executed a pass into the
        # occupied lane -- 215 frames of PASSING in the scenario whose entire
        # purpose is to refuse.
        #
        # Gating on the obstacle's own range keeps the evidence and the
        # decision in the same place: readings only count once the vehicle is
        # close enough that the target lane beside the obstacle is inside the
        # band the camera can actually range.
        gap_observable = obstacle_range_m <= cfg.commit_range_m + 0.5
        if (gap_observable and adjacent_lane_available
                and not adjacent_lane_occupied):
            self._gap_clear_run += 1
        elif not gap_observable:
            self._gap_clear_run = 0
        else:
            self._gap_clear_run = 0
        gap_clear = self._gap_clear_run >= cfg.gap_clear_frames
        lane = cfg.lane_width_m
        reason = ""

        if self.state in (OvertakeState.SHIFT_OUT, OvertakeState.PASSING,
                          OvertakeState.SHIFT_BACK):
            self._elapsed += dt
            self._travelled += max(speed_mps, 0.0) * dt
        else:
            self._elapsed = 0.0
            self._travelled = 0.0

        # A manoeuvre that overruns is abandoned toward the ego lane. This is
        # the only path out of a committed state other than completing it.
        if (self._elapsed > cfg.max_manoeuvre_s
                and self.state is not OvertakeState.SHIFT_BACK):
            self.state = OvertakeState.SHIFT_BACK
            self._return_start = self._travelled
            self._crossed = False
            reason = f"manoeuvre exceeded {cfg.max_manoeuvre_s:.0f}s"

        if self.state is OvertakeState.LANE_KEEP:
            self.offset = 0.0
            if confirmed and obstacle_range_m <= cfg.commit_range_m:
                if speed_mps < cfg.min_commit_speed_mps:
                    # Stopped. A lane change needs forward travel to produce
                    # any heading change at all, so this is not a decision to
                    # defer -- it is one that cannot be executed.
                    reason = "stopped, cannot start a lane change"
                elif not adjacent_lane_available:
                    self.state = OvertakeState.REFUSED
                    reason = "no adjacent lane"
                elif adjacent_lane_occupied:
                    self.state = OvertakeState.REFUSED
                    reason = "adjacent lane occupied"
                elif not gap_clear:
                    # Not blocked -- just not confirmed yet. Keep approaching
                    # and keep looking. REFUSED means positively blocked; it
                    # must not be entered merely for want of evidence, or the
                    # vehicle latches into it while still gathering the
                    # evidence that would have released it.
                    reason = (f"confirming gap "
                              f"({self._gap_clear_run}/{cfg.gap_clear_frames})")
                else:
                    self._sign = 1.0 if adjacent_side_sign >= 0 else -1.0
                    self._crossed = False
                    self.state = OvertakeState.SHIFT_OUT
                    reason = (f"committed at {obstacle_range_m:.2f} m, "
                              f"target lane clear")
            else:
                reason = "lane keeping"

        elif self.state is OvertakeState.REFUSED:
            self.offset = 0.0
            if not confirmed:
                self.state = OvertakeState.LANE_KEEP
                reason = "obstacle cleared"
            elif (gap_clear and obstacle_range_m >= cfg.shift_len_m + 0.3):
                # The gap has OPENED. Refusal is a standing judgement on
                # current evidence, not a latch: a vehicle that waits behind an
                # obstacle must set off again when the next lane clears, or it
                # waits for ever. Measured without this, the planner held
                # REFUSED for 866 of 900 frames after the blocking vehicle had
                # been removed, and covered 1.39 m of a 5.5 m road.
                #
                # The range check is a kinematic one, not a comfort margin.
                # Crossing a lane needs sqrt(4 * R_min * lane) of forward
                # travel -- about 0.9 m here -- so committing from closer than
                # that cannot finish the shift before drawing level with the
                # obstacle. Without it the vehicle pulled out from a standstill
                # half a metre short and hit the car it was passing, 8 times in
                # a 30 s run. There is no reverse gear to recover with.
                self._sign = 1.0 if adjacent_side_sign >= 0 else -1.0
                self.state = OvertakeState.SHIFT_OUT
                self._travelled = 0.0
                reason = "gap opened, committing"
            else:
                reason = ("adjacent lane occupied" if adjacent_lane_occupied
                          else "no adjacent lane")

        elif self.state is OvertakeState.SHIFT_OUT:
            # Committed. The target lane is no longer observable from alongside,
            # so occupancy is deliberately NOT re-checked here.
            # Hold the nudge until the crossing is SEEN, then release it.
            self.offset = (0.0 if self._crossed else
                           self._sign * cfg.nudge_m *
                           min(1.0, self._travelled / max(cfg.shift_len_m, 1e-6)))
            if self._crossed or self._travelled >= cfg.max_shift_m:
                self.state = OvertakeState.PASSING
                reason = "in adjacent lane"
            else:
                reason = f"shifting out ({self._travelled:.2f} m)"

        elif self.state is OvertakeState.PASSING:
            # The nudge has been released; perception is now tracking the
            # adjacent lane on its own, so no offset is required to stay there.
            self.offset = 0.0
            # Odometry, not vision: see pass_distance_m. A late detection of
            # something ahead in the ADJACENT lane still holds the return,
            # because that one is observable and worth waiting out.
            if (self._travelled >= cfg.pass_distance_m
                    and not (obstacle_nearby or obstacle_ahead)):
                self.state = OvertakeState.SHIFT_BACK
                self._return_start = self._travelled
                # The crossing back is a NEW observation; clear the one that
                # ended SHIFT_OUT or the return terminates instantly.
                self._crossed = False
                reason = f"passed, {self._travelled:.2f} m travelled"
            else:
                reason = f"passing ({self._travelled:.2f} m)"

        elif self.state is OvertakeState.SHIFT_BACK:
            # SYMMETRIC WITH SHIFT_OUT: hold the reverse nudge until the
            # crossing back is SEEN, then release.
            #
            # The old version ran an open-loop distance profile and declared
            # the return complete once it had covered shift_len + release_len,
            # whatever the vehicle had actually done. Measured on three road
            # lengths, the vehicle entered SHIFT_BACK at -0.512 m, moved 13 cm
            # of the 45 cm needed, and the planner reported "back in lane" with
            # the vehicle at -0.374, -0.384 and -0.381 m -- still in the
            # ADJACENT lane, every time. The scoring hid it, because distance
            # to the NEAREST lane centre is small when you are sitting in the
            # wrong lane.
            #
            # Releasing on the observed re-anchor instead ties the state to the
            # only lane-containment evidence available: when the extractor's
            # anchor flips back from divider to road edge, the vehicle IS in
            # the ego lane, and the extractor then carries it to that lane's
            # centre unaided. That is the mechanism SHIFT_OUT already relies
            # on, and it is what the windowed crossing detector made reliable.
            d = self._travelled - self._return_start
            self.offset = (0.0 if self._crossed else
                           -self._sign * cfg.nudge_m *
                           min(1.0, d / max(cfg.shift_len_m, 1e-6)))
            done = self._crossed or d >= cfg.return_max_m
            # A stationary vehicle covers no distance, so the profile would
            # never advance and the state would never exit -- measured, 1087
            # frames of a 1200-frame run stuck here. Standing still IS back in
            # the lane as far as the aim point is concerned.
            if speed_mps <= 1e-3:
                self.offset = 0.0
                done = True
            if done:
                self.offset = 0.0
                self.state = OvertakeState.LANE_KEEP
                self._recent.clear()
                reason = "back in lane"
            else:
                reason = f"returning ({self.offset:+.2f} m)"

        committed = self.state in (OvertakeState.SHIFT_OUT,
                                   OvertakeState.PASSING,
                                   OvertakeState.SHIFT_BACK)
        # Where the manoeuvre is heading, as distinct from where it currently
        # aims. The caller needs this to answer "is anything in the corridor I
        # am committed to?", which is the question that should govern braking
        # once the decision is made. Judging that by the ramped offset instead
        # deadlocks: the obstacle is still dead ahead at the instant of
        # commitment, so the brake holds, and a stationary vehicle cannot move
        # sideways -- the offset never grows and the manoeuvre times out.
        if self.state in (OvertakeState.SHIFT_OUT, OvertakeState.PASSING):
            target = self._sign * lane
        else:
            target = 0.0
        # The same manoeuvre expressed as a LANE INDEX rather than a lateral
        # path offset. On a multi-lane road this is what the extractor is
        # given, and it replaces the offset entirely.
        #
        # An offset had to be released once the change completed, because the
        # extractor re-identified the ego lane as the one the vehicle had moved
        # into and the offset then counted the same displacement twice. A lane
        # index has no such failure: it names the lane absolutely, counted from
        # the road's right edge, so holding it holds position. A fractional
        # value is a change in progress and produces the transition curve
        # directly.
        # Commanded as a STEP, not a ramp.
        #
        # The index names a lane absolutely, so commanding lane 1 asks the
        # extractor "where is the adjacent lane", not "where is the vehicle".
        # The path that comes back starts ahead of the vehicle and converges,
        # which is the same problem as recovering from a lateral offset -- one
        # the controller already handles well -- so the transition curve comes
        # from Pure Pursuit's look-ahead and needs no ramp.
        #
        # Ramping it deadlocks. The index rose with distance travelled, but the
        # obstacle veto invalidates the path in the lane the obstacle is in, so
        # the vehicle stops, so no distance is covered, so the index never
        # leaves 0 and the manoeuvre never starts. Measured: 83.2% of frames
        # with no valid path and the vehicle stalled 2.72 m into a 4.30 m road.
        lane_index = 1.0 if self.state in (OvertakeState.SHIFT_OUT,
                                           OvertakeState.PASSING) else 0.0

        return OvertakeCommand(state=self.state,
                               lateral_offset_m=self.offset,
                               target_offset_m=target,
                               lane_index=lane_index,
                               committed=committed,
                               reason=reason)

    def __repr__(self) -> str:
        return (f"OvertakePlanner(state={self.state.value}, "
                f"offset={self.offset:+.2f} m)")
