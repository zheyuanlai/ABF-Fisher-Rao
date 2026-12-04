"""Run blocks of the BAOAB WCA campaign (2026-12-04).  A block = population, horizon, cfg overrides, seeds, arms.

Every FR arm is one of two selection schemes at the SAME Fisher-Rao rate and schedule:
  kind 'bd'   the accepted birth-death law (KDE 0.07, score clip 2, cap floor(0.02 N) per opportunity);
  kind 'smc'  SMC-WFR: histogram weights H^(alpha-1), grouped systematic resampling.
Arm names encode the knobs: <kind>[_b<FR bins>]_r<rate>_s<start>[_stop<t>][_refresh].
"""


def fr(kind, rate=0.1, start=40.0, stop=-1.0, bins=20, refresh=False, name=None, inside=False):
    nm = kind + (f"_b{bins}" if (kind == "smc" and bins != 20) else "") + f"_r{rate:g}_s{start:g}"
    if stop >= 0:
        nm += f"_stop{stop:g}"
    if refresh:
        nm += "_refresh"
    if inside:
        nm += "_in"
    a = dict(name=name or nm, kind=kind, fr_rate=rate, fr_start_time=start, fr_stop_time=stop, mom_refresh=refresh)
    if inside:
        a["inside_only"] = True                  # selection only among walkers inside [z_min, z_max]
    if kind == "smc":
        a["fr_bins"] = bins
    return a


ABF = dict(name="abf", kind="abf")
PRIMARY = [ABF, fr("bd", name="bd"), fr("smc", name="smc")]          # accepted schedule: rate 0.1 from t = 40

CALIB = ([ABF]
         + [fr(k, r, s) for k in ("bd", "smc") for s in (40.0, 0.0) for r in (0.1, 0.3, 1.0)]
         + [fr("smc", 0.1, 40.0, bins=10), fr("smc", 0.1, 40.0, bins=40)]
         + [fr("bd", 0.1, 0.0, stop=20.0), fr("smc", 0.1, 0.0, stop=20.0), fr("smc", 1.0, 0.0, stop=20.0)]
         + [fr("smc", 0.1, 40.0, refresh=True), fr("smc", 0.1, 0.0, refresh=True)])

BLOCKS = {
    # exploratory: schedule / rate / FR-bin / momentum-refresh grid on calibration seeds
    "calib_g1": dict(N=256, T=240.0, cfg=dict(dt=0.01, gamma=1.0), seeds=(6000, 6015), arms=CALIB),
    # preregistered primary comparison (configs/wca_baoab/campaign_prereg.json)
    "primary_g1_K256": dict(N=256, T=240.0, cfg=dict(dt=0.01, gamma=1.0), seeds=(6100, 6131), arms=PRIMARY),
    "primary_g1_K1024": dict(N=1024, T=240.0, cfg=dict(dt=0.01, gamma=1.0), seeds=(6300, 6331), arms=PRIMARY),
    # ---- exploratory diagnostics of the stationary FR tilt found in the primary block (run after it was read) ----
    # (a) is the tilt a time-step effect?  the primary arms at dt / 2 and dt / 4
    "tilt_dt0.005": dict(N=256, T=240.0, cfg=dict(dt=0.005, gamma=1.0), seeds=(6600, 6615), arms=PRIMARY),
    "tilt_dt0.0025": dict(N=256, T=240.0, cfg=dict(dt=0.0025, gamma=1.0), seeds=(6700, 6715), arms=PRIMARY),
    # (b) open loop: the same selection on top of the FROZEN exact bias (no ABF feedback), next to the adaptive arms
    "openloop_g1": dict(N=256, T=240.0, cfg=dict(dt=0.01, gamma=1.0), seeds=(6800, 6815),
                        arms=[dict(name="fz", kind="frozen"),
                              dict(fr("bd", name="bd_fz"), frozen_bias=True), dict(fr("smc", name="smc_fz"), frozen_bias=True)]
                        + PRIMARY),
    # (c) wall-aware selection: walkers beyond the restraint walls are left alone (they are outside the support of
    #     the uniform target); accepted schedule and a strong early one
    "inside_g1": dict(N=256, T=240.0, cfg=dict(dt=0.01, gamma=1.0), seeds=(6900, 6915),
                      arms=PRIMARY + [fr("bd", name="bd_in", inside=True), fr("smc", name="smc_in", inside=True),
                                      fr("bd", 1.0, 0.0, inside=True), fr("smc", 1.0, 0.0, inside=True)]),
}
# preregistered confirmation (campaign_prereg.json R3) of the calibration-selected arms (results/wca_baoab/calib_g1/
# selection.json): lowest median I_F change per kind, plus the lowest-I_post arm where it differs (labelled secondary)
BLOCKS["confirm_g1"] = dict(N=256, T=240.0, cfg=dict(dt=0.01, gamma=1.0), seeds=(6200, 6231),
                            arms=[ABF, fr("bd", 0.1, 0.0, stop=20.0), fr("smc", 1.0, 0.0, stop=20.0),
                                  fr("smc", 0.1, 0.0, stop=20.0)])
# exploratory friction ladder (campaign_prereg.json): accepted schedule, rate 1.0, and the wall-aware variants
FRICTION = PRIMARY + [fr("bd", 1.0, 40.0), fr("smc", 1.0, 40.0), fr("bd", name="bd_in", inside=True), fr("smc", name="smc_in", inside=True)]
BLOCKS["fric_g0.1"] = dict(N=256, T=240.0, cfg=dict(dt=0.01, gamma=0.1), seeds=(6400, 6415), arms=FRICTION)
BLOCKS["fric_g10"] = dict(N=256, T=240.0, cfg=dict(dt=0.01, gamma=10.0), seeds=(6500, 6515), arms=FRICTION)
