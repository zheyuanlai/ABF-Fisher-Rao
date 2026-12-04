"""Run blocks of the BAOAB WCA campaign (2026-12-04).  A block = population, horizon, cfg overrides, seeds, arms.

Every FR arm is one of two selection schemes at the SAME Fisher-Rao rate and schedule:
  kind 'bd'   the accepted birth-death law (KDE 0.07, score clip 2, cap floor(0.02 N) per opportunity);
  kind 'smc'  SMC-WFR: histogram weights H^(alpha-1), grouped systematic resampling.
Arm names encode the knobs: <kind>[_b<FR bins>]_r<rate>_s<start>[_stop<t>][_refresh].
"""


def fr(kind, rate=0.1, start=40.0, stop=-1.0, bins=20, refresh=False, name=None):
    nm = kind + (f"_b{bins}" if (kind == "smc" and bins != 20) else "") + f"_r{rate:g}_s{start:g}"
    if stop >= 0:
        nm += f"_stop{stop:g}"
    if refresh:
        nm += "_refresh"
    a = dict(name=name or nm, kind=kind, fr_rate=rate, fr_start_time=start, fr_stop_time=stop, mom_refresh=refresh)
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
}
