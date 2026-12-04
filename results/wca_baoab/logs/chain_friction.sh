#!/bin/bash
# queue: friction-ladder arm blocks after the dt 0.02 validation, the per-gamma dt 0.01 validations after the diagnostics
cd /home/zheyuanlai/ABF-Fisher-Rao
L=results/wca_baoab/logs
until grep -q '^done' $L/validation_dt0.02.txt; do sleep 10; done
nohup python -u scripts/wca_baoab/run_arms.py --block fric_g0.1 --workers 16 > $L/fric_g0.1.txt 2>&1 &
nohup python -u scripts/wca_baoab/run_arms.py --block fric_g10 --workers 16 > $L/fric_g10.txt 2>&1 &
until grep -q '^done' $L/openloop_g1.txt && grep -q '^done' $L/tilt_dt0.005.txt; do sleep 10; done
nohup python -u scripts/wca_baoab/run_validation.py --workers 32 --dts 0.01 --gamma 0.1 > $L/validation_g0.1.txt 2>&1 &
nohup python -u scripts/wca_baoab/run_validation.py --workers 32 --dts 0.01 --gamma 10 > $L/validation_g10.txt 2>&1 &
wait
