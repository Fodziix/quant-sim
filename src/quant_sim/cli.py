from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from typing import Any

from quant_sim.agent_based import run_agent_based
from quant_sim.backtest import run_rolling_backtest
from quant_sim.copula import compare_joint_extremes
from quant_sim.forecast import forecast_gbm_terminal_prices
from quant_sim.ingest import (
    estimate_drift_vol_from_closes,
    fetch_stooq_closes,
    fetch_yahoo_closes,
    infer_periods_per_year,
)
from quant_sim.monte_carlo import estimate_binary_gbm
from quant_sim.particle_filter import run_filter
from quant_sim.variance_reduction import (
    antithetic_binary,
    importance_sampling_rare_event,
    stratified_binary,
)


def parse_float_list(value: str) -> list[float]:
    try:
        parsed = [float(x.strip()) for x in value.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"could not parse float list: {value}") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("value must contain at least one float")
    return parsed


def parse_quantile_list(value: str) -> list[float]:
    parsed = parse_float_list(value)
    if any((q <= 0.0 or q >= 1.0) for q in parsed):
        raise argparse.ArgumentTypeError("quantiles must be in (0, 1)")
    return parsed


def parse_int_list(value: str) -> list[int]:
    try:
        parsed = [int(x.strip()) for x in value.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"could not parse int list: {value}") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("value must contain at least one integer")
    if any(v <= 0 for v in parsed):
        raise argparse.ArgumentTypeError("all integers must be > 0")
    return parsed


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_builtin(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_builtin(v) for v in value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def flatten_result(value: Any, prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(flatten_result(child, child_prefix))
        return flattened
    if isinstance(value, (list, tuple)):
        flattened[prefix] = json.dumps(to_builtin(value), separators=(",", ":"))
        return flattened
    flattened[prefix] = to_builtin(value)
    return flattened


def print_result(result: dict[str, Any], as_json: bool, as_csv: bool) -> None:
    if as_json:
        print(json.dumps(to_builtin(result), indent=2, sort_keys=True))
        return
    if as_csv:
        writer = csv.writer(sys.stdout)
        writer.writerow(["metric", "value"])
        for key, value in sorted(flatten_result(result).items()):
            writer.writerow([key, to_builtin(value)])
        return
    for key, value in sorted(flatten_result(result).items()):
        if isinstance(value, float):
            if math.isfinite(value):
                abs_value = abs(value)
                if value != 0.0 and (abs_value < 1e-4 or abs_value >= 1e6):
                    print(f"{key}: {value:.6e}")
                else:
                    print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")
        else:
            print(f"{key}: {value}")


def cmd_monte_carlo(args: argparse.Namespace) -> dict[str, Any]:
    return estimate_binary_gbm(
        s0=args.s0,
        k=args.k,
        mu=args.mu,
        sigma=args.sigma,
        t=args.t,
        n_paths=args.n_paths,
        seed=args.seed,
    )


def cmd_variance_reduction(args: argparse.Namespace) -> dict[str, Any]:
    if args.method == "importance":
        return importance_sampling_rare_event(
            s0=args.s0,
            crash_fraction=args.crash_fraction,
            sigma=args.sigma,
            t=args.t,
            n_paths=args.n_paths,
            seed=args.seed,
        )
    if args.method == "antithetic":
        return antithetic_binary(
            s0=args.s0,
            k=args.k,
            sigma=args.sigma,
            t=args.t,
            n_paths=args.n_paths,
            seed=args.seed,
        )
    if args.method == "stratified":
        return stratified_binary(
            s0=args.s0,
            k=args.k,
            sigma=args.sigma,
            t=args.t,
            n_paths=args.n_paths,
            strata=args.strata,
            seed=args.seed,
        )
    raise ValueError(f"unsupported method: {args.method}")


def cmd_particle_filter(args: argparse.Namespace) -> dict[str, Any]:
    return run_filter(
        observations=args.observations,
        n_particles=args.n_particles,
        prior_prob=args.prior_prob,
        process_vol=args.process_vol,
        obs_noise=args.obs_noise,
        seed=args.seed,
    )


def cmd_copula(args: argparse.Namespace) -> dict[str, Any]:
    return compare_joint_extremes(
        probs=args.probs,
        rho=args.rho,
        nu=args.nu,
        n_paths=args.n_paths,
        seed=args.seed,
    )


def cmd_agent_based(args: argparse.Namespace) -> dict[str, Any]:
    return run_agent_based(
        true_prob=args.true_prob,
        n_informed=args.n_informed,
        n_noise=args.n_noise,
        n_mm=args.n_mm,
        steps=args.steps,
        seed=args.seed,
    )


def cmd_ingest(args: argparse.Namespace) -> dict[str, Any]:
    if args.source == "yahoo":
        data = fetch_yahoo_closes(
            ticker=args.ticker,
            lookback_days=args.lookback_days,
            interval=args.interval,
            timeout_seconds=args.timeout_seconds,
        )
    elif args.source == "stooq":
        data = fetch_stooq_closes(
            ticker=args.ticker,
            lookback_days=args.lookback_days,
            timeout_seconds=args.timeout_seconds,
        )
    else:
        raise ValueError("unsupported source")
    periods = (
        args.periods_per_year
        if args.periods_per_year is not None
        else infer_periods_per_year(args.asset_class, args.ticker)
    )
    stats = estimate_drift_vol_from_closes(data["closes"], periods_per_year=periods)

    result: dict[str, Any] = {
        "source": data["source"],
        "ticker": data["ticker"],
        "currency": data["currency"],
        "exchange": data["exchange"],
        "timezone": data["timezone"],
        "start_date": data["start_date"],
        "end_date": data["end_date"],
        "lookback_days_requested": args.lookback_days,
        "periods_per_year": periods,
        **stats,
    }

    if args.include_series:
        result["dates"] = data["dates"]
        result["closes"] = [float(x) for x in data["closes"]]

    if args.k is not None:
        if args.horizon_days <= 0:
            raise ValueError("horizon_days must be > 0")
        t_years = args.horizon_days / 365.0
        mc = estimate_binary_gbm(
            s0=float(stats["last_close"]),
            k=args.k,
            mu=float(stats["mu_annual"]),
            sigma=float(stats["sigma_annual"]),
            t=t_years,
            n_paths=args.n_paths,
            seed=args.seed,
        )
        result["event"] = {
            "threshold_k": args.k,
            "horizon_days": args.horizon_days,
        }
        result["event_probability"] = mc

    return result


def cmd_forecast(args: argparse.Namespace) -> dict[str, Any]:
    if args.source == "yahoo":
        data = fetch_yahoo_closes(
            ticker=args.ticker,
            lookback_days=args.lookback_days,
            interval=args.interval,
            timeout_seconds=args.timeout_seconds,
        )
    elif args.source == "stooq":
        data = fetch_stooq_closes(
            ticker=args.ticker,
            lookback_days=args.lookback_days,
            timeout_seconds=args.timeout_seconds,
        )
    else:
        raise ValueError("unsupported source")

    periods = (
        args.periods_per_year
        if args.periods_per_year is not None
        else infer_periods_per_year(args.asset_class, args.ticker)
    )
    stats = estimate_drift_vol_from_closes(data["closes"], periods_per_year=periods)

    forecast = forecast_gbm_terminal_prices(
        s0=float(stats["last_close"]),
        mu=float(stats["mu_annual"]),
        sigma=float(stats["sigma_annual"]),
        horizon_days=args.horizon_days,
        quantiles=args.quantiles,
        n_paths=args.n_paths,
        seed=args.seed,
    )

    return {
        "source": data["source"],
        "ticker": data["ticker"],
        "currency": data["currency"],
        "exchange": data["exchange"],
        "timezone": data["timezone"],
        "start_date": data["start_date"],
        "end_date": data["end_date"],
        "lookback_days_requested": args.lookback_days,
        "periods_per_year": periods,
        "mu_annual": stats["mu_annual"],
        "sigma_annual": stats["sigma_annual"],
        "last_close": stats["last_close"],
        "prices_used": stats["prices_used"],
        "returns_used": stats["returns_used"],
        "forecast": forecast,
    }


def cmd_backtest(args: argparse.Namespace) -> dict[str, Any]:
    if args.source == "yahoo":
        data = fetch_yahoo_closes(
            ticker=args.ticker,
            lookback_days=args.lookback_days,
            interval=args.interval,
            timeout_seconds=args.timeout_seconds,
        )
    elif args.source == "stooq":
        data = fetch_stooq_closes(
            ticker=args.ticker,
            lookback_days=args.lookback_days,
            timeout_seconds=args.timeout_seconds,
        )
    else:
        raise ValueError("unsupported source")

    periods = (
        args.periods_per_year
        if args.periods_per_year is not None
        else infer_periods_per_year(args.asset_class, args.ticker)
    )

    backtest = run_rolling_backtest(
        dates=data["dates"],
        closes=data["closes"],
        periods_per_year=periods,
        lookbacks=args.lookbacks,
        horizons=args.horizons,
        quantiles=args.quantiles,
        step=args.step,
        start_date=args.start_date,
        end_date=args.end_date,
        engine=args.engine,
        n_paths=args.n_paths,
        seed=args.seed,
    )

    return {
        "source": data["source"],
        "ticker": data["ticker"],
        "currency": data["currency"],
        "exchange": data["exchange"],
        "timezone": data["timezone"],
        "start_date": data["start_date"],
        "end_date": data["end_date"],
        "lookback_days_requested": args.lookback_days,
        "history_points": len(data["closes"]),
        **backtest,
    }


def cmd_run_all(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "monte_carlo": estimate_binary_gbm(
            s0=args.mc_s0,
            k=args.mc_k,
            mu=args.mc_mu,
            sigma=args.mc_sigma,
            t=args.mc_t,
            n_paths=args.mc_n_paths,
            seed=args.seed,
        ),
        "variance_reduction": {
            "importance": importance_sampling_rare_event(
                s0=args.is_s0,
                crash_fraction=args.is_crash_fraction,
                sigma=args.is_sigma,
                t=args.is_t,
                n_paths=args.is_n_paths,
                seed=args.seed,
            ),
            "antithetic": antithetic_binary(
                s0=args.av_s0,
                k=args.av_k,
                sigma=args.av_sigma,
                t=args.av_t,
                n_paths=args.av_n_paths,
                seed=args.seed,
            ),
            "stratified": stratified_binary(
                s0=args.strat_s0,
                k=args.strat_k,
                sigma=args.strat_sigma,
                t=args.strat_t,
                n_paths=args.strat_n_paths,
                strata=args.strat_strata,
                seed=args.seed,
            ),
        },
        "particle_filter": run_filter(
            observations=args.pf_observations,
            n_particles=args.pf_n_particles,
            prior_prob=args.pf_prior_prob,
            process_vol=args.pf_process_vol,
            obs_noise=args.pf_obs_noise,
            seed=args.seed,
        ),
        "copula": compare_joint_extremes(
            probs=args.copula_probs,
            rho=args.copula_rho,
            nu=args.copula_nu,
            n_paths=args.copula_n_paths,
            seed=args.seed,
        ),
        "agent_based": run_agent_based(
            true_prob=args.abm_true_prob,
            n_informed=args.abm_n_informed,
            n_noise=args.abm_n_noise,
            n_mm=args.abm_n_mm,
            steps=args.abm_steps,
            seed=args.seed,
        ),
    }


def add_output_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--json", action="store_true", help="output JSON")
    subparser.add_argument("--csv", action="store_true", help="output CSV key/value rows")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-sim",
        description="Prediction-market simulation CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    mc = subparsers.add_parser("monte-carlo", help="GBM Monte Carlo for binary contracts")
    mc.add_argument("--s0", type=float, required=True)
    mc.add_argument("--k", type=float, required=True)
    mc.add_argument("--mu", type=float, required=True)
    mc.add_argument("--sigma", type=float, required=True)
    mc.add_argument("--t", type=float, required=True, help="time to expiry in years")
    mc.add_argument("--n-paths", type=int, default=100_000)
    mc.add_argument("--seed", type=int, default=42)
    add_output_args(mc)
    mc.set_defaults(func=cmd_monte_carlo)

    vr = subparsers.add_parser("variance-reduction", help="Variance reduction estimators")
    vr.add_argument(
        "--method",
        choices=["importance", "antithetic", "stratified"],
        default="importance",
    )
    vr.add_argument("--s0", type=float, required=True)
    vr.add_argument("--k", type=float, default=105.0)
    vr.add_argument("--crash-fraction", type=float, default=0.20)
    vr.add_argument("--sigma", type=float, required=True)
    vr.add_argument("--t", type=float, required=True, help="time to expiry in years")
    vr.add_argument("--n-paths", type=int, default=100_000)
    vr.add_argument("--strata", type=int, default=10)
    vr.add_argument("--seed", type=int, default=42)
    add_output_args(vr)
    vr.set_defaults(func=cmd_variance_reduction)

    pf = subparsers.add_parser("particle-filter", help="Sequential probability filtering")
    pf.add_argument("--observations", type=parse_float_list, required=True)
    pf.add_argument("--prior-prob", type=float, default=0.50)
    pf.add_argument("--n-particles", type=int, default=5_000)
    pf.add_argument("--process-vol", type=float, default=0.03)
    pf.add_argument("--obs-noise", type=float, default=0.03)
    pf.add_argument("--seed", type=int, default=42)
    add_output_args(pf)
    pf.set_defaults(func=cmd_particle_filter)

    cp = subparsers.add_parser("copula", help="Gaussian vs t-copula extreme outcomes")
    cp.add_argument("--probs", type=parse_float_list, required=True)
    cp.add_argument("--rho", type=float, default=0.6)
    cp.add_argument("--nu", type=int, default=4)
    cp.add_argument("--n-paths", type=int, default=200_000)
    cp.add_argument("--seed", type=int, default=42)
    add_output_args(cp)
    cp.set_defaults(func=cmd_copula)

    abm = subparsers.add_parser("agent-based", help="Agent-based market microstructure")
    abm.add_argument("--true-prob", type=float, required=True)
    abm.add_argument("--n-informed", type=int, default=10)
    abm.add_argument("--n-noise", type=int, default=50)
    abm.add_argument("--n-mm", type=int, default=5)
    abm.add_argument("--steps", type=int, default=2_000)
    abm.add_argument("--seed", type=int, default=42)
    add_output_args(abm)
    abm.set_defaults(func=cmd_agent_based)

    ingest = subparsers.add_parser(
        "ingest",
        help="Ingest historical prices (Yahoo/Stooq) and estimate mu/sigma",
    )
    ingest.add_argument("--source", choices=["yahoo", "stooq"], default="yahoo")
    ingest.add_argument("--ticker", required=True, help="e.g. CBA.AX or BTC-USD")
    ingest.add_argument("--lookback-days", type=int, default=365)
    ingest.add_argument("--interval", choices=["1d"], default="1d")
    ingest.add_argument(
        "--asset-class",
        choices=["auto", "equity", "crypto"],
        default="auto",
        help="controls annualization basis (252 vs 365)",
    )
    ingest.add_argument(
        "--periods-per-year",
        type=int,
        default=None,
        help="override annualization basis",
    )
    ingest.add_argument("--timeout-seconds", type=int, default=20)
    ingest.add_argument(
        "--k",
        type=float,
        default=None,
        help="optional threshold: also compute P(S_T > K) from ingested mu/sigma",
    )
    ingest.add_argument("--horizon-days", type=float, default=30.0)
    ingest.add_argument("--n-paths", type=int, default=100_000)
    ingest.add_argument("--seed", type=int, default=42)
    ingest.add_argument(
        "--include-series",
        action="store_true",
        help="include date/close series in output",
    )
    add_output_args(ingest)
    ingest.set_defaults(func=cmd_ingest)

    forecast = subparsers.add_parser(
        "forecast",
        help="Forecast terminal price quantiles from ingested mu/sigma",
    )
    forecast.add_argument("--source", choices=["yahoo", "stooq"], default="yahoo")
    forecast.add_argument("--ticker", required=True, help="e.g. CBA.AX or BTC-USD")
    forecast.add_argument("--lookback-days", type=int, default=365)
    forecast.add_argument("--interval", choices=["1d"], default="1d")
    forecast.add_argument(
        "--asset-class",
        choices=["auto", "equity", "crypto"],
        default="auto",
        help="controls annualization basis (252 vs 365)",
    )
    forecast.add_argument(
        "--periods-per-year",
        type=int,
        default=None,
        help="override annualization basis",
    )
    forecast.add_argument("--timeout-seconds", type=int, default=20)
    forecast.add_argument("--horizon-days", type=float, default=30.0)
    forecast.add_argument(
        "--quantiles",
        type=parse_quantile_list,
        default=[0.10, 0.50, 0.90],
        help="comma-separated quantiles in (0,1), e.g. 0.1,0.5,0.9",
    )
    forecast.add_argument("--n-paths", type=int, default=200_000)
    forecast.add_argument("--seed", type=int, default=42)
    add_output_args(forecast)
    forecast.set_defaults(func=cmd_forecast)

    backtest = subparsers.add_parser(
        "backtest",
        help="Backtest forecast accuracy across lookback/horizon combinations",
    )
    backtest.add_argument("--source", choices=["yahoo", "stooq"], default="yahoo")
    backtest.add_argument("--ticker", required=True, help="e.g. CBA.AX or BTC-USD")
    backtest.add_argument(
        "--lookback-days",
        type=int,
        default=1825,
        help="history to ingest before running rolling backtest",
    )
    backtest.add_argument("--interval", choices=["1d"], default="1d")
    backtest.add_argument(
        "--asset-class",
        choices=["auto", "equity", "crypto"],
        default="auto",
        help="controls annualization basis (252 vs 365)",
    )
    backtest.add_argument(
        "--periods-per-year",
        type=int,
        default=None,
        help="override annualization basis",
    )
    backtest.add_argument("--timeout-seconds", type=int, default=20)
    backtest.add_argument(
        "--lookbacks",
        type=parse_int_list,
        default=[63, 126, 252],
        help="comma-separated training windows in bars, e.g. 63,126,252",
    )
    backtest.add_argument(
        "--horizons",
        type=parse_int_list,
        default=[5, 20, 60],
        help="comma-separated forecast horizons in bars, e.g. 5,20,60",
    )
    backtest.add_argument(
        "--quantiles",
        type=parse_quantile_list,
        default=[0.10, 0.50, 0.90],
        help="comma-separated quantiles in (0,1), e.g. 0.1,0.5,0.9",
    )
    backtest.add_argument("--step", type=int, default=5, help="evaluation step in bars")
    backtest.add_argument("--start-date", type=str, default=None, help="ISO date filter, e.g. 2022-01-01")
    backtest.add_argument("--end-date", type=str, default=None, help="ISO date filter, e.g. 2025-12-31")
    backtest.add_argument("--engine", choices=["analytic", "mc"], default="analytic")
    backtest.add_argument("--n-paths", type=int, default=50_000, help="used when --engine mc")
    backtest.add_argument("--seed", type=int, default=42)
    add_output_args(backtest)
    backtest.set_defaults(func=cmd_backtest)

    run_all = subparsers.add_parser("run-all", help="Run all model families in one command")
    run_all.add_argument("--seed", type=int, default=42)

    run_all.add_argument("--mc-s0", type=float, default=195.0)
    run_all.add_argument("--mc-k", type=float, default=200.0)
    run_all.add_argument("--mc-mu", type=float, default=0.08)
    run_all.add_argument("--mc-sigma", type=float, default=0.20)
    run_all.add_argument("--mc-t", type=float, default=30 / 365)
    run_all.add_argument("--mc-n-paths", type=int, default=100_000)

    run_all.add_argument("--is-s0", type=float, default=5000.0)
    run_all.add_argument("--is-crash-fraction", type=float, default=0.20)
    run_all.add_argument("--is-sigma", type=float, default=0.15)
    run_all.add_argument("--is-t", type=float, default=5 / 252)
    run_all.add_argument("--is-n-paths", type=int, default=100_000)

    run_all.add_argument("--av-s0", type=float, default=100.0)
    run_all.add_argument("--av-k", type=float, default=105.0)
    run_all.add_argument("--av-sigma", type=float, default=0.20)
    run_all.add_argument("--av-t", type=float, default=30 / 365)
    run_all.add_argument("--av-n-paths", type=int, default=100_000)

    run_all.add_argument("--strat-s0", type=float, default=100.0)
    run_all.add_argument("--strat-k", type=float, default=105.0)
    run_all.add_argument("--strat-sigma", type=float, default=0.20)
    run_all.add_argument("--strat-t", type=float, default=30 / 365)
    run_all.add_argument("--strat-n-paths", type=int, default=100_000)
    run_all.add_argument("--strat-strata", type=int, default=10)

    run_all.add_argument(
        "--pf-observations",
        type=parse_float_list,
        default=[0.50, 0.52, 0.55, 0.58, 0.61],
    )
    run_all.add_argument("--pf-prior-prob", type=float, default=0.50)
    run_all.add_argument("--pf-n-particles", type=int, default=5_000)
    run_all.add_argument("--pf-process-vol", type=float, default=0.03)
    run_all.add_argument("--pf-obs-noise", type=float, default=0.03)

    run_all.add_argument(
        "--copula-probs",
        type=parse_float_list,
        default=[0.52, 0.53, 0.51, 0.48, 0.50],
    )
    run_all.add_argument("--copula-rho", type=float, default=0.60)
    run_all.add_argument("--copula-nu", type=int, default=4)
    run_all.add_argument("--copula-n-paths", type=int, default=200_000)

    run_all.add_argument("--abm-true-prob", type=float, default=0.65)
    run_all.add_argument("--abm-n-informed", type=int, default=10)
    run_all.add_argument("--abm-n-noise", type=int, default=50)
    run_all.add_argument("--abm-n-mm", type=int, default=5)
    run_all.add_argument("--abm-steps", type=int, default=2_000)
    add_output_args(run_all)
    run_all.set_defaults(func=cmd_run_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))
    as_csv = bool(getattr(args, "csv", False))
    if as_json and as_csv:
        parser.error("choose only one output format: --json or --csv")
    try:
        result = args.func(args)
    except Exception as exc:
        parser.error(str(exc))
        return 2
    print_result(result, as_json=as_json, as_csv=as_csv)
    return 0
