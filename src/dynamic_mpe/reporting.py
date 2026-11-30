"""Monte Carlo summaries for independently repeated trajectory experiments.

The numerical reference value is computed independently of the estimator
replications. Its Monte Carlo standard error is propagated into bias, RMSE,
and paired comparisons by the delta method. This accounts for reference
*sampling* uncertainty, not finite-difference discretization error. Coverage
MCSEs are conditional on the reported numerical reference. Additional coverage
sensitivity columns show the range obtained by moving that reference within
1.96 reference MC standard errors.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

METHODS = ("direct", "srw", "asrw", "asrw_oracle_score")
METHOD_LABELS = {
    "direct": "Direct",
    "srw": "SRW",
    "asrw": "ASRW",
    "asrw_oracle_score": "ASRW (oracle score)",
}


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _method(record: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    methods = record.get("methods", record)
    result = methods.get(name, {})
    return result if isinstance(result, Mapping) else {}


def _array(records: Sequence[Mapping[str, Any]], method: str, key: str) -> np.ndarray:
    return np.asarray([_number(_method(row, method).get(key)) for row in records])


def _sample_mcse(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1) / np.sqrt(values.size)) if values.size > 1 else float("nan")


def _clean(row: Mapping[str, Any]) -> dict[str, Any]:
    """Use null, rather than nonstandard NaN, in machine-readable summaries."""
    return {
        key: None if isinstance(value, (float, np.floating)) and not np.isfinite(value)
        else value.item() if isinstance(value, np.generic) else value
        for key, value in row.items()
    }


def _reference(reference: Mapping[str, Any]) -> tuple[float, float]:
    theta = _number(reference.get("estimate"))
    reference_se = _number(reference.get("mc_se", reference.get("se", 0.0)))
    if not np.isfinite(theta):
        raise ValueError("The independent reference must have a finite 'estimate'.")
    if not np.isfinite(reference_se) or reference_se < 0:
        raise ValueError("Reference 'mc_se' must be finite and nonnegative.")
    return theta, reference_se


def _coverage_sensitivity(lower: np.ndarray, upper: np.ndarray,
                          theta: float, reference_se: float) -> tuple[float, float]:
    """Exact range of empirical coverage over theta +/- 1.96 reference MCSE.

    This is a sensitivity calculation, not a confidence interval for coverage.
    The coverage function changes only at interval endpoints.
    """
    if lower.size == 0:
        return float("nan"), float("nan")
    if reference_se == 0:
        coverage = float(np.mean((lower <= theta) & (theta <= upper)))
        return coverage, coverage
    left, right = theta - 1.96 * reference_se, theta + 1.96 * reference_se
    knots = np.unique(np.concatenate(([left, right], lower[(lower >= left) & (lower <= right)],
                                      upper[(upper >= left) & (upper <= right)])))
    candidates = np.concatenate((knots, (knots[:-1] + knots[1:]) / 2))
    n_lower = np.searchsorted(np.sort(lower), candidates, side="right")
    n_upper = np.searchsorted(np.sort(upper), candidates, side="left")
    coverage = (n_lower - n_upper) / lower.size
    return float(np.min(coverage)), float(np.max(coverage))


def summarize(records: Sequence[Mapping[str, Any]], reference: Mapping[str, Any], *,
              metadata: Mapping[str, Any] | None = None,
              methods: Sequence[str] = METHODS, critical_value: float = 1.96) -> list[dict[str, Any]]:
    """Summarize one configuration, retaining failure counts for every method.

    Each record has ``methods[name] = {'estimate': ..., 'se': ...}``.
    A missing or nonfinite estimate counts as a failed replication. A finite
    estimate with unavailable SE still contributes to bias/RMSE/empirical SD,
    but not to coverage or mean SE. No failed method or configuration is hidden.

    ``bias_mcse`` and ``rmse_mcse`` combine replication and independent
    reference Monte Carlo uncertainty. Their ``*_conditional_mcse`` columns
    omit reference uncertainty. Both remain conditional on the reference
    finite-difference step; discretization must be assessed separately.
    """
    if critical_value <= 0 or not np.isfinite(critical_value):
        raise ValueError("critical_value must be positive and finite.")
    theta, reference_se = _reference(reference)
    result: list[dict[str, Any]] = []
    for method in methods:
        estimates = _array(records, method, "estimate")
        ses = _array(records, method, "se")
        valid_estimate = np.isfinite(estimates)
        valid_interval = valid_estimate & np.isfinite(ses) & (ses >= 0)
        x, se = estimates[valid_estimate], ses[valid_interval]
        n, n_interval = x.size, se.size
        row: dict[str, Any] = dict(metadata or {})
        row.update(method=method, n_replications=len(records), n_valid=int(n),
                   n_failed=int(len(records) - n), n_valid_intervals=int(n_interval),
                   n_failed_intervals=int(len(records) - n_interval),
                   reference_estimate=theta, reference_mc_se=reference_se,
                   critical_value=critical_value)
        if n:
            error = x - theta
            squared_error = error ** 2
            bias = float(np.mean(error))
            rmse = float(np.sqrt(np.mean(squared_error)))
            sd = float(np.std(x, ddof=1)) if n > 1 else float("nan")
            bias_replication_se = _sample_mcse(x)
            rmse_replication_se = _sample_mcse(squared_error) / (2 * rmse) if rmse else 0.0
            rmse_reference_se = abs(bias / rmse) * reference_se if rmse else reference_se
            sd_mcse = float("nan")
            if n > 1 and sd > 0:
                fourth = float(np.mean((x - np.mean(x)) ** 4))
                variance_mc_variance = max(0.0, (fourth - ((n - 3) / (n - 1)) * sd ** 4) / n)
                sd_mcse = float(np.sqrt(variance_mc_variance) / (2 * sd))
            elif n > 1 and sd == 0:
                sd_mcse = 0.0
            row.update(mean_estimate=float(np.mean(x)), bias=bias,
                       bias_conditional_mcse=bias_replication_se,
                       bias_reference_mcse=reference_se,
                       bias_mcse=float(np.hypot(bias_replication_se, reference_se)),
                       rmse=rmse, rmse_conditional_mcse=rmse_replication_se,
                       rmse_reference_mcse=rmse_reference_se,
                       rmse_mcse=float(np.hypot(rmse_replication_se, rmse_reference_se)),
                       empirical_sd=sd, empirical_sd_mcse=sd_mcse)
        else:
            row.update({key: None for key in (
                "mean_estimate", "bias", "bias_conditional_mcse", "bias_reference_mcse", "bias_mcse",
                "rmse", "rmse_conditional_mcse", "rmse_reference_mcse", "rmse_mcse",
                "empirical_sd", "empirical_sd_mcse")})
        if n_interval:
            interval_estimates = estimates[valid_interval]
            lower = interval_estimates - critical_value * se
            upper = interval_estimates + critical_value * se
            coverage = float(np.mean((lower <= theta) & (theta <= upper)))
            coverage_low, coverage_high = _coverage_sensitivity(lower, upper, theta, reference_se)
            # Wilson Monte Carlo intervals remain informative when all or none
            # of a small number of replications cover the reference.
            z2 = 1.96 ** 2
            denominator = 1 + z2 / n_interval
            centre = (coverage + z2 / (2 * n_interval)) / denominator
            half_width = 1.96 * np.sqrt(coverage * (1 - coverage) / n_interval
                                         + z2 / (4 * n_interval ** 2)) / denominator
            row.update(coverage_mc_lower=float(max(0., centre - half_width)),
                       coverage_mc_upper=float(min(1., centre + half_width)), mean_se=float(np.mean(se)), mean_se_mcse=_sample_mcse(se), coverage=coverage,
                       coverage_mcse=float(np.sqrt(coverage * (1 - coverage) / n_interval))
                       if n_interval > 1 else float("nan"),
                       coverage_reference_sensitivity_min=coverage_low,
                       coverage_reference_sensitivity_max=coverage_high)
        else:
            row.update({key: None for key in (
                "mean_se", "mean_se_mcse", "coverage", "coverage_mcse", "coverage_mc_lower", "coverage_mc_upper",
                "coverage_reference_sensitivity_min", "coverage_reference_sensitivity_max")})
        result.append(_clean(row))
    return result


def paired_comparisons(records: Sequence[Mapping[str, Any]], reference: Mapping[str, Any], *,
                       baseline: str = "asrw", comparators: Sequence[str] = ("direct", "srw"),
                       metadata: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Compare methods on identical simulated datasets and cross-fitting seeds.

    A negative ``mse_difference`` favors baseline. ``relative_rmse < 1`` also
    favors baseline. MCSEs preserve the within-replication pairing and include
    independent numerical reference sampling error. Pairs with nonfinite
    estimates are counted and excluded explicitly.
    """
    theta, reference_se = _reference(reference)
    baseline_x = _array(records, baseline, "estimate")
    output: list[dict[str, Any]] = []
    for comparator in comparators:
        comparator_x = _array(records, comparator, "estimate")
        valid = np.isfinite(baseline_x) & np.isfinite(comparator_x)
        x, y = baseline_x[valid], comparator_x[valid]
        row = dict(metadata or {})
        row.update(baseline=baseline, comparator=comparator, n_pairs=int(x.size),
                   n_unpaired=int(len(records) - x.size), reference_estimate=theta,
                   reference_mc_se=reference_se)
        if not x.size:
            row.update({key: None for key in (
                "mse_difference", "mse_difference_conditional_mcse", "mse_difference_mcse",
                "mse_difference_reference_mcse", "relative_rmse", "relative_rmse_mcse",
                "relative_rmse_conditional_mcse", "relative_rmse_reference_mcse")})
            output.append(_clean(row))
            continue
        a, b = (x - theta) ** 2, (y - theta) ** 2
        difference = a - b
        reference_component = 2 * abs(float(np.mean(x - y))) * reference_se
        conditional_se = _sample_mcse(difference)
        mse_x, mse_y = float(np.mean(a)), float(np.mean(b))
        ratio = float(np.sqrt(mse_x / mse_y)) if mse_y > 0 else float("nan")
        ratio_se = ratio_reference_se = float("nan")
        if mse_x > 0 and mse_y > 0:
            gradient = np.asarray([ratio / (2 * mse_x), -ratio / (2 * mse_y)])
            if x.size > 1:
                covariance = np.cov(np.stack((a, b)), ddof=1) / x.size
                ratio_se = float(np.sqrt(max(0, gradient @ covariance @ gradient)))
            theta_gradient = -2 * gradient @ np.asarray([np.mean(x - theta), np.mean(y - theta)])
            ratio_reference_se = float(abs(theta_gradient) * reference_se)
        row.update(mse_difference=float(np.mean(difference)),
                   mse_difference_conditional_mcse=conditional_se,
                   mse_difference_reference_mcse=reference_component,
                   mse_difference_mcse=float(np.hypot(conditional_se, reference_component)),
                   relative_rmse=ratio, relative_rmse_conditional_mcse=ratio_se,
                   relative_rmse_reference_mcse=ratio_reference_se,
                   relative_rmse_mcse=float(np.hypot(ratio_se, ratio_reference_se)))
        output.append(_clean(row))
    return output


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _latex_escape(value: Any) -> str:
    text = str(value)
    for character, replacement in (("\\", r"\textbackslash{}"), ("&", r"\&"),
                                    ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(character, replacement)
    return text


def _format(value: Any, digits: int = 3) -> str:
    number = _number(value)
    return f"{number:.{digits}f}" if np.isfinite(number) else "--"


def _with_mcse(value: Any, mcse: Any) -> str:
    return f"{_format(value)} ({_format(mcse)})"


def write_latex_table(rows: Sequence[Mapping[str, Any]], path: str | Path, *,
                      paired: bool = False) -> Path:
    """Write a standalone booktabs tabular fragment for manuscript inclusion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = [key for key in ("design", "T", "n", "p", "gamma")
                if any(key in row for row in rows)]
    if "T" not in metadata and any("horizon" in row for row in rows):
        metadata.insert(1 if "design" in metadata else 0, "horizon")
    if paired:
        headings = [*metadata, "Comparison", "Pairs", r"$\Delta$ MSE (MCSE)",
                    "Relative RMSE (MCSE)"]
    else:
        headings = [*metadata, "Estimator", "Valid/total", "Bias (MCSE)", "RMSE (MCSE)",
                    "Emp. SD", "Mean SE", "Coverage (MCSE)"]
    lines = [r"% Generated from completed replication records. Parentheses contain Monte Carlo SEs.",
             r"% Reference MC sampling error is included in bias/RMSE MCSEs; discretization error is not.",
             r"% Coverage MCSE is conditional on the numerical reference; see CSV for reference sensitivity.",
             r"\begin{tabular}{" + "l" * len(headings) + "}", r"\toprule",
             " & ".join(headings) + r" \\", r"\midrule"]
    previous = None
    for row in rows:
        group = tuple(row.get(key) for key in metadata)
        if previous is not None and previous != group:
            lines.append(r"\addlinespace")
        previous = group
        prefix = [_latex_escape(row.get(key, "")) for key in metadata]
        if paired:
            comparison = f"{METHOD_LABELS.get(str(row.get('baseline')), row.get('baseline'))} / " \
                         f"{METHOD_LABELS.get(str(row.get('comparator')), row.get('comparator'))}"
            values = [comparison, str(row.get("n_pairs", 0)),
                      _with_mcse(row.get("mse_difference"), row.get("mse_difference_mcse")),
                      _with_mcse(row.get("relative_rmse"), row.get("relative_rmse_mcse"))]
        else:
            values = [METHOD_LABELS.get(str(row.get("method")), str(row.get("method"))),
                      f"{row.get('n_valid', 0)}/{row.get('n_replications', 0)}",
                      _with_mcse(row.get("bias"), row.get("bias_mcse")),
                      _with_mcse(row.get("rmse"), row.get("rmse_mcse")),
                      _format(row.get("empirical_sd")), _format(row.get("mean_se")),
                      _with_mcse(row.get("coverage"), row.get("coverage_mcse"))]
        lines.append(" & ".join(prefix + values) + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular}", ""))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_table_bundle(summary_rows: Sequence[Mapping[str, Any]],
                       comparison_rows: Sequence[Mapping[str, Any]],
                       output_dir: str | Path) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    return {
        "summary_csv": write_csv(summary_rows, output / "summary.csv"),
        "summary_tex": write_latex_table(summary_rows, output / "summary.tex"),
        "paired_csv": write_csv(comparison_rows, output / "paired_comparisons.csv"),
        "paired_tex": write_latex_table(comparison_rows, output / "paired_comparisons.tex", paired=True),
    }
