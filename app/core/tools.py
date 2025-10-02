"""Financial calculation utilities."""

def compute_cagr(values):
    """Compute the compound annual growth rate (CAGR).

    Parameters
    ----------
    values : list of float
        A sequence of numeric values ordered in time. At least two
        values must be provided.

    Returns
    -------
    float
        The CAGR expressed as a decimal. Returns 0.0 if the input is
        invalid.
    """
    if not values or len(values) < 2:
        return 0.0
    try:
        start = float(values[0])
        end = float(values[-1])
        n = len(values) - 1
        if start <= 0 or end <= 0:
            return 0.0
        cagr = (end / start) ** (1.0 / n) - 1.0
        return cagr
    except Exception:
        return 0.0


def compute_ratio(metric_a, metric_b):
    """Compute the ratio between two metrics.

    If the denominator is zero this function returns 0.0 to avoid
    division errors.
    """
    try:
        a = float(metric_a)
        b = float(metric_b)
        if b == 0.0:
            return 0.0
        return a / b
    except Exception:
        return 0.0


def compare_kpis(companies, metric):
    """Compare a KPI across multiple companies.

    Parameters
    ----------
    companies : list of dict
        Each dict should contain a company name under the key ``name``
        and the metric values under ``metrics``.
    metric : str
        The metric key to compare, for example ``revenue`` or ``ebit``.

    Returns
    -------
    dict
        A mapping of company names to the value of the requested
        metric. Missing metrics default to 0.0.
    """
    comparison = {}
    for company in companies:
        try:
            name = company.get("name", "Unknown")
            metrics = company.get("metrics", {})
            value = float(metrics.get(metric, 0.0))
            comparison[name] = value
        except Exception:
            comparison[company.get("name", "Unknown")] = 0.0
    return comparison