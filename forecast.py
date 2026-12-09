"""Course project: fixed-origin forecasts of US stock closing prices in USD."""
import argparse
import csv
import json
import math
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parent
OTHER_METHODS = ROOT / "other_methods"
SYMBOLS = ("NVDA", "MU", "INTC")
SMOOTHING_WEIGHTS = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
# Tune these fixed Holt settings before comparing methods on later training dates.
HOLT_SETTINGS = {f"holt_a{alpha:g}_b{beta:g}": (alpha, beta)
                 for alpha, beta in product(SMOOTHING_WEIGHTS, repeat=2)}
MOVING_WINDOWS = {f"moving_average_{window}": window for window in (5, 10, 20)}
PREVIOUS_COURSE_MODELS = (
    "naive", "moving_average_5", "linear_trend", "ar1", "ar1_change", "ses",
    "trend_residual_ar1", "moving_average_10", "moving_average_20", *HOLT_SETTINGS,
)
MODELS = (*PREVIOUS_COURSE_MODELS, "exponential_trend", "quadratic_trend", "ar2_change")
ML_MODELS = ("ridge", "random_forest", "rbf_svr")
BAR_MODELS = {"bars_svr": "rbf_svr", "bars_ridge": "ridge", "bars_forest": "random_forest"}
ML_LOOKBACK = 5
START = date(2026, 9, 1)
ORIGIN = date(2026, 11, 13)
END = date(2026, 12, 18)
HOLIDAYS = {date(2026, 9, 7), date(2026, 11, 26)}
CACHE = ROOT / "closing_prices.csv"


def sessions(start, end):
    return [d for i in range((end - start).days + 1)
            if (d := start + timedelta(days=i)).weekday() < 5 and d not in HOLIDAYS]


def utc_midnight(day):
    return int(datetime.combine(day, time(), timezone.utc).timestamp())


def fetch_prices(symbol, start, end):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?period1={utc_midnight(start)}&period2={utc_midnight(end + timedelta(days=1))}"
           "&interval=1d&includePrePost=false&events=splits")
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=30) as response:
        data = json.load(response)["chart"]["result"][0]
    if data["meta"]["symbol"] != symbol or data["meta"]["currency"] != "USD":
        raise ValueError(f"Unexpected instrument or currency for {symbol}")
    if data.get("events", {}).get("splits"):
        raise ValueError(f"Review the split and price units for {symbol} before proceeding")
    prices = {}
    for ts, close in zip(data["timestamp"], data["indicators"]["quote"][0]["close"], strict=True):
        day = datetime.fromtimestamp(ts, timezone.utc).date()
        if close is None or not math.isfinite(close) or close <= 0 or day in prices:
            raise ValueError(f"Invalid or duplicate close for {symbol} on {day}")
        prices[day] = round(close, 2)
    if set(prices) != set(sessions(start, end)):
        missing = sorted(set(sessions(start, end)) - set(prices))
        raise ValueError(f"Unexpected trading dates for {symbol}. Missing: {missing}")
    return prices


def write_table(path, columns, rows):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    tmp.replace(path)


def read_cache():
    with CACHE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    dates = [date.fromisoformat(r["date"]) for r in rows]
    if not dates or dates != sessions(START, dates[-1]) or not ORIGIN <= dates[-1] <= END:
        raise ValueError("Price cache has incomplete or unexpected dates")
    prices = {s: {d: float(r[s]) for d, r in zip(dates, rows)} for s in SYMBOLS}
    if any(not math.isfinite(x) or x <= 0 for series in prices.values() for x in series.values()):
        raise ValueError("Price cache contains invalid values")
    return prices


def refresh(as_of):
    # Request completed historical sessions only. Same-day updates are available from 22:00 UTC.
    now = datetime.now(timezone.utc)
    latest = now.date() if now.hour >= 22 else now.date() - timedelta(days=1)
    if not ORIGIN <= as_of <= min(latest, END):
        raise ValueError("Choose a completed date within the assignment period")
    prices = read_cache() if CACHE.exists() else {s: {} for s in SYMBOLS}
    last = max(prices[SYMBOLS[0]], default=START - timedelta(days=1))
    if as_of < last:
        raise ValueError("Requested date precedes cached data")
    new_dates = sessions(last + timedelta(days=1), as_of)
    if not new_dates:
        return
    for symbol in SYMBOLS:
        prices[symbol].update(fetch_prices(symbol, new_dates[0], new_dates[-1]))
    write_table(CACHE, ("date", *SYMBOLS),
                ([d, *(f"{prices[s][d]:.2f}" for s in SYMBOLS)] for d in sorted(prices[SYMBOLS[0]])))


class IneligibleForecast(ValueError):
    """A candidate fit cannot supply a stable, positive price forecast."""


def check_ar_stability(regression):
    phi = float(regression.coef_[0])
    if abs(phi) >= 1:
        raise IneligibleForecast(f"AR coefficient {phi:.6f} has absolute value >= 1")


def smoothing_forecast(y, horizon, with_trend, damping=1.0, *, fixed_weights=None):
    """Use fixed smoothing weights or select them by one-step training SSE."""
    alphas, betas = SMOOTHING_WEIGHTS, SMOOTHING_WEIGHTS if with_trend else (0.0,)
    if fixed_weights is not None:
        alpha, beta = fixed_weights
        alphas, betas = (alpha,), (beta,)
    best_sse = math.inf
    for alpha in alphas:
        for beta in betas:
            level, trend = y[0], 0.0
            sse = 0.0
            for observed in y[1:]:
                damped_trend = damping * trend
                prior = level + damped_trend
                error = observed - prior
                sse += error ** 2
                new_level = alpha * observed + (1 - alpha) * prior
                trend = beta * (new_level - level) + (1 - beta) * damped_trend
                level = new_level
            if sse < best_sse:
                best_sse = sse
                best_level, best_trend = level, trend
    trend_steps = np.cumsum(damping ** np.arange(1, horizon + 1))
    return best_level + trend_steps * best_trend


def forecast_daily_changes(training_closes, horizon):
    """用訓練期學習相鄰交易日價差的關係，從最後收盤價向後預測。"""
    changes = np.diff(training_closes)

    # 每列代表一個訓練樣本：特徵為前一天的價差，標籤為下一天的價差。
    X_train = changes[:-1].reshape(-1, 1)
    y_train = changes[1:]
    model = LinearRegression(fit_intercept=False)
    model.fit(X_train, y_train)
    check_ar_stability(model)

    # Topic 3 的一階差分及自迴歸。多步預測以模型的前一步輸出作為下一步輸入。
    last_change = changes[-1]
    last_close = training_closes[-1]
    forecast_closes = []
    for _ in range(horizon):
        last_change = model.predict([[last_change]])[0]
        last_close += last_change
        forecast_closes.append(last_close)
    return np.array(forecast_closes)


def trend_forecast(y, horizon, correct_residuals=False):
    train_days = np.arange(1, len(y) + 1).reshape(-1, 1)
    future_days = np.arange(len(y) + 1, len(y) + horizon + 1).reshape(-1, 1)
    trend = LinearRegression().fit(train_days, y)
    path = trend.predict(future_days)
    if correct_residuals:
        # The fitted trend includes an intercept, so its training residuals have zero mean.
        residuals = y - trend.predict(train_days)
        correction = LinearRegression(fit_intercept=False)
        correction.fit(residuals[:-1].reshape(-1, 1), residuals[1:])
        check_ar_stability(correction)
        phi = correction.coef_[0]
        path += residuals[-1] * phi ** np.arange(1, horizon + 1)
    return path


def predict(model, y, horizon):
    if model == "exponential_trend":
        return np.exp(trend_forecast(np.log(y), horizon))
    if model == "quadratic_trend":
        t = np.arange(len(y))
        future = np.arange(len(y), len(y) + horizon)
        trend = LinearRegression().fit(np.column_stack((t, t ** 2)), y)
        return trend.predict(np.column_stack((future, future ** 2)))
    if model == "ar2_change":
        changes = np.diff(y)
        lags = np.column_stack((changes[1:-1], changes[:-2]))
        reg = LinearRegression().fit(lags, changes[2:])
        phi1, phi2 = reg.coef_
        if np.max(np.abs(np.roots([1, -phi1, -phi2]))) >= 1:
            raise IneligibleForecast("unstable AR(2) price changes")
        latest, previous = changes[-1], changes[-2]
        future_changes = []
        for _ in range(horizon):
            latest, previous = reg.intercept_ + phi1 * latest + phi2 * previous, latest
            future_changes.append(latest)
        return y[-1] + np.cumsum(future_changes)
    if model in HOLT_SETTINGS:
        return smoothing_forecast(y, horizon, with_trend=True, fixed_weights=HOLT_SETTINGS[model])
    if model == "holt_damped":
        # Fixed before scoring: a local slope halves after five trading sessions.
        return smoothing_forecast(y, horizon, with_trend=True, damping=0.5 ** (1 / 5))
    if model in ("ses", "holt"):
        return smoothing_forecast(y, horizon, with_trend=(model == "holt"))
    if model == "ar1_change":
        return forecast_daily_changes(y, horizon)
    if model == "naive":
        return np.repeat(y[-1], horizon)
    if model in MOVING_WINDOWS:
        return np.repeat(y[-MOVING_WINDOWS[model]:].mean(), horizon)
    if model == "linear_trend":
        return trend_forecast(y, horizon)
    if model == "naive_drift":
        # The one-step errors of the last-close benchmark are the daily price changes.
        return y[-1] + np.arange(1, horizon + 1) * np.mean(np.diff(y))
    if model in ("trend_residual_ar1", "naive_trend_ensemble"):
        corrected = trend_forecast(y, horizon, correct_residuals=True)
        if model == "naive_trend_ensemble":
            return (y[-1] + corrected) / 2
        return corrected
    if model == "ar1":
        price_model = LinearRegression().fit(y[:-1].reshape(-1, 1), y[1:])
        check_ar_stability(price_model)
        price = y[-1]
        path = []
        for _ in range(horizon):
            price = price_model.predict([[price]])[0]
            path.append(price)
        return np.array(path)
    raise ValueError(model)


def market_features(training_prices, symbol):
    """Features on row t use only the three closing prices through session t."""
    panel = np.log(np.column_stack([training_prices[ticker] for ticker in SYMBOLS]))
    stock = SYMBOLS.index(symbol)
    daily_returns = np.diff(panel, axis=0)
    lookback = ML_LOOKBACK
    five_day = panel[lookback:] - panel[:-lookback]
    peer_return = np.delete(five_day, stock, axis=1).mean(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(daily_returns[:, stock], lookback)
    features = np.full((len(panel), 4), np.nan)
    features[lookback:] = np.column_stack((
        daily_returns[lookback - 1:, stock], five_day[:, stock],
        windows.std(axis=1), peer_return,
    ))
    return features


def price_volume_features(training_prices, base_features):
    """Build trailing features for the same verified training sessions as the closes."""
    dates = sessions(START, ORIGIN)
    with (ROOT / "training_bars.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for symbol in SYMBOLS:
        bars = [row for row in rows if row["ticker"] == symbol]
        if [row["date"] for row in bars] != [str(d) for d in dates]:
            raise ValueError(f"Unexpected bar dates for {symbol}")
        opening, high, low, close, volume = np.array([
            [float(row[key]) for key in ("open", "high", "low", "close", "volume")]
            for row in bars
        ]).T
        if not np.array_equal(close, training_prices[symbol]):
            raise ValueError(f"Training close and price/volume snapshot disagree for {symbol}")
        valid = ((low > 0) & (volume > 0) & np.isfinite(volume) & np.isfinite(high)
                 & (low <= np.minimum(opening, close)) & (np.maximum(opening, close) <= high))
        if not valid.all():
            raise ValueError(f"Invalid OHLCV data for {symbol}")
        location = np.divide(2 * close - high - low, high - low,
                             out=np.zeros_like(close), where=high > low)
        intraday = np.log(close / opening)
        extra = np.full((len(bars), 3), np.nan)
        for i in range(ML_LOOKBACK, len(bars)):
            trailing = slice(i - ML_LOOKBACK + 1, i + 1)
            extra[i] = (
                np.average(location[trailing], weights=volume[trailing]),
                intraday[trailing].mean(),
                np.log(volume[i] / volume[i - ML_LOOKBACK:i].mean()),
            )
        result[symbol] = np.column_stack((base_features[symbol], extra))
    return result


def ml_examples(prices, features, max_lead):
    """Create only origin/lead pairs whose labels are observable in this slice."""
    log_prices = np.log(prices)
    blocks, targets = [], []
    for lead in range(1, min(max_lead, len(prices) - ML_LOOKBACK - 1) + 1):
        observed = features[ML_LOOKBACK:-lead]
        lead_feature = np.full(len(observed), np.log1p(lead))
        blocks.append(np.column_stack((observed, lead_feature)))
        change = log_prices[ML_LOOKBACK + lead:] - log_prices[ML_LOOKBACK:-lead]
        targets.append(change / np.sqrt(lead))

    return np.vstack(blocks), np.concatenate(targets)


def ml_estimator(name):
    if name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    elif name == "rbf_svr":
        model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=0.05, epsilon=0.01))
    elif name == "random_forest":
        model = RandomForestRegressor(n_estimators=64, max_depth=3, min_samples_leaf=8,
                                      random_state=42, n_jobs=1)
    else:
        raise ValueError(name)
    return model


def lead_features(last_features, steps):
    leads = np.arange(1, steps + 1)
    latest = np.repeat(last_features.reshape(1, -1), steps, axis=0)
    return np.column_stack((latest, np.log1p(leads)))


def predict_leads(model, last_price, last_features, steps):
    future = lead_features(last_features, steps)
    return last_price * np.exp(model.predict(future) * np.sqrt(np.arange(1, steps + 1)))


def tune_svr(prices, features, sizes, horizon):
    """Select fixed-grid parameters from completed, training-only rolling predictions."""
    grid = list(product(
        (0.05, 0.01, 0.2, 0.5, 1.0),           # C
        (0.01, 0.003, 0.025, 0.001, 0.05),     # epsilon
        ("scale", 0.05, 0.5, 0.01, 1.0),       # gamma
    ))
    squared_errors = np.zeros((len(grid), horizon))
    absolute_pct_errors = np.zeros_like(squared_errors)
    counts = np.zeros(horizon, dtype=int)
    for n in sizes:
        steps = min(horizon, len(prices) - n)
        inputs, targets = ml_examples(prices[:n], features[:n], horizon)
        scaler = StandardScaler().fit(inputs)
        inputs = scaler.transform(inputs)
        future = scaler.transform(lead_features(features[n - 1], steps))
        sqrt_lead = np.sqrt(np.arange(1, steps + 1))
        actual = prices[n:n + steps]
        for j, (cost, epsilon, gamma) in enumerate(grid):
            model = SVR(C=cost, epsilon=epsilon, gamma=gamma).fit(inputs, targets)
            path = prices[n - 1] * np.exp(model.predict(future) * sqrt_lead)
            error = path - actual
            squared_errors[j, :steps] += error ** 2
            absolute_pct_errors[j, :steps] += 100 * np.abs(error / actual)
        counts[:steps] += 1
    cv_rmse = np.sqrt((squared_errors / counts).mean(axis=1))
    cv_mape = (absolute_pct_errors / counts).mean(axis=1)
    rmse_best = int(np.argmin(cv_rmse))
    mape_best = int(np.argmin(cv_mape))

    inputs, targets = ml_examples(prices, features, horizon)
    paths = {}
    for index in {rmse_best, mape_best}:
        cost, epsilon, gamma = grid[index]
        model = make_pipeline(StandardScaler(), SVR(C=cost, epsilon=epsilon, gamma=gamma))
        model.fit(inputs, targets)
        paths[index] = np.round(predict_leads(model, prices[-1], features[-1], horizon), 2)
    trials = [
        [*setting, cv_rmse[i], int(i == rmse_best), cv_mape[i], int(i == mape_best)]
        for i, setting in enumerate(grid)
    ]
    return paths[rmse_best], paths[mape_best], trials


def frozen_svr_paths(prices, feature_sets, trials, horizon):
    """Refit only the two archived training-CV winners, with their original features."""
    results = []
    for flag in ("selected", "selected_by_mape"):
        row, = [r for r in trials if r[flag] == "1"]
        features = feature_sets[row["features"]]
        gamma = "scale" if row["gamma"] == "scale" else float(row["gamma"])
        model = make_pipeline(StandardScaler(), SVR(C=float(row["C"]), epsilon=float(row["epsilon"]), gamma=gamma))
        inputs, targets = ml_examples(prices, features, horizon)
        model.fit(inputs, targets)
        results.append(np.round(predict_leads(model, prices[-1], features[-1], horizon), 2))
    return results


def xgb_estimator(depth, rate, trees):
    from xgboost import XGBRegressor
    return XGBRegressor(
        n_estimators=trees, max_depth=depth, learning_rate=rate,
        objective="reg:squarederror", base_score=0.0, min_child_weight=5,
        tree_method="hist", n_jobs=1, random_state=42,
    )


def tune_xgboost(prices, feature_sets, sizes, horizon):
    """Compare shallow boosted trees using completed training-only forecasts."""
    tree_counts = (32, 96)
    grid = list(product(feature_sets, (1, 2, 3), (0.03, 0.1), tree_counts))
    pct = {setting: np.zeros(horizon) for setting in grid}
    squared = {setting: np.zeros(horizon) for setting in grid}
    fold_errors = {setting: [] for setting in grid}
    counts = np.zeros(horizon, dtype=int)

    for n in sizes:
        steps = min(horizon, len(prices) - n)
        actual = prices[n:n + steps]
        counts[:steps] += 1
        sqrt_leads = np.sqrt(np.arange(1, steps + 1))
        for name, features in feature_sets.items():
            inputs, targets = ml_examples(prices[:n], features[:n], horizon)
            future = lead_features(features[n - 1], steps)
            for depth, rate in product((1, 2, 3), (0.03, 0.1)):
                model = xgb_estimator(depth, rate, max(tree_counts)).fit(inputs, targets)
                for trees in tree_counts:
                    # Boosting is additive: the first 32 trees are the 32-round candidate.
                    changes = model.predict(future, iteration_range=(0, trees))
                    path = prices[n - 1] * np.exp(changes * sqrt_leads)
                    error = path - actual
                    setting = (name, depth, rate, trees)
                    # Match the cent-denominated component prices used by fit_ensemble.
                    fold_errors[setting].append((np.round(path, 2) - actual) / actual)
                    pct[setting][:steps] += 100 * np.abs(error / actual)
                    squared[setting][:steps] += error ** 2

    mape = {setting: np.mean(pct[setting] / counts) for setting in grid}
    winner = min(grid, key=mape.__getitem__)
    name, depth, rate, trees = winner
    features = feature_sets[name]
    inputs, targets = ml_examples(prices, features, horizon)
    model = xgb_estimator(depth, rate, trees).fit(inputs, targets)
    path = predict_leads(model, prices[-1], features[-1], horizon)
    trials = [[*cfg, np.sqrt(np.mean(squared[cfg] / counts)), mape[cfg], int(cfg == winner)] for cfg in grid]
    return np.round(path, 2), mape[winner], trials, np.concatenate(fold_errors[winner])


def machine_learning_path(name, prices, features, steps, max_lead):
    X, target = ml_examples(prices, features, max_lead)
    model = ml_estimator(name).fit(X, target)
    return predict_leads(model, prices[-1], features[-1], steps)


def pooled_svr_paths(training_prices, features, horizon):
    """Fit once per time cutoff, then forecast all stocks using the shared model."""
    paths = {symbol: {} for symbol in SYMBOLS}
    n_days = len(training_prices[SYMBOLS[0]])
    for n in range(20, n_days + 1):
        samples = [ml_examples(training_prices[s][:n], features[s][:n], horizon) for s in SYMBOLS]
        blocks, targets = zip(*samples)
        model = ml_estimator("rbf_svr").fit(np.vstack(blocks), np.concatenate(targets))
        steps = horizon if n == n_days else min(horizon, n_days - n)
        for s in SYMBOLS:
            paths[s][n] = predict_leads(model, training_prices[s][n - 1], features[s][n - 1], steps)
    return paths


def rmse(actual, forecast):
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def choose(y, horizon, features=None, pooled_paths=None, bar_features=None, *, fold_errors=None,
           cv_mapes=None, models=None, first_origin=20):
    # Each training origin contributes all observable leads, up to the target horizon.
    sizes = list(range(first_origin, len(y)))
    if horizon < 1 or len(y) < first_origin + horizon:
        raise ValueError("Too few training sessions to backtest the full horizon")
    scores, forecasts, exclusions = {}, {}, {}
    candidates = MODELS if features is None else ("naive", "holt_damped", *ML_MODELS)
    if models is not None:
        candidates = models
    if pooled_paths is not None:
        candidates = (*candidates, "pooled_svr")
    if bar_features is not None:
        candidates = (*candidates, *BAR_MODELS)
    for model in candidates:
        relative_errors = []
        squared_errors = np.zeros(horizon)
        absolute_pct_errors = np.zeros(horizon)
        counts = np.zeros(horizon, dtype=int)
        for n in [*sizes, len(y)]:
            final_fit = n == len(y)
            steps = horizon if final_fit else min(horizon, len(y) - n)
            try:
                if model == "pooled_svr":
                    path = pooled_paths[n]
                elif model in BAR_MODELS:
                    path = machine_learning_path(BAR_MODELS[model], y[:n], bar_features[:n], steps, horizon)
                elif model in ML_MODELS:
                    path = machine_learning_path(model, y[:n], features[:n], steps, horizon)
                else:
                    path = predict(model, y[:n], steps)
                if not np.isfinite(path).all() or (path <= 0).any():
                    raise IneligibleForecast("nonpositive or nonfinite price forecast")
            except IneligibleForecast as exc:
                exclusions[model] = f"training session {n}: {exc}"
                break
            if final_fit:
                forecasts[model] = np.round(path, 2)
            else:
                actual = y[n:n + steps]
                if fold_errors is not None:
                    relative_errors.append((np.round(path, 2) - actual) / actual)
                squared_errors[:steps] += (path - actual) ** 2
                if cv_mapes is not None:
                    absolute_pct_errors[:steps] += 100 * np.abs((path - actual) / actual)
                counts[:steps] += 1
        if final_fit:
            # Equal weight per lead, despite more examples for short horizons.
            scores[model] = float(np.sqrt(np.mean(squared_errors / counts)))
            if cv_mapes is not None and model in forecasts:
                cv_mapes[model] = float(np.mean(absolute_pct_errors / counts))
        if fold_errors is not None and model in forecasts:
            fold_errors[model] = np.concatenate(relative_errors)
    # Keep the original ML-only RMSE winner as the single-model comparison.
    eligible = [m for m in candidates if m in forecasts and (features is None or m not in ("naive", "holt_damped"))]
    if not eligible:
        raise ValueError(f"No eligible forecasting model: {exclusions}")
    winner = min(eligible, key=scores.__getitem__)
    return winner, scores, sizes, forecasts, exclusions


def fit_ensemble(fold_errors, paths, sizes, n_train, horizon, *, lead_slice=slice(None)):
    """Minimize training-fold MAPE, weighting each requested forecast lead equally."""
    names = tuple(fold_errors)
    segment = np.arange(horizon)[lead_slice]
    # Match the origin-major order of the stored predictions before filtering.
    leads = np.concatenate([np.arange(min(horizon, n_train - n)) for n in sizes])
    mask = np.isin(leads, segment)
    leads = leads[mask]
    errors = csr_matrix(np.column_stack([fold_errors[name][mask] for name in names]))
    row_weights = 1.0 / (len(segment) * np.bincount(leads)[leads])
    weights, mape = minimum_mape_weights(errors, row_weights)
    forecast = np.column_stack([paths[name][lead_slice] for name in names]) @ weights
    return dict(zip(names, weights, strict=True)), np.round(forecast, 2), mape


def minimum_mape_weights(errors, row_weights):
    # One nonnegative slack per forecast bounds the absolute ensemble error.
    n_rows, n_models = errors.shape
    negative_identity = -eye(n_rows, format="csr")
    constraints = vstack([hstack([errors, negative_identity]), hstack([-errors, negative_identity])])
    solution = linprog(
        np.r_[np.zeros(n_models), row_weights],
        A_ub=constraints, b_ub=np.zeros(2 * n_rows),
        A_eq=[np.r_[np.ones(n_models), np.zeros(n_rows)]], b_eq=[1.0],
        bounds=(0, None), method="highs",
    )
    if not solution.success:
        raise RuntimeError(f"Ensemble weight fit failed: {solution.message}")
    return solution.x[:n_models], 100 * solution.fun


def select_required(y, horizon, candidates):
    split = len(y) - horizon
    early = choose(y[:split], min(horizon, split - 20), models=HOLT_SETTINGS)
    finalists = [m for m in candidates if m not in HOLT_SETTINGS or m == early[0]]
    late = choose(y, horizon, models=finalists, first_origin=split)
    return early, finalists, late


def compare_segment_counts(pair_errors, pair_paths, sizes, n_train, horizon, *, min_segment_days=1):
    """Return the best training-fold partition for each count and select among them."""
    @lru_cache(maxsize=None)
    def fit_range(start, stop):
        return fit_ensemble(pair_errors, pair_paths, sizes, n_train, horizon,
                            lead_slice=slice(start, stop))

    def rank(cuts):
        edges = (0, *cuts, horizon)
        # Every lead contributes equally to the full-horizon training MAPE.
        # Resolve numerical ties by preferring more even lengths, then earlier cuts.
        weighted_loss = 0.0
        squared_lengths = 0
        for start, stop in zip(edges, edges[1:]):
            length = stop - start
            weighted_loss += length * fit_range(start, stop)[2]
            squared_lengths += length * length
        return round(float(weighted_loss / horizon), 10), squared_lengths, cuts

    def eligible(cuts):
        edges = (0, *cuts, horizon)
        return all(stop - start >= min_segment_days for start, stop in zip(edges, edges[1:]))

    partitions, scores = {}, {}
    for count in range(1, min(6, horizon // min_segment_days) + 1):
        candidates = combinations(range(1, horizon), count - 1)
        cuts = min(filter(eligible, candidates), key=rank)
        edges = (0, *cuts, horizon)
        partitions[count] = [(start, stop, *fit_range(start, stop)) for start, stop in zip(edges, edges[1:])]
        scores[count] = rank(cuts)[0]
    selected_count = min(scores, key=lambda count: (scores[count], count))
    return partitions, scores, selected_count


def fit_stage_candidates(early, features, pooled_front, horizon):
    """Fit all three minimum-length plans on the supplied history only."""
    errors = {}
    single, _, sizes, paths, _ = choose(early, horizon, features["close"], pooled_front,
                                        features["ohlcv"], fold_errors=errors)
    early_xgb, _, trials, xgb_errors = tune_xgboost(early, features, sizes, horizon)
    feature_name, depth, rate, trees = next(row[:4] for row in trials if row[-1])
    candidates = {}
    for minimum in (1, 2, 3):
        partitions, scores, count = compare_segment_counts(
            {single: errors[single], "xgboost": xgb_errors}, {single: paths[single], "xgboost": early_xgb},
            sizes, len(early), horizon, min_segment_days=minimum)
        candidates[minimum] = (partitions[count], scores[count])
    return candidates, single, (feature_name, depth, rate, trees)


def score_rolling_windows(symbol, prices, train_dates, fitted_by_cut, cuts, days, *,
                          errors_by_date=None, fold_summary=None):
    scores = {m: [] for m in (1, 2, 3)}
    rows = []
    for cut in cuts:
        plans, base_model, xgb_setting = fitted_by_cut[cut]
        actual = prices[cut:cut + days]
        for minimum, (plan, early_mape) in plans.items():
            predicted = np.concatenate([segment[3] for segment in plan])[:days]
            relative_errors = np.abs(predicted - actual) / actual
            score = 100 * np.mean(relative_errors)
            if errors_by_date is not None:
                by_date = errors_by_date.setdefault(minimum, {})
                for lead, error in enumerate(relative_errors, start=1):
                    day = train_dates[cut + lead - 1]
                    by_date.setdefault(day, []).append((train_dates[cut - 1], lead, 100 * error))
            scores[minimum].append(score)
            if fold_summary is not None:
                fold_summary.append([symbol, days, len(cuts), minimum, train_dates[cut-1],
                                     train_dates[cut], train_dates[cut+days-1], score])
            for start, stop, weights, _, _ in plan:
                rows.append([symbol, train_dates[cut-1], train_dates[cut], train_dates[cut+days-1],
                             minimum, len(plan), start+1, stop, base_model, weights[base_model],
                             weights["xgboost"], *xgb_setting, early_mape, score])
    means = {m: np.mean(values) for m, values in scores.items()}
    winner = min(means, key=lambda m: (round(means[m], 10), -m))
    trials = [[*row, means[row[4]], int(row[4] == winner)] for row in rows]
    return winner, means, trials


def select_by_date(symbol, errors_by_date, *, lead_power=0, inverse_lead=False):
    """Give each date equal weight and normalize lead ** lead_power within that date."""
    if inverse_lead:
        lead_power = -1
    scores, rows = {}, []
    for minimum, by_date in errors_by_date.items():
        daily_scores = []
        for day, records in sorted(by_date.items()):
            leads = np.array([lead for _, lead, _ in records], dtype=float)
            weights = leads ** lead_power
            weights /= weights.sum()
            daily_mape = np.dot(weights, [error for _, _, error in records])
            daily_scores.append(daily_mape)
            row = [symbol, minimum, day, len(records), daily_mape]
            if lead_power != 0:
                for (cutoff, lead, error), weight in zip(records, weights, strict=True):
                    rows.append([*row, cutoff, lead, error, weight])
            else:
                rows.append(row)
        scores[minimum] = np.mean(daily_scores)
    winner = min(scores, key=lambda m: (round(scores[m], 10), -m))
    for row in rows:
        minimum = row[1]
        row.extend([scores[minimum], int(minimum == winner)])
    return winner, scores, rows


def select_window_length(symbol, prices, train_dates, fitted_by_cut, window_cuts, *, equal_windows=False):
    """Rank window/minimum pairs by training-only MAPE with the requested averaging unit."""
    scores = {}
    audit = []
    for days, cuts in window_cuts.items():
        errors = None if equal_windows else {}
        _, window_scores, _ = score_rolling_windows(
            symbol, prices, train_dates, fitted_by_cut, cuts, days, errors_by_date=errors,
            fold_summary=audit if equal_windows else None)
        if not equal_windows:
            _, window_scores, daily_rows = select_by_date(symbol, errors)
            for _, minimum, day, count, daily_mape, mape, _ in daily_rows:
                audit.append([symbol, days, len(cuts), minimum, day, count, daily_mape, mape])
        scores.update({(days, minimum): score for minimum, score in window_scores.items()})
    # For numerical ties retain the established five-day window, then prefer a longer minimum.
    best = min(scores, key=lambda p: (round(scores[p], 10), abs(p[0] - 5), -p[1], p[0]))
    for row in audit:
        pair = row[1], row[3]
        if equal_windows:
            row.append(scores[pair])
        row.append(int(pair == best))
    return best, scores, audit


def select_five_day_weight(fold_means):
    """Jointly minimize training MAPE over minimum durations and window weights."""
    scores = {}
    for minimum, (three, five, seven) in fold_means.items():
        side_mean = (three + seven) / 2
        for percent in range(101):
            weight = percent / 100
            scores[minimum, percent] = weight * five + (1 - weight) * side_mean
    # Keep the existing minimum-duration tie rule, then take the smaller five-day weight.
    best = min(scores, key=lambda pair: (round(scores[pair], 10), -pair[0], pair[1]))
    return best, scores


def select_weight_on_later_dates(symbol, prices, dates, fitted_by_cut, first_cut, late_cut):
    """Select a duration per weight on the early dates, then compare the frozen choices."""
    early_means = {m: [] for m in (1, 2, 3)}
    for days in (3, 5, 7):
        cuts = range(first_cut, late_cut - days + 1, 2)
        _, scores, _ = score_rolling_windows(symbol, prices[:late_cut], dates[:late_cut],
                                              fitted_by_cut, cuts, days)
        for m in early_means:
            early_means[m].append(scores[m])
    _, early_scores = select_five_day_weight(early_means)
    choices = {pct: min(early_means, key=lambda m: (round(early_scores[m, pct], 10), -m))
               for pct in range(101)}

    # All candidates forecast the same later targets from the same origin.
    actual = prices[late_cut:]
    plans = fitted_by_cut[late_cut][0]
    forecasts = {m: np.concatenate([segment[3] for segment in plan])[:len(actual)]
                 for m, (plan, _) in plans.items()}
    errors = {m: 100 * np.abs(path - actual) / actual for m, path in forecasts.items()}
    late_scores = {m: np.mean(ape) for m, ape in errors.items()}
    best_pct = min(choices, key=lambda pct: (round(late_scores[choices[pct]], 10), -choices[pct], pct))
    rows = []
    for pct, m in choices.items():
        tied = round(late_scores[m], 10) == round(late_scores[choices[best_pct]], 10)
        for day, price, prediction, error in zip(dates[late_cut:], actual, forecasts[m], errors[m], strict=True):
            rows.append([symbol, dates[first_cut], dates[late_cut-1], day, (100-pct)/2, pct, (100-pct)/2,
                         m, *early_means[m], early_scores[m, pct], price, prediction, error, late_scores[m],
                         int(tied), int(pct == best_pct)])
    return best_pct, choices[best_pct], late_scores[choices[best_pct]], rows


def two_stage_forecast(prices, feature_sets, fitted, pooled_paths, split, horizon):
    """Compare the frozen early plans on the later training dates."""
    candidates, single, (feature_name, depth, rate, trees) = fitted
    def component_paths(n, steps):
        if single == "pooled_svr":
            base = pooled_paths[n][:steps]
        else:
            values = feature_sets["ohlcv" if single in BAR_MODELS else "close"]
            base = machine_learning_path(BAR_MODELS.get(single, single), prices[:n], values[:n], steps, horizon)
        values = feature_sets[feature_name][:n]
        X, target = ml_examples(prices[:n], values, horizon)
        model = xgb_estimator(depth, rate, trees).fit(X, target)
        boosted = predict_leads(model, prices[n-1], values[-1], steps)
        return np.round(base, 2), np.round(boosted, 2)

    single_weights = {
        minimum: np.concatenate([np.full(stop-start, weights[single]) for start, stop, weights, _, _ in plan])
        for minimum, (plan, _) in candidates.items()
    }
    def blend(base, boosted, minimum):
        w = single_weights[minimum][:len(base)]
        return np.round(w * base + (1 - w) * boosted, 2)

    available = min(horizon, len(prices) - split)
    totals = {minimum: np.zeros(available) for minimum in candidates}
    counts = np.zeros(available, dtype=int)
    for n in range(split, len(prices)):
        steps = min(horizon, len(prices) - n)
        base, boosted = component_paths(n, steps)
        actual = prices[n:n+steps]
        counts[:steps] += 1
        for minimum in candidates:
            totals[minimum][:steps] += 100 * np.abs(blend(base, boosted, minimum) - actual) / actual
    late_mape = {m: np.mean(total / counts) for m, total in totals.items()}
    winner = min(candidates, key=lambda m: (round(late_mape[m], 10), len(candidates[m][0]), -m))
    rows = []
    for minimum, (plan, early_mape) in candidates.items():
        for start, stop, weights, _, _ in plan:
            rows.append([minimum, len(plan), start+1, stop, single, weights[single], weights["xgboost"],
                         feature_name, depth, rate, trees, early_mape, late_mape[minimum], int(minimum == winner)])
    base, boosted = component_paths(len(prices), horizon)
    return blend(base, boosted, winner), rows


def plot(symbol_data, dates, train_dates, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for ax, (symbol, prices, model, path, baseline) in zip(axes, symbol_data):
        ax.plot(train_dates, [prices[d] for d in train_dates], color="#8995a3", label="Training close")
        observed = [d for d in dates if d in prices]
        ax.plot(observed, [prices[d] for d in observed], color="#1b6571", marker=".", label="Observed close")
        ax.plot(dates, path, color="#b95026", lw=2, label=f"Forecast: {model}")
        if model != "naive":
            ax.plot(dates, baseline, "--", color="#7563a6", label="Naive benchmark")
        ax.axvline(ORIGIN, color="#666", ls=":", lw=1)
        ax.set_ylabel(f"{symbol} (USD)")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="best", ncol=2, fontsize=8)
    fig.suptitle(f"Daily closing prices | Training cutoff: {ORIGIN} | Observed through {max(symbol_data[0][1])}")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def print_evaluation(evaluation):
    if not evaluation:
        print("驗證期尚無實際收盤價，目前無法計算 RMSE 與準確度。", flush=True)
        return
    through, scored, total = evaluation[0][2:5]
    print(f"截至 {through}，已計分 {scored}/{total} 個交易日。準確度 = 100% - MAPE")
    print("股票      模型                    RMSE (USD)     準確度")
    for symbol, model, _, _, _, rmse_usd, _, _, accuracy, *_ in evaluation:
        label = "平均   " if symbol == "AVERAGE" else f"{symbol:<7}"
        print(f"{label}   {model:<20}    {rmse_usd:10.4f}   {accuracy:8.4f}%")
    print(flush=True)


def print_daily_comparison(required, optional, prices):
    print("逐日收盤價比較（美元），-- 表示目前資料尚無實際收盤價。")
    print("誤差 = |預測價 - 實際價| / 實際價 × 100%，較準者按美分價差判定。")
    for symbol in SYMBOLS:
        print(f"\n{symbol}")
        print("交易日        必做題預測    選做題預測    實際收盤價      必做誤差      選做誤差  較準者")
        for day, required_close in required[symbol].items():
            optional_close = optional[symbol][day]
            actual = prices[symbol].get(day)
            actual_text = required_pct = optional_pct = winner = "--"
            if actual is not None:
                actual_cents = round(actual * 100)
                required_gap = abs(round(required_close * 100) - actual_cents)
                optional_gap = abs(round(optional_close * 100) - actual_cents)
                actual_text = f"{actual:.2f}"
                required_pct = f"{100 * required_gap / actual_cents:.2f}%"
                optional_pct = f"{100 * optional_gap / actual_cents:.2f}%"
                if required_gap == optional_gap:
                    winner = "一樣準"
                elif required_gap < optional_gap:
                    winner = "必做題"
                else:
                    winner = "選做題"
            print(f"{day.isoformat()}  {required_close:12.2f}  {optional_close:12.2f}  "
                  f"{actual_text:>12}  {required_pct:>12}  {optional_pct:>12}  {winner}")


def run(optional=False, *, prices=None, previous_required=False, experiments=False):
    comparisons = optional and experiments
    if optional and previous_required:
        raise ValueError("The course model comparison is for the required task")
    label = "選做題" if optional else "必做題"
    print(label + ("（舊版比較）" if previous_required else ""), flush=True)
    if prices is None:
        prices = read_cache()
    train_dates = sessions(START, ORIGIN)
    dates = sessions(ORIGIN + timedelta(days=1), END)
    predictions, evaluation, selection, graphics = [], [], [], []
    selected_prices = {}
    xgb_trials = []
    model_choices = []
    segment_choices = []
    adaptive_choices = []
    count_trials = []
    two_day_trials = []
    minimum_trials = []
    two_stage_trials = []
    rolling_trials = []
    nonoverlap_trials = []
    date_weighted_trials = []
    inverse_lead_trials = []
    long_lead_trials = []
    window_trials = []
    equal_window_trials = []
    equal_length_trials = []
    half_five_day_trials = []
    five_day_75_trials = []
    learned_window_trials = []
    late_weight_trials = []
    if comparisons:
        with (ROOT / "optional_svr_tuning.csv").open(encoding="utf8", newline="") as stream:
            saved_svr = list(csv.DictReader(stream))
    training_prices = {s: np.array([prices[s][d] for d in train_dates]) for s in SYMBOLS}
    all_features = {s: market_features(training_prices, s) for s in SYMBOLS} if optional else {}
    bar_features = price_volume_features(training_prices, all_features) if optional else {}
    pooled = pooled_svr_paths(training_prices, all_features, len(dates)) if optional else {}
    if optional:
        # Earliest split with a completed full-horizon forecast after the 20-session warm-up.
        split = 20 + len(dates)
        if split >= len(train_dates):
            raise ValueError("Two-stage selection needs later training dates after the full-horizon backtest")
        validation_days = 5
        cuts = range(split, len(train_dates) - validation_days + 1, 2)
        if len(cuts) < 2:
            raise ValueError("Rolling selection needs at least two five-session validation windows")
        # Split the last nine training sessions into three consecutive forecast windows.
        nonoverlap_cuts = range(len(train_dates) - 9, len(train_dates), 3)
        if nonoverlap_cuts.start < split:
            raise ValueError("Three disjoint three-session windows require nine validation sessions")
        window_cuts = {days: range(nonoverlap_cuts.start, len(train_dates) - days + 1, 2)
                       for days in (3, 5, 7)}
        late_cut = nonoverlap_cuts.start + 7
        all_cuts = sorted(set(cuts).union(nonoverlap_cuts, *window_cuts.values(), [late_cut]))
        if not comparisons:
            all_cuts = [nonoverlap_cuts.start, nonoverlap_cuts.start + 2, nonoverlap_cuts.start + 4, late_cut]
        pooled_prefix = {
            cut: pooled_svr_paths({s: y[:cut] for s, y in training_prices.items()},
                                  {s: x[:cut] for s, x in all_features.items()}, len(dates))
            for cut in all_cuts
        }
    candidates = ("naive", "holt_damped", *ML_MODELS, "pooled_svr", *BAR_MODELS) if optional else MODELS
    output_dir = OTHER_METHODS if previous_required else ROOT
    prefix = "optional_" if optional else ""
    if previous_required:
        candidates = PREVIOUS_COURSE_MODELS
        prefix = "course_comparison_"
    for symbol, history in prices.items():
        fold_errors = {} if optional else None
        cv_mapes = {} if optional else None
        y = training_prices[symbol]
        if optional:
            single_model, scores, sizes, paths, exclusions = choose(
                y, len(dates), all_features[symbol], pooled[symbol], bar_features[symbol],
                fold_errors=fold_errors, cv_mapes=cv_mapes)
        else:
            split = len(y) - len(dates)
            early_horizon = min(len(dates), split - 20)
            early, finalists, late = select_required(y, len(dates), candidates)
            early_holt, early_scores, early_sizes, _, early_exclusions = early
            single_model, scores, sizes, paths, exclusions = late
            print(f"{symbol} 前段截至 {train_dates[split-1]} 選 {early_holt}；"
                  f"後段 {train_dates[split]} 至 {train_dates[-1]} 選 {single_model}，"
                  f"多步 RMSE {scores[single_model]:.4f} USD。")
        winner = single_model
        if optional:
            if comparisons:
                weights, weighted_path, _ = fit_ensemble(fold_errors, paths, sizes, len(train_dates), len(dates))
            feature_sets = {"close": all_features[symbol], "ohlcv": bar_features[symbol]}
            fitted_by_cut = {
                cut: fit_stage_candidates(
                    training_prices[symbol][:cut], {key: values[:cut] for key, values in feature_sets.items()},
                    pooled_prefix[cut][symbol], len(dates))
                for cut in all_cuts
            }
            if comparisons:
                staged_path, staged_rows = two_stage_forecast(training_prices[symbol], feature_sets,
                                                             fitted_by_cut[split], pooled[symbol], split, len(dates))
                two_stage_trials.extend([symbol, train_dates[split-1], train_dates[split], train_dates[-1], *row]
                                        for row in staged_rows)
                for row in staged_rows:
                    if row[2] == 1:
                        print(f"{symbol} 兩階段回測：至少 {row[0]} 日，前段選 {row[1]} 段，後段 MAPE "
                              f"{row[-2]:.4f}%{'（入選）' if row[-1] else ''}")
                tuned_path, mape_tuned_path = frozen_svr_paths(
                    training_prices[symbol], {"rbf_svr": all_features[symbol], "bars_svr": bar_features[symbol]},
                    [row for row in saved_svr if row["ticker"] == symbol], len(dates),
                )
            xgb_path, xgb_mape, trials, xgb_errors = tune_xgboost(
                training_prices[symbol], feature_sets, sizes, len(dates)
            )
            xgb_trials.extend([symbol, *trial] for trial in trials)
            if comparisons:
                single_mape = cv_mapes[single_model]
                if xgb_mape < single_mape:
                    selected_model, selected_path = "xgboost", xgb_path
                else:
                    selected_model, selected_path = single_model, paths[single_model]
            pair_errors = {single_model: fold_errors[single_model], "xgboost": xgb_errors}
            pair_paths = {single_model: paths[single_model], "xgboost": xgb_path}
            if comparisons:
                pair_weights, pair_path, pair_mape = fit_ensemble(
                    pair_errors, pair_paths, sizes, len(train_dates), len(dates))
                model_choices.append([symbol, single_model, single_mape, xgb_mape, selected_model,
                                      pair_weights[single_model], pair_weights["xgboost"], pair_mape])
                segmented_path = np.empty(len(dates))
                for segment in np.array_split(np.arange(len(dates)), 3):
                    start, stop = int(segment[0]), int(segment[-1]) + 1
                    interval = slice(start, stop)
                    segment_weights, segment_path, segment_mape = fit_ensemble(
                        pair_errors, pair_paths, sizes, len(train_dates), len(dates), lead_slice=interval)
                    segmented_path[interval] = segment_path
                    segment_choices.append([symbol, start + 1, stop, single_model,
                                            segment_weights[single_model], segment_weights["xgboost"], segment_mape])
            minimum_results = {
                minimum: compare_segment_counts(pair_errors, pair_paths, sizes, len(train_dates),
                                                len(dates), min_segment_days=minimum)
                for minimum in (1, 2, 3)
            }
            if comparisons:
                rolling_paths = {}
                five_day_errors = {}
                for label, fold_cuts, days, output in (
                        ("重疊五日", cuts, validation_days, rolling_trials),
                        ("不重疊三日", nonoverlap_cuts, 3, nonoverlap_trials)):
                    minimum, mean_scores, trials = score_rolling_windows(
                        symbol, training_prices[symbol], train_dates, fitted_by_cut, fold_cuts, days,
                        errors_by_date=five_day_errors if days == validation_days else None)
                    output.extend(trials)
                    plans, _, count = minimum_results[minimum]
                    rolling_paths[days] = np.concatenate([p[3] for p in plans[count]])
                    print(f"{symbol} {label}回測平均 MAPE：" + "、".join(
                        f"至少 {m} 日 {score:.4f}%" for m, score in mean_scores.items()
                    ) + f"；選至少 {minimum} 日，全訓練期重估後共 {count} 段。")
                rolling_path, nonoverlap_path = rolling_paths[validation_days], rolling_paths[3]
                date_paths = []
                for lead_power, label, output in ((0, "同日等權", date_weighted_trials),
                                                  (-1, "同日依天期倒數加權", inverse_lead_trials),
                                                  (1, "同日依天期正比加權", long_lead_trials)):
                    minimum, date_scores, date_rows = select_by_date(symbol, five_day_errors, lead_power=lead_power)
                    output.extend(date_rows)
                    plans, _, count = minimum_results[minimum]
                    date_paths.append(np.concatenate([segment[3] for segment in plans[count]]))
                    print(f"{symbol} 重疊五日按日期等權 MAPE（{label}）：" + "、".join(
                        f"至少 {m} 日 {score:.4f}%" for m, score in date_scores.items()
                    ) + f"；選至少 {minimum} 日，全訓練期重估後共 {count} 段。")
                date_weighted_path, inverse_lead_path, long_lead_path = date_paths
                selected_paths = []
                for equal_windows, label, output in ((False, "日期等權", window_trials),
                                                      (True, "視窗等權", equal_window_trials)):
                    (days, minimum), window_scores, window_rows = select_window_length(
                        symbol, training_prices[symbol], train_dates, fitted_by_cut, window_cuts,
                        equal_windows=equal_windows)
                    output.extend(window_rows)
                    if equal_windows:
                        fold_means_by_minimum = {
                            m: [window_scores[days, m] for days in (3, 5, 7)] for m in minimum_results
                        }
                    plans, _, count = minimum_results[minimum]
                    selected_paths.append(np.concatenate([segment[3] for segment in plans[count]]))
                    print(f"{symbol} 訓練期選 {days} 天視窗、每段至少 {minimum} 天，"
                          f"{label} MAPE {window_scores[days, minimum]:.4f}%，最終 {count} 段。")
                window_path, equal_window_path = selected_paths
                length_paths = []
                for label, length_weights, output in (
                        ("三種視窗長度等權", (1, 1, 1), equal_length_trials),
                        ("五天視窗占半", (0.25, 0.5, 0.25), half_five_day_trials),
                        ("五天視窗占 75%", (0.125, 0.75, 0.125), five_day_75_trials)):
                    length_means = {m: np.average(values, weights=length_weights)
                                    for m, values in fold_means_by_minimum.items()}
                    length_minimum = min(length_means, key=lambda m: (round(length_means[m], 10), -m))
                    for m, score in length_means.items():
                        output.append([symbol, m, *fold_means_by_minimum[m], score, int(m == length_minimum)])
                    plans, _, count = minimum_results[length_minimum]
                    length_paths.append(np.concatenate([segment[3] for segment in plans[count]]))
                    print(f"{symbol} {label} MAPE：" + "、".join(
                        f"至少 {m} 日 {score:.4f}%" for m, score in length_means.items()
                    ) + f"，選至少 {length_minimum} 日，最終 {count} 段。")
                equal_length_path, half_five_day_path, five_day_75_path = length_paths
                (best_minimum, five_pct), joint_scores = select_five_day_weight(fold_means_by_minimum)
                plans, _, count = minimum_results[best_minimum]
                learned_window_path = np.concatenate([segment[3] for segment in plans[count]])
                for (m, pct), score in joint_scores.items():
                    side_pct = (100 - pct) / 2
                    learned_window_trials.append([symbol, m, side_pct, pct, side_pct, *fold_means_by_minimum[m],
                                                  score, int((m, pct) == (best_minimum, five_pct))])
                print(f"{symbol} 訓練期選 5 天視窗權重 {five_pct}%，3 天和 7 天各 {(100-five_pct)/2:g}%，"
                      f"每段至少 {best_minimum} 天，加權 MAPE {joint_scores[best_minimum, five_pct]:.4f}%。")
            late_pct, late_minimum, late_mape, late_rows = select_weight_on_later_dates(
                symbol, training_prices[symbol], train_dates, fitted_by_cut, nonoverlap_cuts.start, late_cut)
            late_weight_trials.extend(late_rows)
            plans, _, count = minimum_results[late_minimum]
            late_weight_path = np.concatenate([segment[3] for segment in plans[count]])
            winner = "late_weight_blend"
            paths[winner] = late_weight_path
            print(f"{symbol} 前後段選權重：5 天占 {late_pct}%，3 天與 7 天各占 {(100-late_pct)/2:g}%，"
                  f"每段至少 {late_minimum} 天，共同後段 MAPE {late_mape:.4f}%。")
            if comparisons:
                partitions, count_scores, chosen_count = minimum_results[1]
                adaptive_path = np.concatenate([segment[3] for segment in partitions[3]])
                previous_count = min((k for k in count_scores if k <= 4), key=lambda k: (count_scores[k], k))
                count_path = np.concatenate([segment[3] for segment in partitions[previous_count]])
                expanded_path = np.concatenate([segment[3] for segment in partitions[chosen_count]])
                two_day_partitions, _, two_day_count = minimum_results[2]
                two_day_path = np.concatenate([segment[3] for segment in two_day_partitions[two_day_count]])
            # The rounded CV score and segment count are the first two tie-break keys.
            best_minimum = min((losses[count], count, -minimum)
                               for minimum, (_, losses, count) in minimum_results.items())
            best_loss, best_count, negative_minimum = best_minimum
            selected_minimum = -negative_minimum
            if comparisons:
                best_plan = minimum_results[selected_minimum][0][best_count]
                minimum_path = np.concatenate([segment[3] for segment in best_plan])
            for minimum, (plans, losses, selected) in minimum_results.items():
                for count, partition in plans.items():
                    for start, stop, segment_weights, _, segment_mape in partition:
                        segment_row = [symbol, start + 1, stop, single_model, segment_weights[single_model],
                                       segment_weights["xgboost"], segment_mape]
                        trial = [*segment_row, count, losses[count], int(count == selected)]
                        if minimum == 1:
                            count_trials.append(trial)
                        elif minimum == 2:
                            two_day_trials.append(trial)
                        minimum_trials.append([*trial, minimum, int(minimum == selected_minimum and count == best_count)])
                        if minimum == 1 and count == 3:
                            adaptive_choices.append(segment_row)
                if comparisons:
                    print(f"{symbol} 每段至少 {minimum} 日的訓練期回測 MAPE：" + "、".join(
                        f"{count} 段 {score:.4f}%" for count, score in losses.items()
                    ) + f"，選 {selected} 段。", flush=True)
            if comparisons:
                print(f"{symbol} 選定每段至少 {selected_minimum} 日，共 {best_count} 段，回測 MAPE {best_loss:.4f}%。")
        selected_prices[symbol] = dict(zip(dates, paths[winner], strict=True))
        for model in candidates:
            scored_late = optional or model in finalists
            origins = "|".join(str(train_dates[n - 1]) for n in sizes) if scored_late else ""
            if optional:
                audit = [weights.get(model, 0.0) if comparisons else ""]
            else:
                tuning = model in HOLT_SETTINGS
                audit = [f"{early_scores[model]:.4f}" if model in early_scores else "",
                         early_exclusions.get(model, ""), int(model == early_holt),
                         "|".join(str(train_dates[n-1]) for n in early_sizes) if tuning else "",
                         early_horizon if tuning else "", train_dates[split-1], train_dates[split]]
            selection.append([symbol, model, f"{scores[model]:.4f}" if model in scores else "",
                              int(model == single_model), origins, len(dates) if scored_late else "",
                              exclusions.get(model, ""), *audit])
        observed_indices = [i for i, day in enumerate(dates) if day in history]
        observed = [dates[i] for i in observed_indices]
        actual = np.array([history[d] for d in observed])
        for i, day in enumerate(dates):
            predictions.append([day, symbol, winner, f"{paths[winner][i]:.2f}",
                                *[f"{paths[m][i]:.2f}" if m in paths else "" for m in candidates],
                                f"{history[day]:.2f}" if day in history else "",
                                *([single_model, f"{paths[single_model][i]:.2f}", f"{weighted_path[i]:.2f}",
                                   f"{tuned_path[i]:.2f}", f"{mape_tuned_path[i]:.2f}", f"{xgb_path[i]:.2f}",
                                   selected_model, f"{selected_path[i]:.2f}", f"{pair_path[i]:.2f}",
                                   f"{segmented_path[i]:.2f}", f"{adaptive_path[i]:.2f}",
                                   f"{count_path[i]:.2f}", f"{expanded_path[i]:.2f}",
                                   f"{two_day_path[i]:.2f}", f"{minimum_path[i]:.2f}", f"{staged_path[i]:.2f}",
                                   f"{rolling_path[i]:.2f}", f"{nonoverlap_path[i]:.2f}",
                                   f"{date_weighted_path[i]:.2f}", f"{inverse_lead_path[i]:.2f}",
                                   f"{long_lead_path[i]:.2f}", f"{window_path[i]:.2f}",
                                   f"{equal_window_path[i]:.2f}", f"{equal_length_path[i]:.2f}",
                                   f"{half_five_day_path[i]:.2f}", f"{five_day_75_path[i]:.2f}",
                                   f"{learned_window_path[i]:.2f}", f"{late_weight_path[i]:.2f}"] if comparisons else [])])
            if optional and not comparisons:
                predictions[-1].extend([single_model, f"{paths[single_model][i]:.2f}", f"{xgb_path[i]:.2f}",
                                        f"{late_weight_path[i]:.2f}"])
        if observed:
            fitted = paths[winner][observed_indices]
            mape = np.mean(np.abs((actual - fitted) / actual)) * 100
            evaluation.append([symbol, winner, observed[-1], len(observed), len(dates),
                               rmse(actual, fitted), rmse(actual, paths["naive"][observed_indices]),
                               mape, 100 - mape])
            if optional:
                if comparisons:
                    component_paths = (weighted_path, tuned_path, mape_tuned_path, xgb_path,
                                        selected_path, pair_path, segmented_path, adaptive_path, count_path,
                                        expanded_path, two_day_path, minimum_path, staged_path, rolling_path,
                                        nonoverlap_path, date_weighted_path, inverse_lead_path, long_lead_path,
                                        window_path, equal_window_path, equal_length_path, half_five_day_path,
                                        five_day_75_path, learned_window_path, late_weight_path, paths[single_model])
                else:
                    component_paths = (xgb_path, late_weight_path, paths[single_model])
                for comparison_path in component_paths:
                    scored = comparison_path[observed_indices]
                    accuracy = 100 - np.mean(np.abs((actual - scored) / actual)) * 100
                    evaluation[-1].extend((rmse(actual, scored), accuracy))
        graphics.append((symbol, history, winner, paths[winner], paths["naive"]))
    component_columns = ["single_model", "single_forecast_usd", "xgboost_forecast_usd", "late_weight_forecast_usd"] if optional else []
    write_table(output_dir / f"{prefix}forecast.csv", ["date", "ticker", "model", "forecast_usd", *candidates, "actual_usd", *(["single_model", "single_forecast_usd", "weighted_forecast_usd", "tuned_svr_forecast_usd", "mape_tuned_svr_forecast_usd", "xgboost_forecast_usd", "mape_selected_model", "mape_selected_forecast_usd", "pair_forecast_usd", "segmented_forecast_usd", "adaptive_forecast_usd", "selected_count_forecast_usd", "up_to_six_forecast_usd", "min_two_days_forecast_usd", "selected_minimum_forecast_usd", "two_stage_forecast_usd", "rolling_forecast_usd", "nonoverlap_forecast_usd", "date_weighted_forecast_usd", "inverse_lead_forecast_usd", "long_lead_forecast_usd", "selected_window_forecast_usd", "equal_window_forecast_usd", "equal_length_forecast_usd", "half_five_day_forecast_usd", "five_day_75_forecast_usd", "learned_window_forecast_usd", "late_weight_forecast_usd"] if comparisons else component_columns)], predictions)
    audit_columns = ["ensemble_weight"] if optional else [
        "early_rmse_usd", "early_exclusion_reason", "selected_early_holt", "early_fold_origins",
        "early_horizon", "early_end", "late_start"]
    write_table(output_dir / f"{prefix}training_validation.csv", ["ticker", "model", "cv_rmse_usd", "selected",
                "fold_origins", "horizon", "exclusion_reason", *audit_columns], selection)
    if optional:
        if comparisons:
            rolling_columns = ["ticker", "cutoff", "validation_start", "validation_end", "min_segment_days",
                         "segment_count", "first_lead", "last_lead", "single_model", "single_weight",
                         "xgboost_weight", "xgb_features", "max_depth", "learning_rate", "n_estimators",
                         "early_cv_mape_pct", "fold_mape_pct", "mean_fold_mape_pct", "selected"]
            write_table(OTHER_METHODS / "optional_rolling_trials.csv", rolling_columns, rolling_trials)
            write_table(OTHER_METHODS / "optional_nonoverlap_trials.csv", rolling_columns, nonoverlap_trials)
            write_table(OTHER_METHODS / "optional_date_weighted_trials.csv",
                        ["ticker", "min_segment_days", "validation_date", "forecast_count", "daily_mape_pct",
                         "date_weighted_mape_pct", "selected"], date_weighted_trials)
            lead_columns = ["ticker", "min_segment_days", "validation_date", "forecast_count", "daily_mape_pct",
                            "cutoff", "lead_trading_days", "absolute_pct_error", "within_date_weight",
                            "date_weighted_mape_pct", "selected"]
            write_table(OTHER_METHODS / "optional_inverse_lead_trials.csv", lead_columns, inverse_lead_trials)
            write_table(OTHER_METHODS / "optional_long_lead_trials.csv", lead_columns, long_lead_trials)
            write_table(OTHER_METHODS / "optional_window_length_trials.csv",
                        ["ticker", "window_days", "window_count", "min_segment_days", "validation_date",
                         "forecast_count", "daily_mape_pct", "cv_mape_pct", "selected"], window_trials)
            write_table(OTHER_METHODS / "optional_equal_window_trials.csv",
                        ["ticker", "window_days", "window_count", "min_segment_days", "cutoff",
                         "validation_start", "validation_end", "fold_mape_pct", "mean_fold_mape_pct", "selected"],
                        equal_window_trials)
            write_table(OTHER_METHODS / "optional_equal_length_trials.csv",
                        ["ticker", "min_segment_days", "mean_3_day_mape_pct", "mean_5_day_mape_pct",
                         "mean_7_day_mape_pct", "equal_length_mape_pct", "selected"], equal_length_trials)
            weighted_length_columns = ["ticker", "min_segment_days", "mean_3_day_mape_pct", "mean_5_day_mape_pct",
                                       "mean_7_day_mape_pct", "weighted_mape_pct", "selected"]
            write_table(OTHER_METHODS / "optional_half_five_day_trials.csv", weighted_length_columns, half_five_day_trials)
            write_table(OTHER_METHODS / "optional_five_day_75_trials.csv", weighted_length_columns, five_day_75_trials)
            write_table(OTHER_METHODS / "optional_learned_window_trials.csv",
                        ["ticker", "min_segment_days", "weight_3_day_pct", "weight_5_day_pct", "weight_7_day_pct",
                         *weighted_length_columns[2:]], learned_window_trials)
        write_table(ROOT / "optional_late_weight_trials.csv",
                    ["ticker", "early_start", "early_end", "late_date", "weight_3_day_pct", "weight_5_day_pct",
                     "weight_7_day_pct", "early_min_segment_days", "early_3_day_mape_pct", "early_5_day_mape_pct",
                     "early_7_day_mape_pct", "early_weighted_mape_pct", "actual_usd", "prediction_usd",
                     "late_abs_pct_error", "late_mape_pct", "tied_best", "selected"], late_weight_trials)
        if comparisons:
            write_table(OTHER_METHODS / "optional_two_stage_trials.csv",
                        ["ticker", "early_end", "late_start", "late_end", "min_segment_days", "segment_count",
                         "first_lead", "last_lead", "single_model", "single_weight", "xgboost_weight",
                         "xgb_features", "max_depth", "learning_rate", "n_estimators", "early_cv_mape_pct",
                         "late_cv_mape_pct", "selected"], two_stage_trials)
        segment_columns = ["ticker", "first_lead", "last_lead", "single_model", "single_weight",
                           "xgboost_weight", "cv_mape_pct"]
        if comparisons:
            write_table(OTHER_METHODS / "optional_segment_weights.csv", segment_columns, segment_choices)
            write_table(OTHER_METHODS / "optional_adaptive_weights.csv", segment_columns, adaptive_choices)
        trial_columns = [*segment_columns, "segment_count", "overall_cv_mape_pct", "selected"]
        if comparisons:
            write_table(OTHER_METHODS / "optional_segment_count_trials.csv", trial_columns, count_trials)
            write_table(OTHER_METHODS / "optional_min_two_days_trials.csv", trial_columns, two_day_trials)
        write_table(ROOT / "optional_minimum_length_trials.csv",
                    [*trial_columns[:-1], "selected_within_minimum", "min_segment_days", "selected"],
                    minimum_trials)
        if comparisons:
            write_table(ROOT / "optional_model_selection.csv",
                        ["ticker", "single_model", "single_cv_mape_pct", "xgboost_cv_mape_pct", "selected_model",
                         "pair_single_weight", "pair_xgboost_weight", "pair_cv_mape_pct"],
                        model_choices)
        write_table(ROOT / "optional_xgboost_tuning.csv",
                    ["ticker", "features", "max_depth", "learning_rate", "n_estimators",
                     "cv_rmse_usd", "cv_mape_pct", "selected"], xgb_trials)
    if evaluation:
        means = np.mean([r[5:] for r in evaluation], axis=0)
        evaluation.append(["AVERAGE", "", *evaluation[0][2:5], *means])
    component_metrics = [f"{model}_{metric}" for model in ("xgboost", "late_weight", "single")
                         for metric in ("rmse_usd", "accuracy_pct")] if optional else []
    write_table(output_dir / f"{prefix}metrics.csv", ["ticker", "model", "observed_through", "scored_days", "total_days",
                                      "rmse_usd", "naive_rmse_usd", "mape_pct", "accuracy_proxy_pct",
                                      *(["weighted_rmse_usd", "weighted_accuracy_pct", "tuned_rmse_usd",
                                         "tuned_accuracy_pct", "mape_tuned_rmse_usd", "mape_tuned_accuracy_pct",
                                         "xgboost_rmse_usd", "xgboost_accuracy_pct",
                                         "mape_selected_rmse_usd", "mape_selected_accuracy_pct",
                                         "pair_rmse_usd", "pair_accuracy_pct",
                                         "segmented_rmse_usd", "segmented_accuracy_pct",
                                         "adaptive_rmse_usd", "adaptive_accuracy_pct",
                                         "selected_count_rmse_usd", "selected_count_accuracy_pct",
                                         "up_to_six_rmse_usd", "up_to_six_accuracy_pct",
                                         "min_two_days_rmse_usd", "min_two_days_accuracy_pct",
                                         "selected_minimum_rmse_usd", "selected_minimum_accuracy_pct",
                                         "two_stage_rmse_usd", "two_stage_accuracy_pct",
                                         "rolling_rmse_usd", "rolling_accuracy_pct",
                                         "nonoverlap_rmse_usd", "nonoverlap_accuracy_pct",
                                         "date_weighted_rmse_usd", "date_weighted_accuracy_pct",
                                         "inverse_lead_rmse_usd", "inverse_lead_accuracy_pct",
                                         "long_lead_rmse_usd", "long_lead_accuracy_pct",
                                         "selected_window_rmse_usd", "selected_window_accuracy_pct",
                                         "equal_window_rmse_usd", "equal_window_accuracy_pct",
                                         "equal_length_rmse_usd", "equal_length_accuracy_pct",
                                         "half_five_day_rmse_usd", "half_five_day_accuracy_pct",
                                         "five_day_75_rmse_usd", "five_day_75_accuracy_pct",
                                         "learned_window_rmse_usd", "learned_window_accuracy_pct",
                                         "late_weight_rmse_usd", "late_weight_accuracy_pct",
                                         "single_rmse_usd", "single_accuracy_pct"] if comparisons else component_metrics)],
                ([*r[:5], *(f"{v:.4f}" for v in r[5:])] for r in evaluation))
    plot(graphics, dates, train_dates, output_dir / f"{prefix}forecast.png")
    print_evaluation(evaluation)
    if comparisons:
        print("訓練期逐檔選模（回測 MAPE 越低越好）")
        print("股票     原單一模型     單一模型 MAPE   XGBoost MAPE   選中模型     單一權重    XGB 權重    雙模型 MAPE")
        for symbol, single_model, single_mape, xgb_mape, selected_model, w_single, w_xgb, pair_mape in model_choices:
            print(f"{symbol:<8} {single_model:<13} {single_mape:10.2f}%   {xgb_mape:10.2f}%   "
                  f"{selected_model:<10} {w_single:9.2%}   {w_xgb:9.2%}   {pair_mape:9.2f}%")
        selected_segments = [row[:7] for row in count_trials if row[-1]]
        for label, choices in (("固定分界", segment_choices), ("三段回測選分界", adaptive_choices),
                               ("回測選段數與分界", selected_segments),
                               ("每段至少兩日", [row[:7] for row in two_day_trials if row[-1]]),
                               ("自選最低段長", [row[:7] for row in minimum_trials if row[-1]])):
            print(f"分段加權（{label}）")
            print("股票     預測交易日     原單一權重    XGBoost 權重    分段 MAPE")
            for symbol, first, last, _, w_single, w_xgb, cv_mape in choices:
                print(f"{symbol:<8} {first:2d}–{last:<2d}         {w_single:9.2%}      {w_xgb:9.2%}     {cv_mape:8.2f}%")
    if comparisons and evaluation:
        print("選做題準確度比較")
        print("股票      預設(前後段選權重)   多模型加權   RMSE 調參     MAPE 調參      XGBoost     逐檔選模    雙模型加權    固定分界    三段選分界     1–4 段      1–6 段    每段至少兩日    自選最低段長    兩階段    重疊五日    不重疊三日    五日日期等權    近切點加權    長天期加權    自選視窗(日期等權)    自選視窗(視窗等權)    三種長度等權    五天視窗占半    五天視窗占75%    自選五日權重    原單一模型")
        for row in evaluation:
            label = "平均   " if row[0] == "AVERAGE" else f"{row[0]:<7}"
            accuracies = [*row[8:-4:2], row[-1]]  # The penultimate pair duplicates the adopted forecast.
            print(f"{label}    " + "    ".join(f"{value:8.2f}%" for value in accuracies))
        print(flush=True)
    return selected_prices


def compare_project_blend(prices, required, optional):
    train_dates = sessions(START, ORIGIN)
    dates = sessions(ORIGIN + timedelta(days=1), END)
    panel = {s: np.array([prices[s][d] for d in train_dates]) for s in SYMBOLS}
    features = {s: market_features(panel, s) for s in SYMBOLS}
    bars = price_volume_features(panel, features)
    # Reserve a complete outer validation horizon after the inner warm-up and nine selection days.
    horizon = min(len(dates), (len(train_dates) - 20 - 9) // 2)
    if horizon < 1:
        raise ValueError("Too few training dates to backtest both projects together")
    origins = range(20 + horizon + 9, len(train_dates))
    cuts = range(origins.start - 9, len(train_dates))
    pooled = {n: pooled_svr_paths({s: p[:n] for s, p in panel.items()},
                                  {s: f[:n] for s, f in features.items()}, horizon) for n in cuts}
    validation, predictions, metrics = [], [], []
    print(f"兩題加權比較：{len(origins)} 個訓練期起點，1–{horizon} 步等權 MAPE。", flush=True)
    for symbol in SYMBOLS:
        y = panel[symbol]
        fitted = {n: fit_stage_candidates(y[:n], {"close": features[symbol][:n], "ohlcv": bars[symbol][:n]},
                                          pooled[n][symbol], horizon) for n in cuts}
        errors = {"required": [], "optional": []}
        for n in origins:
            _, _, (model, _, _, paths, _) = select_required(y[:n], horizon, MODELS)
            _, minimum, _, _ = select_weight_on_later_dates(
                symbol, y[:n], train_dates[:n], fitted, n - 9, n - 2)
            plan, _ = fitted[n][0][minimum]
            opt_path = np.concatenate([segment[3] for segment in plan])
            actual = y[n:n+horizon]
            req = paths[model][:len(actual)]
            opt = opt_path[:len(actual)]
            errors["required"].extend((req - actual) / actual)
            errors["optional"].extend((opt - actual) / actual)
            for lead, (r, o, a) in enumerate(zip(req, opt, actual, strict=True), 1):
                validation.append([symbol, train_dates[n-1], train_dates[n+lead-1], lead, model,
                                   minimum, f"{r:.2f}", f"{o:.2f}", f"{a:.2f}"])
        final_paths = {name: np.array([source[symbol][d] for d in dates])
                       for name, source in (("required", required), ("optional", optional))}
        weights, blended, cv_mape = fit_ensemble(
            {name: np.asarray(values) for name, values in errors.items()},
            final_paths, origins, len(y), horizon)
        actuals, scored = [], []
        for i, day in enumerate(dates):
            actual = prices[symbol].get(day)
            if actual is not None:
                actuals.append(actual)
                scored.append(blended[i])
            predictions.append([symbol, day, f"{final_paths['required'][i]:.2f}",
                                f"{final_paths['optional'][i]:.2f}", f"{blended[i]:.2f}",
                                "" if actual is None else f"{actual:.2f}"])
        actuals = np.array(actuals)
        test_rmse = rmse(actuals, np.array(scored)) if scored else None
        accuracy = 100 - 100 * np.mean(np.abs((scored - actuals) / actuals)) if scored else None
        metrics.append([symbol, weights["required"], weights["optional"], cv_mape, len(scored),
                        test_rmse, accuracy])
        result = f"RMSE {test_rmse:.4f} USD，準確度 {accuracy:.4f}%" if scored else "尚無驗證實績"
        print(f"{symbol} 必做 {weights['required']:.2%}，選做 {weights['optional']:.2%}，"
              f"訓練回測 MAPE {cv_mape:.4f}%，{result}", flush=True)
    if all(row[-1] is not None for row in metrics):
        average = np.mean([row[-1] for row in metrics])
        print(f"兩題加權三檔平均準確度 {average:.4f}%", flush=True)
        metrics.append(["AVERAGE", "", "", "", metrics[0][4], np.mean([row[-2] for row in metrics]), average])
    write_table(OTHER_METHODS / "project_blend_training_validation.csv",
                ["ticker", "origin", "target", "lead", "required_model", "optional_min_segment_days",
                 "required_forecast_usd", "optional_forecast_usd", "actual_usd"], validation)
    write_table(OTHER_METHODS / "project_blend_forecast.csv",
                ["ticker", "date", "required_forecast_usd", "optional_forecast_usd", "forecast_usd", "actual_usd"],
                predictions)
    write_table(OTHER_METHODS / "project_blend_metrics.csv", ["ticker", "required_weight", "optional_weight", "cv_mape_pct",
                "scored_days", "rmse_usd", "accuracy_proxy_pct"], metrics)


def split_fold_arrays(rows):
    leads = np.array([int(r["lead"]) for r in rows])
    row_weights = 1.0 / (len(np.unique(leads)) * np.bincount(leads)[leads])
    actual = np.array([float(r["actual_usd"]) for r in rows])
    paths = np.array([[float(r["required_forecast_usd"]), float(r["optional_forecast_usd"])] for r in rows])
    return paths, actual, row_weights


def compare_split_project_blend(*, three_stages=False):
    with (OTHER_METHODS / "project_blend_training_validation.csv").open(encoding="utf8", newline="") as stream:
        validation = list(csv.DictReader(stream))
    with (OTHER_METHODS / "project_blend_forecast.csv").open(encoding="utf8", newline="") as stream:
        forecasts = list(csv.DictReader(stream))
    metrics, predictions, audit = [], [], []
    stages = ("early", "middle", "late") if three_stages else ("early", "late")
    label = "三段" if three_stages else "兩段"
    prefix = "three_stage_blend" if three_stages else "split_blend"
    score_groups = ("middle", "late", "mean") if three_stages else ("late",)
    score_columns = [f"{group}_{name}_mape_pct" for group in score_groups for name in ("required", "optional", "blend")]
    print(f"兩題加權比較（{label}回測）", flush=True)
    for symbol in SYMBOLS:
        rows = [r for r in validation if r["ticker"] == symbol]
        origins = sorted({r["origin"] for r in rows})
        if len(origins) < 2 or any(not (r["origin"] < r["target"] <= ORIGIN.isoformat()) for r in rows):
            raise ValueError(f"Invalid training origins or targets for {symbol}")
        if three_stages and len(origins) != 12:
            raise ValueError(f"Expected twelve origins for three groups of four for {symbol}")
        starts = [origins[i * len(origins) // len(stages)] for i in range(len(stages))]
        ends = [*starts[1:], ORIGIN.isoformat()]
        # A forecast can score only within its origin's stage, up to the next stage's first close.
        subsets = [[r for r in rows if start <= r["origin"] < r["target"] <= end]
                   for start, end in zip(starts, ends, strict=True)]
        early_paths, actual, row_weights = split_fold_arrays(subsets[0])
        weights, early_mape = minimum_mape_weights(csr_matrix((early_paths - actual[:, None]) / actual[:, None]),
                                                   row_weights)
        choices = {"required": [1., 0.], "optional": [0., 1.], "blend": weights}
        stage_scores = []
        for subset in subsets[1:]:
            paths, actual, row_weights = split_fold_arrays(subset)
            scores = {}
            for name, candidate in choices.items():
                path = np.round(paths @ candidate, 2)
                scores[name] = 100 * np.dot(row_weights, np.abs(path - actual) / actual)
            stage_scores.append(scores)
        mean_scores = {name: np.mean([score[name] for score in stage_scores]) for name in choices}
        winner = min(choices, key=lambda name: round(mean_scores[name], 10))
        for stage, subset in zip(stages, subsets, strict=True):
            for r in subset:
                audit.append([symbol, stage, r["origin"], r["target"], r["lead"],
                              r["required_forecast_usd"], r["optional_forecast_usd"], r["actual_usd"]])

        actuals, scored = [], []
        for r in (r for r in forecasts if r["ticker"] == symbol):
            path = [float(r["required_forecast_usd"]), float(r["optional_forecast_usd"])]
            prediction = np.round(np.dot(path, choices[winner]), 2)
            predictions.append([symbol, r["date"], winner, *path, f"{prediction:.2f}", r["actual_usd"]])
            if r["actual_usd"]:
                actuals.append(float(r["actual_usd"]))
                scored.append(prediction)
        actuals = np.asarray(actuals)
        score_rmse = rmse(actuals, scored) if scored else None
        accuracy = 100 - 100 * np.mean(np.abs((scored - actuals) / actuals)) if scored else None
        reported = [v for score in stage_scores for v in score.values()]
        if three_stages:
            reported.extend(mean_scores.values())
        metrics.append([symbol, ends[0], *weights, early_mape, *reported, winner, *choices[winner],
                        len(scored), score_rmse, accuracy])
        score_text = f"{accuracy:.4f}%" if scored else "--"
        print(f"{symbol} 前段必做權重 {weights[0]:.2%}，選模平均 MAPE "
              f"加權 {mean_scores['blend']:.4f}%、必做 {mean_scores['required']:.4f}%、"
              f"選做 {mean_scores['optional']:.4f}%，採用 {winner}，準確度 {score_text}")
    if all(row[-1] is not None for row in metrics):
        average = np.mean([row[-1] for row in metrics])
        metrics.append(["AVERAGE", *([""] * (len(metrics[0]) - 4)), metrics[0][-3], np.mean([r[-2] for r in metrics]), average])
        print(f"{label}回測三檔平均準確度 {average:.4f}%", flush=True)
    write_table(OTHER_METHODS / f"{prefix}_training_validation.csv", ["ticker", "stage", "origin", "target", "lead",
                "required_forecast_usd", "optional_forecast_usd", "actual_usd"], audit)
    write_table(OTHER_METHODS / f"{prefix}_forecast.csv", ["ticker", "date", "selected", "required_forecast_usd",
                "optional_forecast_usd", "forecast_usd", "actual_usd"], predictions)
    write_table(OTHER_METHODS / f"{prefix}_metrics.csv", ["ticker", "early_end", "early_required_weight",
                "early_optional_weight", "early_mape_pct", *score_columns, "selected", "required_weight", "optional_weight",
                "scored_days", "rmse_usd", "accuracy_proxy_pct"], metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-through", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Append completed daily closes; existing observations are kept.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--optional", action="store_true",
                        help="Run only the advanced ML project. By default both projects run.")
    mode.add_argument("--split-blend-only", action="store_true",
                      help="Run the two- and three-stage comparisons using saved rolling and final forecast tables.")
    mode.add_argument("--all-experiments", action="store_true",
                      help="Also run the archived model comparisons and cross-project blends.")
    options = parser.parse_args()
    if options.split_blend_only and options.refresh_through:
        parser.error("Run the full forecast when refreshing prices.")
    if options.refresh_through:
        refresh(options.refresh_through)
    if options.split_blend_only:
        compare_split_project_blend()
        compare_split_project_blend(three_stages=True)
    elif options.optional:
        run(optional=True)
    else:
        prices = read_cache()
        required = run(prices=prices)
        if options.all_experiments:
            run(prices=prices, previous_required=True)
        optional = run(optional=True, prices=prices, experiments=options.all_experiments)
        print_daily_comparison(required, optional, prices)
        if options.all_experiments:
            compare_project_blend(prices, required, optional)
            compare_split_project_blend()
            compare_split_project_blend(three_stages=True)

