from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


APP_TITLE = "Moving Average Optimizer"
METHODS = ["SMA", "EMA", "WMA", "RMA", "VWMA", "HMA", "DEMA"]
SOURCES = ["Open", "High", "Low", "Close", "HL2", "HLC3", "OHLC4"]
PERIOD_MIN = 5
PERIOD_MAX = 200
FEE_PER_SIDE = 0.005 * 1.21  # 0,5% + IVA 21% = 0,605%


st.set_page_config(page_title=APP_TITLE, page_icon="📈", layout="wide")


def get_source_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    return {
        "Open": o,
        "High": h,
        "Low": l,
        "Close": c,
        "HL2": (h + l) / 2.0,
        "HLC3": (h + l + c) / 3.0,
        "OHLC4": (o + h + l + c) / 4.0,
    }


def rolling_sum(x: np.ndarray, period: int) -> np.ndarray:
    """Trailing rolling sum; first period-1 observations are NaN."""
    out = np.full(x.shape, np.nan, dtype=float)
    if period <= 0 or len(x) < period:
        return out
    cs = np.concatenate(([0.0], np.cumsum(x, dtype=float)))
    out[period - 1:] = cs[period:] - cs[:-period]
    return out


def wma(x: np.ndarray, period: int) -> np.ndarray:
    """Linear weighted moving average, calculated with prefix sums."""
    out = np.full(x.shape, np.nan, dtype=float)
    n = len(x)
    if period <= 0 or n < period:
        return out
    # HMA feeds back a series with a NaN warm-up; cumsum would spread it, so skip it.
    finite = np.isfinite(x)
    first = int(np.argmax(finite)) if finite.any() else n
    if first > 0:
        out[first:] = wma(x[first:], period)
        return out
    idx = np.arange(n, dtype=float)
    cs_x = np.concatenate(([0.0], np.cumsum(x, dtype=float)))
    cs_ix = np.concatenate(([0.0], np.cumsum(idx * x, dtype=float)))
    ends = np.arange(period - 1, n)
    starts = ends - period + 1
    sum_x = cs_x[ends + 1] - cs_x[starts]
    sum_ix = cs_ix[ends + 1] - cs_ix[starts]
    weighted = sum_ix - (starts - 1) * sum_x
    out[ends] = weighted / (period * (period + 1) / 2.0)
    return out


def ema(x: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(x).ewm(span=period, adjust=False, min_periods=period).mean().to_numpy()


def rma(x: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(x).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().to_numpy()


def moving_average(method: str, x: np.ndarray, period: int, volume: np.ndarray) -> np.ndarray:
    if method == "SMA":
        sums = rolling_sum(x, period)
        return sums / period
    if method == "EMA":
        return ema(x, period)
    if method == "WMA":
        return wma(x, period)
    if method == "RMA":
        return rma(x, period)
    if method == "VWMA":
        numerator = rolling_sum(x * volume, period)
        denominator = rolling_sum(volume, period)
        with np.errstate(divide="ignore", invalid="ignore"):
            return numerator / denominator
    if method == "HMA":
        half = max(1, period // 2)
        root = max(1, int(round(np.sqrt(period))))
        raw = 2.0 * wma(x, half) - wma(x, period)
        return wma(raw, root)
    if method == "DEMA":
        first = ema(x, period)
        second = ema(first, period)
        return 2.0 * first - second
    raise ValueError(f"Método desconocido: {method}")


def build_close_state(close: np.ndarray, ma: np.ndarray) -> np.ndarray:
    """State at each close; cross above enters, cross below exits."""
    n = len(close)
    state = np.zeros(n, dtype=np.int8)
    if n < 2:
        return state
    valid = np.isfinite(close) & np.isfinite(ma)
    prev_valid = np.r_[False, valid[:-1]]
    cross_up = valid & prev_valid & (close > ma) & (np.r_[close[0], close[:-1]] <= np.r_[ma[0], ma[:-1]])
    cross_down = valid & prev_valid & (close < ma) & (np.r_[close[0], close[:-1]] >= np.r_[ma[0], ma[:-1]])
    current = 0
    for i in range(n):
        if cross_up[i]:
            current = 1
        elif cross_down[i]:
            current = 0
        state[i] = current
    return state


def backtest(
    df: pd.DataFrame,
    ma: np.ndarray,
    fee: float,
) -> Tuple[dict, np.ndarray, np.ndarray, list]:
    """
    Long-only. Signals are confirmed at close and executed at next open.
    Returns are measured open-to-open. A fee is charged on each entry/exit.
    """
    close = df["Close"].to_numpy(dtype=float)
    opn = df["Open"].to_numpy(dtype=float)
    state_at_close = build_close_state(close, ma)
    position_at_open = np.r_[0, state_at_close[:-1]].astype(np.int8)

    # Return from today's open to next session's open, held position is today's open position.
    gross = np.full(len(df), np.nan, dtype=float)
    if len(df) > 1:
        gross[:-1] = opn[1:] / opn[:-1] - 1.0

    previous_position = np.r_[0, position_at_open[:-1]]
    turnover = np.abs(position_at_open - previous_position)
    net_factor = np.ones(len(df), dtype=float)
    valid_interval = np.isfinite(gross)
    # Market return counts only while the position is open; out of the market is cash at 0%.
    net_factor[valid_interval] = (
        1.0 + position_at_open[valid_interval] * gross[valid_interval]
    ) * np.power(1.0 - fee, turnover[valid_interval])
    # A trade on the last open has no following interval: charge its fee to the previous one.
    if len(df) > 1:
        net_factor[-2] *= np.power(1.0 - fee, turnover[-1])
    net_returns = np.full(len(df), np.nan, dtype=float)
    net_returns[valid_interval] = net_factor[valid_interval] - 1.0

    # Last observation has no next-open return and is excluded from return statistics.
    r = net_returns[valid_interval]
    if len(r) == 0:
        return {}, np.ones(len(df)), position_at_open, []

    equity = np.ones(len(df), dtype=float)
    equity[0] = 1.0
    for i in range(1, len(df)):
        if np.isfinite(net_returns[i - 1]):
            equity[i] = equity[i - 1] * (1.0 + net_returns[i - 1])
        else:
            equity[i] = equity[i - 1]

    years = max((len(r) / 252.0), 1.0 / 252.0)
    final_equity = float(np.prod(1.0 + r))
    cagr = final_equity ** (1.0 / years) - 1.0 if final_equity > 0 else -1.0
    running_max = np.maximum.accumulate(equity)
    drawdowns = equity / np.where(running_max == 0, 1.0, running_max) - 1.0
    max_dd = float(np.nanmin(drawdowns))

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sharpe = (mean_r / std_r) * np.sqrt(252.0) if std_r > 0 else np.nan
    # Downside deviation over all sessions (target 0), not only the negative ones.
    downside_dev = float(np.sqrt(np.mean(np.square(np.minimum(r, 0.0)))))
    sortino = (mean_r / downside_dev) * np.sqrt(252.0) if downside_dev > 0 else np.nan
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan

    # Closed-trade returns use actual execution opens and both transaction costs.
    trades = []
    in_trade = False
    entry_open = None
    for i in range(len(df)):
        pos = int(position_at_open[i])
        prev = int(previous_position[i])
        if prev == 0 and pos == 1:
            in_trade = True
            entry_open = opn[i]
        elif prev == 1 and pos == 0 and in_trade and entry_open is not None:
            tr = (opn[i] / entry_open) * ((1.0 - fee) ** 2) - 1.0
            trades.append(float(tr))
            in_trade = False
            entry_open = None

    wins = [x for x in trades if x > 0]
    losses = [x for x in trades if x < 0]
    gross_profit = float(sum(wins))
    gross_loss = float(abs(sum(losses)))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else np.nan)

    metrics = {
        "CAGR": cagr,
        "Max Drawdown": max_dd,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Profit Factor": profit_factor,
        "Operaciones": len(trades),
        "Tasa de acierto": len(wins) / len(trades) if trades else np.nan,
        "Calmar": calmar,
        "Capital final": final_equity,
    }
    return metrics, equity, position_at_open, trades


@st.cache_data(ttl=900, show_spinner=False)
def download_history(ticker: str, period: str) -> pd.DataFrame:
    ticker = ticker.strip().upper()
    data = yf.Ticker(ticker).history(
        period=period,
        interval="1d",
        auto_adjust=True,
        actions=False,
        raise_errors=True,
    )
    if data is None or data.empty:
        raise ValueError(
            f"Yahoo Finance no devolvió cotizaciones para '{ticker}'. "
            "Verificá el símbolo y el mercado."
        )

    # Normalize column names and remove possible multi-index wrapper.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Faltan columnas en la respuesta de Yahoo Finance: {missing}")

    data = data[required].copy()
    data.index = pd.to_datetime(data.index)
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["Open", "High", "Low", "Close"])
    data["Volume"] = data["Volume"].fillna(0.0)
    data = data[(data["Open"] > 0) & (data["Close"] > 0)]
    if len(data) < 30:
        raise ValueError(f"El histórico de {ticker} tiene solo {len(data)} ruedas; es insuficiente.")
    return data


def format_pct(x):
    return "—" if pd.isna(x) else f"{x:.2%}"


def format_num(x, digits=2):
    if pd.isna(x):
        return "—"
    if np.isinf(x):
        return "∞"
    return f"{x:.{digits}f}"


def run_optimizer(df: pd.DataFrame, max_period: int, fee: float, min_trades: int):
    arrays = get_source_arrays(df)
    volume = df["Volume"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    results = []

    total = len(METHODS) * len(SOURCES) * (max_period - PERIOD_MIN + 1)
    progress = st.progress(0.0, text="Preparando combinaciones…")
    status = st.empty()
    done = 0
    start_time = time.time()

    for method in METHODS:
        for source in SOURCES:
            x = arrays[source]
            for period in range(PERIOD_MIN, max_period + 1):
                ma = moving_average(method, x, period, volume)
                metrics = backtest(df, ma, fee)[0]
                done += 1

                if metrics and metrics["Operaciones"] >= min_trades and np.isfinite(metrics["CAGR"]):
                    row = {"Método": method, "Fuente": source, "Período": period, **metrics}
                    results.append(row)

                if done % 100 == 0 or done == total:
                    progress.progress(done / total, text=f"Calculando: {done:,} / {total:,}")
                    status.caption(f"Tiempo transcurrido: {time.time() - start_time:.1f} s")

    progress.empty()
    status.empty()
    # Curves are not kept (memory); main() recomputes the selected one.
    return pd.DataFrame(results)


def main():
    st.title("📈 Moving Average Optimizer")
    st.caption("Optimización histórica de medias móviles · Datos de Yahoo Finance · Estrategia long-only")

    with st.sidebar:
        st.header("Configuración")
        ticker = st.text_input("Ticker de Yahoo Finance", value="MP").strip().upper()
        period_label = st.selectbox(
            "Histórico",
            ["Máximo disponible", "10 años", "5 años", "2 años", "1 año"],
            index=0,
        )
        period_map = {
            "Máximo disponible": "max",
            "10 años": "10y",
            "5 años": "5y",
            "2 años": "2y",
            "1 año": "1y",
        }
        max_period = st.slider("Período máximo de media", min_value=20, max_value=200, value=200, step=5)
        min_trades = st.number_input("Operaciones cerradas mínimas", min_value=0, max_value=100, value=3, step=1)
        fee_pct = st.number_input(
            "Comisión por lado (% incluyendo IVA)",
            min_value=0.0,
            max_value=5.0,
            value=FEE_PER_SIDE * 100.0,
            step=0.05,
            format="%.3f",
        )
        ranking_metric = st.selectbox(
            "Ordenar ranking por",
            ["Sharpe", "CAGR", "Calmar", "Profit Factor", "Sortino"],
            index=0,
        )
        run = st.button("Descargar y optimizar", type="primary", use_container_width=True)

    st.info(
        "La señal se confirma al cierre y se ejecuta en la apertura siguiente. "
        "Se evalúan posiciones long-only: entrada al cruzar el cierre por encima de la media "
        "y salida al cruzarla por debajo."
    )

    if run:
        if not ticker:
            st.error("Ingresá un ticker.")
            st.stop()
        try:
            with st.spinner(f"Descargando histórico de {ticker} desde Yahoo Finance…"):
                df = download_history(ticker, period_map[period_label])
            st.session_state["ticker"] = ticker
            st.session_state["history"] = df
            st.session_state["period_label"] = period_label
            st.success(
                f"{ticker}: {len(df):,} ruedas descargadas "
                f"({df.index[0].date()} a {df.index[-1].date()}). "
                "Precios ajustados por eventos corporativos."
            )
            results = run_optimizer(
                df, max_period, fee_pct / 100.0, int(min_trades)
            )
            st.session_state["results"] = results
            st.session_state["optimizer_config"] = {
                "max_period": max_period,
                "fee": fee_pct / 100.0,
                "min_trades": int(min_trades),
            }
        except Exception as exc:
            st.error(f"No se pudo completar el análisis: {exc}")
            st.stop()

    if "results" in st.session_state and st.session_state["results"].empty:
        config = st.session_state["optimizer_config"]
        st.warning(
            f"Ninguna combinación de {st.session_state['ticker']} llegó a "
            f"{config['min_trades']} operaciones cerradas. Bajá el mínimo o elegí un histórico más largo."
        )
        st.stop()

    if "results" not in st.session_state:
        st.markdown(
            """
            ### Cómo usarlo
            1. Escribí un ticker reconocido por Yahoo Finance (por ejemplo `MP`, `AAPL`, `YPF.BA` o `GGAL.BA`).
            2. Elegí el período histórico.
            3. Presioná **Descargar y optimizar**.

            El programa prueba SMA, EMA, WMA, RMA, VWMA, HMA y DEMA; siete fuentes de precio;
            y todos los períodos desde 5 hasta el máximo seleccionado.
            """
        )
        st.stop()

    results = st.session_state["results"].copy()
    ticker = st.session_state.get("ticker", ticker)
    df = st.session_state["history"]

    if ranking_metric not in results.columns:
        ranking_metric = "Sharpe"
    results = results.sort_values(ranking_metric, ascending=False, na_position="last").reset_index(drop=True)
    top = results.head(10).copy()

    st.subheader(f"Resultados para {ticker}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cotizaciones", f"{len(df):,}")
    c2.metric("Combinaciones evaluadas", f"{len(METHODS) * len(SOURCES) * (st.session_state['optimizer_config']['max_period'] - PERIOD_MIN + 1):,}")
    c3.metric("Combinaciones en ranking", f"{len(results):,}")
    c4.metric("Histórico", f"{df.index[0].date()} → {df.index[-1].date()}")

    if len(df) < 252:
        st.warning(
            "La muestra tiene menos de un año de ruedas. Las métricas anualizadas y el ranking "
            "pueden ser inestables; interpretalos con cautela."
        )
    if len(df) < 500:
        st.warning(
            "El histórico es relativamente corto. Las combinaciones con períodos largos tienen "
            "menos observaciones útiles y mayor riesgo de sobreajuste."
        )

    display = top.copy()
    for col in ["CAGR", "Max Drawdown", "Tasa de acierto"]:
        display[col] = display[col].map(format_pct)
    for col in ["Sharpe", "Sortino", "Profit Factor", "Calmar"]:
        display[col] = display[col].map(format_num)
    display["Capital final"] = display["Capital final"].map(lambda x: format_num(x, 3))
    st.markdown("### Top 10 combinaciones")
    st.dataframe(display, use_container_width=True, hide_index=True)

    csv = results.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Descargar ranking completo (CSV)",
        data=csv,
        file_name=f"{ticker}_moving_average_ranking.csv",
        mime="text/csv",
    )

    key_options = [
        (row["Método"], row["Fuente"], int(row["Período"]))
        for _, row in top.iterrows()
    ]
    labels = [
        f"{m} · {s} · {p}"
        for m, s, p in key_options
    ]
    selected_label = st.selectbox("Ver curva y señales de una combinación", labels)
    selected_key = key_options[labels.index(selected_label)]
    selected_row = results[
        (results["Método"] == selected_key[0])
        & (results["Fuente"] == selected_key[1])
        & (results["Período"] == selected_key[2])
    ].iloc[0]
    selected_ma = moving_average(
        selected_key[0],
        get_source_arrays(df)[selected_key[1]],
        selected_key[2],
        df["Volume"].to_numpy(dtype=float),
    )
    selected_equity = backtest(df, selected_ma, st.session_state["optimizer_config"]["fee"])[1]

    price_fig = go.Figure()
    price_fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Precio ajustado", line=dict(width=1.4)))
    price_fig.add_trace(go.Scatter(x=df.index, y=selected_ma, name=f"MA {selected_label}", line=dict(width=1.5)))
    price_fig.update_layout(
        title=f"{ticker} · Precio y media móvil ganadora",
        xaxis_title="Fecha",
        yaxis_title="Precio ajustado",
        hovermode="x unified",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(price_fig, use_container_width=True)

    equity_fig = go.Figure()
    equity_fig.add_trace(go.Scatter(x=df.index, y=selected_equity, name="Capital", fill="tozeroy"))
    equity_fig.update_layout(
        title="Curva de capital (base 1, sin aportes ni retiros)",
        xaxis_title="Fecha",
        yaxis_title="Capital",
        hovermode="x unified",
        height=330,
    )
    st.plotly_chart(equity_fig, use_container_width=True)

    metric_cols = st.columns(4)
    metric_cols[0].metric("CAGR", format_pct(selected_row["CAGR"]))
    metric_cols[1].metric("Max Drawdown", format_pct(selected_row["Max Drawdown"]))
    metric_cols[2].metric("Sharpe", format_num(selected_row["Sharpe"]))
    metric_cols[3].metric("Operaciones cerradas", int(selected_row["Operaciones"]))

    st.caption(
        f"Combinación seleccionada: {selected_key[0]} sobre {selected_key[1]}, "
        f"período {selected_key[2]}. Comisión: "
        f"{st.session_state['optimizer_config']['fee']:.3%} por lado."
    )

    with st.expander("Metodología y advertencias"):
        st.markdown(
            """
            - **Universo:** SMA, EMA, WMA, RMA, VWMA, HMA y DEMA; fuentes Open, High, Low,
              Close, HL2, HLC3 y OHLC4; períodos de 5 a 200 (o el máximo elegido).
            - **Ejecución:** cruce confirmado al cierre; ejecución en la apertura de la rueda siguiente.
            - **Costos:** comisión por lado configurable. Valor inicial: 0,605% (0,5% más IVA del 21%).
            - **Precios:** Yahoo Finance se consulta con `auto_adjust=True`; OHLC queda ajustado por
              eventos corporativos. El backtest usa retornos apertura-a-apertura.
            - **Capital:** base 1, sin apalancamiento, posiciones cortas, impuestos adicionales,
              spread ni deslizamiento. No se fuerza el cierre de una posición abierta al final del histórico.
            - **Métricas:** CAGR y ratios anualizados con 252 ruedas. Profit Factor y tasa de acierto
              se calculan sobre operaciones cerradas; una operación abierta al final no integra esas métricas.
            - **Riesgo de sobreajuste:** el ranking selecciona la mejor combinación dentro del mismo
              histórico utilizado para evaluarla. No equivale a un resultado fuera de muestra. Para usarlo
              como herramienta de decisión, conviene agregar validación temporal y Walk Forward.
            - **Yahoo Finance:** `yfinance` es una librería comunitaria que accede a interfaces de Yahoo;
              la disponibilidad, cobertura y límites de consulta dependen del proveedor.
            """
        )


if __name__ == "__main__":
    main()
