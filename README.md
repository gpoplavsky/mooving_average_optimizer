# Moving Average Optimizer

Aplicación local en Streamlit para descargar históricos de Yahoo Finance y optimizar combinaciones de medias móviles.

## Instalación

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
```

Activar el entorno:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Instalar dependencias:

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
streamlit run app.py
```

Se abrirá la aplicación en el navegador. Ingresá un ticker de Yahoo Finance (por ejemplo `MP`, `AAPL`, `YPF.BA` o `GGAL.BA`), elegí el período y presioná **Descargar y optimizar**.

## Metodología

- 7 métodos: SMA, EMA, WMA, RMA, VWMA, HMA y DEMA.
- 7 fuentes: Open, High, Low, Close, HL2, HLC3 y OHLC4.
- Períodos desde 5 hasta 200 (configurable).
- Estrategia long-only: cruce del cierre por encima/debajo de la media.
- Señales confirmadas al cierre y ejecutadas en la apertura siguiente.
- Comisión inicial: 0,605% por lado (0,5% + IVA del 21%).
- Precios ajustados por eventos corporativos (`auto_adjust=True`).
- Ranking Top 10, métricas, curvas y exportación CSV.

## Advertencias

Es un prototipo de investigación, no una recomendación de inversión. El ranking se calcula y evalúa sobre el mismo histórico, por lo que puede sufrir sobreajuste. Antes de usarlo operativamente, conviene validar los cálculos con casos conocidos e incorporar validación out-of-sample / Walk Forward. Yahoo Finance puede modificar o limitar su servicio y `yfinance` no es una API oficial de Yahoo.
