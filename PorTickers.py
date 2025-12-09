import yfinance as yf
import pandas as pd
import numpy as np
from pypfopt import EfficientFrontier, risk_models, expected_returns
import warnings

# Oculta algunos warnings
warnings.filterwarnings("ignore")


# Compe
# tickers = ["TSLA", "SMU.SN", "NVDA", "CHILE.SN", "BHI.CL", "AMZN",
#           "GOOGL", "GRUBOLIVAR.CL", "PFCORFICOL.CL", "CENCOMALLS.SN", "ISA.CL"]

# SyP500
# tickers = ["TSLA", "AAPL", "GOOGL", "AMZN", "META", "JNJ", "UBER","JPM", "KO", "NKE", "NVDA", "PFE", "BRK-B", "BAC"]

# ALL
tickers = ["PFGRUPSURA.CL", "TSLA", "AAPL", "GOOGL", "AMZN", "META", "JNJ", "UBER", "JPM", "KO", "NKE", "NVDA", "PFE", "BRK-B", "CENCOMALLS.SN", "CCU", "CAP.SN", "SAN", "C", "SMU.SN", "SQM", "PEI.CL", "NUTRESA.CL", "NUAM.SN", "ISA.CL", "GRUPOAVAL.CL", "EXITO.CL", "ENKA.CL", "CONCONCRET.CL", "PFCORFICOL.CL", "MALLPLAZA.SN", "PBR", "BAC", "NU", "ECOPETROL.CL", "BOGOTA.CL", "ETB.CL",
           "GEB.CL", "ITAUCL.SN", "ENELAM.SN", "COPEC.SN", "CHILE.SN", "CFMITNIPSA.SN", "GRUBOLIVAR.CL", "TERPEL.CL", "MINEROS.CL", "PROMIGAS.CL", "BVC.CL", "CX", "BHI.CL", "CNEC.CL", "PFDAVVNDA.CL", "CEMARGOS.CL", "GRUPOARGOS.CL"]

# Emergentes
# tickers = ["CENCOMALLS.SN", "CCU", "CAP.SN", "SAN", "C", "SMU.SN", "SQM", "PEI.CL", "NUTRESA.CL", "NUAM.SN", "ISA.CL", "GRUPOAVAL.CL", "EXITO.CL", "ENKA.CL", "CONCONCRET.CL", "PFCORFICOL.CL", "MALLPLAZA.SN", "PBR", "BAC", "PBR", "BAC", "NU", "ECOPETROL.CL", "BOGOTA.CL", "ETB.CL",
#           "GEB.CL", "ITAUCL.SN", "ENELAM.SN", "COPEC.SN", "CHILE.SN", "CFMITNIPSA.SN", "GRUBOLIVAR.CL", "TERPEL.CL", "MINEROS.CL", "PROMIGAS.CL", "BVC.CL", "CX", "BHI.CL", "CNEC.CL"]


# === 1. Tickers ===
# tickers = ["LTM", "TSLA", "AAPL", "GOOGL", "AMZN", "META", "JNJ", "UBER", "JPM", "KO", "NKE", "NVDA", "PFE", "BRK-B",
#           "CENCOMALLS.SN", "CCU", "CAP.SN", "SAN", "C", "SMU.SN", "SQM", "PEI.CL", "NUTRESA.CL", "NUAM.SN",
#           "ISA.CL", "GRUPOAVAL.CL", "EXITO.CL", "ENKA.CL", "CONCONCRET.CL", "PFCORFICOL.CL", "MALLPLAZA.SN",
#           "PBR", "BAC", "NU", "ECOPETROL.CL", "BOGOTA.CL", "ETB.CL", "GEB.CL", "ITAUCL.SN", "ENELAM.SN",
#           "COPEC.SN", "CHILE.SN", "CFMITNIPSA.SN", "GRUBOLIVAR.CL", "TERPEL.CL", "MINEROS.CL", "PROMIGAS.CL",
#           "BVC.CL", "CX", "BHI.CL", "CNEC.CL"]

# === 2. Descargar datos ===
precios = pd.DataFrame()
print("\n📅 Fechas de cada acción:")

for ticker in tickers:
    print(f"\nDescargando datos de {ticker}...")
    raw_data = yf.download(ticker, period="max",
                           group_by="ticker", auto_adjust=False)

    if isinstance(raw_data.columns, pd.MultiIndex):
        try:
            data = raw_data[ticker]['Adj Close']
        except Exception:
            print(f"⚠️  {ticker} no tiene columna 'Adj Close' válida.")
            continue
    else:
        try:
            data = raw_data['Adj Close']
        except Exception:
            print(f"⚠️  {ticker} no tiene columna 'Adj Close' válida.")
            continue

    if data.empty:
        print(f"⚠️  {ticker} no tiene datos disponibles.")
        continue

    print(
        f"✔️  {ticker}: desde {data.index[0].date()} hasta {data.index[-1].date()}")
    data.name = ticker
    precios = pd.concat([precios, data], axis=1)


# === 3. Filtrar activos con poco historial (opcional) ===
min_dias = 252 * 2  # mínimo 2 años de datos
precios = precios.loc[:, precios.notna().sum() > min_dias]

# === 4. Calcular retornos y estimaciones ===
mu = expected_returns.mean_historical_return(precios, frequency=252)
S = risk_models.risk_matrix(precios, method="ledoit_wolf", frequency=252)

# Eliminar activos con mu inválido
mu = mu.dropna()
S = S.loc[mu.index, mu.index]

# === 5. Portafolio mínima varianza ===
ef_min = EfficientFrontier(mu, S)
pesos_min = ef_min.min_volatility()
limpios_min = ef_min.clean_weights()

# === 6. Portafolio máxima rentabilidad ===
try:
    ef_max_ret = EfficientFrontier(mu, S, solver="ECOS")
    pesos_max_ret = ef_max_ret.max_quadratic_utility()
    limpios_max_ret = ef_max_ret.clean_weights()
except Exception as e:
    print("\n⚠️ Error al calcular portafolio de máxima rentabilidad:", e)
    limpios_max_ret = {ticker: 0 for ticker in mu.index}

# === 7. Portafolio Sharpe máximo ===
try:
    ef_sharpe = EfficientFrontier(mu, S)
    pesos_sharpe = ef_sharpe.max_sharpe(risk_free_rate=0.01 / 252)
    limpios_sharpe = ef_sharpe.clean_weights()
except Exception as e:
    print("\n⚠️ Error al calcular portafolio de máxima Sharpe:", e)
    limpios_sharpe = {ticker: 0 for ticker in mu.index}

# === 8. Crear DataFrame con resultados ===
pesos_df = pd.DataFrame({
    "Activo": list(limpios_min.keys()),
    "Minima Varianza (%)": [round(v * 100, 2) for v in limpios_min.values()],
    "Maxima Rentabilidad (%)": [round(v * 100, 2) for v in limpios_max_ret.values()],
    "Maxima Sharpe (%)": [round(v * 100, 2) for v in limpios_sharpe.values()]
})

# === 9. Nombres de empresas ===
nombres_amigables = []

for ticker in pesos_df["Activo"]:
    try:
        info = yf.Ticker(ticker).info
        nombre = info.get("longName") or info.get("shortName") or ticker
        nombres_amigables.append(f"{nombre} ({ticker})")
    except Exception:
        nombres_amigables.append(f"{ticker} (nombre no encontrado)")

pesos_df["Activo"] = nombres_amigables

# === 10. Mostrar y guardar ===
print("\n=== Distribución de Portafolios (%) ===\n")
print(pesos_df)

pesos_df.to_excel("pesosportafolioshistorico.xlsx", index=False)
print("\n✅ Archivo 'pesosportafolioshistorico.xlsx' guardado correctamente.")
