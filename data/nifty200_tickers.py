"""
NIFTY 200 universe with sector classifications.
Tickers use yfinance suffix (.NS for NSE).
"""

NIFTY_200 = {
    # Financial Services
    "HDFCBANK.NS": "Financial Services",
    "ICICIBANK.NS": "Financial Services",
    "SBIN.NS": "Financial Services",
    "KOTAKBANK.NS": "Financial Services",
    "AXISBANK.NS": "Financial Services",
    "BAJFINANCE.NS": "Financial Services",
    "BAJAJFINSV.NS": "Financial Services",
    "INDUSINDBK.NS": "Financial Services",
    "HDFCLIFE.NS": "Financial Services",
    "SBILIFE.NS": "Financial Services",
    "ICICIPRULI.NS": "Financial Services",
    "ICICIGI.NS": "Financial Services",
    "CHOLAFIN.NS": "Financial Services",
    "SHRIRAMFIN.NS": "Financial Services",
    "PFC.NS": "Financial Services",
    "RECLTD.NS": "Financial Services",
    "BAJAJHLDNG.NS": "Financial Services",
    "LICI.NS": "Financial Services",
    "MUTHOOTFIN.NS": "Financial Services",
    "HDFCAMC.NS": "Financial Services",
    "BANKBARODA.NS": "Financial Services",
    "PNB.NS": "Financial Services",
    "CANBK.NS": "Financial Services",
    "FEDERALBNK.NS": "Financial Services",
    "IDFCFIRSTB.NS": "Financial Services",
    "AUBANK.NS": "Financial Services",
    "BANDHANBNK.NS": "Financial Services",
    "IOB.NS": "Financial Services",
    "UNIONBANK.NS": "Financial Services",
    "YESBANK.NS": "Financial Services",
    "IRFC.NS": "Financial Services",

    # Information Technology
    "TCS.NS": "Information Technology",
    "INFY.NS": "Information Technology",
    "HCLTECH.NS": "Information Technology",
    "WIPRO.NS": "Information Technology",
    "TECHM.NS": "Information Technology",
    "LTIM.NS": "Information Technology",
    "PERSISTENT.NS": "Information Technology",
    "COFORGE.NS": "Information Technology",
    "MPHASIS.NS": "Information Technology",
    "OFSS.NS": "Information Technology",
    "LTTS.NS": "Information Technology",
    "TATAELXSI.NS": "Information Technology",

    # Oil, Gas & Consumable Fuels
    "RELIANCE.NS": "Oil Gas & Consumable Fuels",
    "ONGC.NS": "Oil Gas & Consumable Fuels",
    "COALINDIA.NS": "Oil Gas & Consumable Fuels",
    "BPCL.NS": "Oil Gas & Consumable Fuels",
    "IOC.NS": "Oil Gas & Consumable Fuels",
    "HINDPETRO.NS": "Oil Gas & Consumable Fuels",
    "GAIL.NS": "Oil Gas & Consumable Fuels",
    "OIL.NS": "Oil Gas & Consumable Fuels",
    "PETRONET.NS": "Oil Gas & Consumable Fuels",
    "IGL.NS": "Oil Gas & Consumable Fuels",
    "GUJGASLTD.NS": "Oil Gas & Consumable Fuels",
    "MGL.NS": "Oil Gas & Consumable Fuels",

    # FMCG
    "HINDUNILVR.NS": "FMCG",
    "ITC.NS": "FMCG",
    "NESTLEIND.NS": "FMCG",
    "BRITANNIA.NS": "FMCG",
    "TATACONSUM.NS": "FMCG",
    "DABUR.NS": "FMCG",
    "GODREJCP.NS": "FMCG",
    "MARICO.NS": "FMCG",
    "COLPAL.NS": "FMCG",
    "VBL.NS": "FMCG",
    "UBL.NS": "FMCG",
    "PGHH.NS": "FMCG",

    # Automobile
    "MARUTI.NS": "Automobile",
    "M&M.NS": "Automobile",
    "TATAMOTORS.NS": "Automobile",
    "BAJAJ-AUTO.NS": "Automobile",
    "EICHERMOT.NS": "Automobile",
    "HEROMOTOCO.NS": "Automobile",
    "TVSMOTOR.NS": "Automobile",
    "ASHOKLEY.NS": "Automobile",
    "BOSCHLTD.NS": "Automobile",
    "MOTHERSON.NS": "Automobile",
    "BHARATFORG.NS": "Automobile",
    "MRF.NS": "Automobile",
    "BALKRISIND.NS": "Automobile",
    "APOLLOTYRE.NS": "Automobile",
    "TIINDIA.NS": "Automobile",

    # Healthcare
    "SUNPHARMA.NS": "Healthcare",
    "DRREDDY.NS": "Healthcare",
    "CIPLA.NS": "Healthcare",
    "DIVISLAB.NS": "Healthcare",
    "APOLLOHOSP.NS": "Healthcare",
    "LUPIN.NS": "Healthcare",
    "AUROPHARMA.NS": "Healthcare",
    "TORNTPHARM.NS": "Healthcare",
    "ZYDUSLIFE.NS": "Healthcare",
    "ALKEM.NS": "Healthcare",
    "BIOCON.NS": "Healthcare",
    "MAXHEALTH.NS": "Healthcare",
    "FORTIS.NS": "Healthcare",
    "GLAND.NS": "Healthcare",
    "LAURUSLABS.NS": "Healthcare",

    # Metals & Mining
    "TATASTEEL.NS": "Metals & Mining",
    "JSWSTEEL.NS": "Metals & Mining",
    "HINDALCO.NS": "Metals & Mining",
    "VEDL.NS": "Metals & Mining",
    "JINDALSTEL.NS": "Metals & Mining",
    "SAIL.NS": "Metals & Mining",
    "NMDC.NS": "Metals & Mining",
    "HINDZINC.NS": "Metals & Mining",
    "NATIONALUM.NS": "Metals & Mining",
    "APLAPOLLO.NS": "Metals & Mining",
    "JSL.NS": "Metals & Mining",

    # Power
    "NTPC.NS": "Power",
    "POWERGRID.NS": "Power",
    "ADANIPOWER.NS": "Power",
    "TATAPOWER.NS": "Power",
    "JSWENERGY.NS": "Power",
    "TORNTPOWER.NS": "Power",
    "NHPC.NS": "Power",
    "SJVN.NS": "Power",
    "ADANIGREEN.NS": "Power",
    "ADANIENSOL.NS": "Power",

    # Construction & Construction Materials
    "LT.NS": "Construction",
    "ULTRACEMCO.NS": "Construction Materials",
    "GRASIM.NS": "Construction Materials",
    "SHREECEM.NS": "Construction Materials",
    "AMBUJACEM.NS": "Construction Materials",
    "ACC.NS": "Construction Materials",
    "DALBHARAT.NS": "Construction Materials",
    "JKCEMENT.NS": "Construction Materials",
    "RAMCOCEM.NS": "Construction Materials",

    # Capital Goods
    "SIEMENS.NS": "Capital Goods",
    "ABB.NS": "Capital Goods",
    "BEL.NS": "Capital Goods",
    "HAL.NS": "Capital Goods",
    "BHEL.NS": "Capital Goods",
    "CUMMINSIND.NS": "Capital Goods",
    "HAVELLS.NS": "Capital Goods",
    "POLYCAB.NS": "Capital Goods",
    "ABBOTINDIA.NS": "Capital Goods",
    "THERMAX.NS": "Capital Goods",
    "SUZLON.NS": "Capital Goods",
    "CGPOWER.NS": "Capital Goods",

    # Telecom
    "BHARTIARTL.NS": "Telecom",
    "IDEA.NS": "Telecom",
    "INDUSTOWER.NS": "Telecom",

    # Consumer Services
    "DMART.NS": "Consumer Services",
    "TRENT.NS": "Consumer Services",
    "TITAN.NS": "Consumer Durables",
    "ZOMATO.NS": "Consumer Services",
    "JUBLFOOD.NS": "Consumer Services",
    "NAUKRI.NS": "Consumer Services",
    "IRCTC.NS": "Consumer Services",
    "INDHOTEL.NS": "Consumer Services",
    "DEVYANI.NS": "Consumer Services",

    # Consumer Durables
    "ASIANPAINT.NS": "Consumer Durables",
    "BERGEPAINT.NS": "Consumer Durables",
    "PIDILITIND.NS": "Consumer Durables",
    "VOLTAS.NS": "Consumer Durables",
    "DIXON.NS": "Consumer Durables",
    "BLUESTARCO.NS": "Consumer Durables",
    "WHIRLPOOL.NS": "Consumer Durables",
    "CROMPTON.NS": "Consumer Durables",
    "KAJARIACER.NS": "Consumer Durables",

    # Chemicals
    "UPL.NS": "Chemicals",
    "PIIND.NS": "Chemicals",
    "SRF.NS": "Chemicals",
    "DEEPAKNTR.NS": "Chemicals",
    "AARTIIND.NS": "Chemicals",
    "ATUL.NS": "Chemicals",
    "TATACHEM.NS": "Chemicals",
    "GNFC.NS": "Chemicals",
    "COROMANDEL.NS": "Chemicals",
    "CHAMBLFERT.NS": "Chemicals",
    "LINDEINDIA.NS": "Chemicals",
    "SOLARINDS.NS": "Chemicals",

    # Realty
    "DLF.NS": "Realty",
    "GODREJPROP.NS": "Realty",
    "OBEROIRLTY.NS": "Realty",
    "PRESTIGE.NS": "Realty",
    "PHOENIXLTD.NS": "Realty",
    "LODHA.NS": "Realty",

    # Services / Logistics
    "ADANIPORTS.NS": "Services",
    "CONCOR.NS": "Services",
    "INDIGO.NS": "Services",
    "DELHIVERY.NS": "Services",

    # Diversified
    "ADANIENT.NS": "Diversified",

    # Media
    "ZEEL.NS": "Media",
    "PVRINOX.NS": "Media",
    "SUNTV.NS": "Media",

    # Textiles
    "PAGEIND.NS": "Textiles",
    "TRIDENT.NS": "Textiles",
}

# Benchmark indices — NIFTY 100 added
BENCHMARKS = {
    "NIFTY 50": "^NSEI",
    "NIFTY 100": "^CNX100",
    "NIFTY 200": "^CNX200",
    "NIFTY 500": "^CRSLDX",
    "NIFTY MIDCAP 100": "NIFTY_MIDCAP_100.NS",
    "NIFTY BANK": "^NSEBANK",
    "BSE SENSEX": "^BSESN",
}


def get_tickers():
    return sorted(NIFTY_200.keys())


def get_sector(ticker):
    return NIFTY_200.get(ticker, "Unknown")


def get_sector_map(tickers):
    return {t: get_sector(t) for t in tickers}