import httpx

async def fetch_farm_weather(lat: float, lon: float) -> dict:
    params = {"latitude": lat, "longitude": lon, "daily": "temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum", "forecast_days": 7, "timezone": "Asia/Kolkata"}
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get("https://api.open-meteo.com/v1/forecast", params=params)
            r.raise_for_status()
            d = r.json()["daily"]
            t = sum(d["temperature_2m_mean"]) / len(d["temperature_2m_mean"])
            h = sum(d["relative_humidity_2m_mean"]) / len(d["relative_humidity_2m_mean"])
            rain = sum(d["precipitation_sum"])
            risk = "High Rainfall Risk" if rain > 120 else ("Heat Stress Risk" if t > 37 else "Favorable")
            return {"temperature": round(t, 2), "humidity": round(h, 2), "rainfall_7d": round(rain, 2), "risk_flag": risk, "source": "open-meteo"}
    except Exception:
        return {"temperature": 26.0, "humidity": 65.0, "rainfall_7d": 50.0, "risk_flag": "Seasonal baseline", "source": "fallback"}
