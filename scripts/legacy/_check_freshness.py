"""Quick check: is the 12z ECMWF ensemble available on Open-Meteo?"""
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo
import httpx
import numpy as np

now_utc = datetime.now(ZoneInfo("UTC"))
now_et = now_utc.astimezone(ZoneInfo("America/New_York"))
print(f"Current time: {now_utc.strftime('%H:%M UTC')} = {now_et.strftime('%I:%M %p ET')}")

url = "https://ensemble-api.open-meteo.com/v1/ensemble"
tomorrow = date.today() + timedelta(days=1)
params = {
    "latitude": 40.7828, "longitude": -73.9653,
    "daily": "temperature_2m_max",
    "timezone": "America/New_York",
    "forecast_days": 3,
    "models": "ecmwf_ifs025",
}

resp = httpx.get(url, params=params, timeout=15)
data = resp.json()

member_keys = [k for k in data["daily"].keys() if "member" in k]
tomorrow_str = tomorrow.isoformat()

if tomorrow_str in data["daily"]["time"]:
    idx = data["daily"]["time"].index(tomorrow_str)
    vals_c = [data["daily"][k][idx] for k in member_keys if data["daily"][k][idx] is not None]
    vals_f = [v * 9/5 + 32 for v in vals_c]
    print(f"\nNYC forecast for {tomorrow_str}:")
    print(f"  {len(vals_f)} members, mean {np.mean(vals_f):.1f}F, std {np.std(vals_f):.1f}F")
    print(f"  Range: [{min(vals_f):.1f}, {max(vals_f):.1f}]F")

    if now_utc.hour >= 19:
        run, age = "12z", now_utc.hour - 12 + now_utc.minute / 60
    elif now_utc.hour >= 13:
        run, age = "06z (12z may not be here yet)", now_utc.hour - 6 + now_utc.minute / 60
    else:
        run, age = "00z", now_utc.hour + now_utc.minute / 60
    print(f"  Estimated model run: {run}, age ~{age:.1f}h")
    print(f"\n  VERDICT: {'GO' if len(vals_f) >= 40 else 'WAIT'}")
else:
    print(f"  No data for {tomorrow_str} yet - WAIT")
