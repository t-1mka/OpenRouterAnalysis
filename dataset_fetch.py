import requests
import pandas as pd

API_KEY = "your-api-key"
url = "https://openrouter.ai/api/v1/datasets/rankings-daily"
# proxies = {} use if you have a proxy or vpn
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "User-Agent": "Mozilla/5.0"
}
params = {
    "start_date": "2026-09-09",
    "end_date": "2026-12-08"
}
response = requests.get(url, headers=headers, params=params, proxies=proxies)
response.raise_for_status()
print(response.status_code)

payload = response.json()
records = payload.get("data", payload)
df = pd.DataFrame(records)
df.to_csv("dataset.csv", index=False, encoding="utf-8")
print(list(df.columns))
print(df.head(3))
