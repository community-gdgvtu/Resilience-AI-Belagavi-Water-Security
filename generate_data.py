import pandas as pd
import numpy as np
from google.cloud import bigquery
import datetime

# Generate 5 years of realistic daily data for Belagavi (2021 to 2026)
np.random.seed(42)
dates = pd.date_range(start="2021-01-01", end="2026-03-21", freq='D')

# Base level + seasonal sine wave (peaks after monsoons) + noise
base_level = 15.0 
seasonality = 10.0 * np.sin(2 * np.pi * dates.dayofyear / 365.25 - np.pi/2) 
noise = np.random.normal(0, 1.5, len(dates))
water_levels = np.maximum(base_level + seasonality + noise, 2.0) # Floor at 2 TMC

df = pd.DataFrame({'date': dates, 'water_level_tmc': water_levels})

# Upload to BigQuery
client = bigquery.Client()
table_id = f"{client.project}.vtu_workspace.belagavi_water_data"
job_config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
job = client.load_table_from_dataframe(df, table_id, job_config=job_config)
job.result()

print(f"✅ Successfully loaded {len(df)} rows of Belagavi water data into BigQuery!")
