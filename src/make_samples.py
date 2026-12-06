"""Write raw-unit sample request bodies taken from the test week."""
import json, os
import numpy as np
import pandas as pd
from features import FEATURES, WINDOW, DAY

df = pd.read_csv("data/telemetry.csv")
raw = df[FEATURES].to_numpy(dtype=np.float64)
os.makedirs("samples", exist_ok=True)


def dump(name, start, length=WINDOW):
    rows = raw[start:start + length].round(4).tolist()
    with open(f"samples/{name}.json", "w") as f:
        json.dump({"window": rows}, f)
    print(f"samples/{name}.json rows={len(rows)} start={df.timestamp[start]} "
          f"type={df.anomaly_type[start]}")


dump("normal", 7 * DAY)
dump("cpu_spike", 7 * DAY + 10 * 60 + 10)
dump("latency", 7 * DAY + 20 * 60 + 30)
dump("bad_shape", 7 * DAY, WINDOW - 1)
