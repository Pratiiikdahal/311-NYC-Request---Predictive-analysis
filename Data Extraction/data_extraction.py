import requests
import csv
import io
import time
import os

# NYC 311 dataset API
url = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"

# Extraction settings
target_rows = 100000
batch_size = 10000
offset = 0
total_rows = 0

file_name = "nyc_311_100000.csv"

with open(file_name, "w", newline="", encoding="utf-8-sig") as file:

    writer = None

    while total_rows < target_rows:

        params = {
            "$select": "*",
            "$limit": batch_size,
            "$offset": offset,
            "$order": ":id"
        }

        print(f"Downloading records from offset {offset}...")

        response = requests.get(url, params=params, timeout=180)
        response.raise_for_status()

        reader = csv.reader(io.StringIO(response.content.decode("utf-8-sig")))
        rows = list(reader)

        if len(rows) <= 1:
            print("No more records available.")
            break

        # Write the header only once
        if writer is None:
            writer = csv.writer(file)
            writer.writerow(rows[0])

        records = rows[1:]

        # Do not exceed the requested total
        remaining = target_rows - total_rows
        records = records[:remaining]

        writer.writerows(records)

        batch_count = len(records)
        total_rows += batch_count
        offset += batch_count

        print(f"Downloaded: {total_rows:,} records")

        if batch_count < batch_size:
            break

        time.sleep(1)

print("\nExtraction completed!")
print("Total records:", total_rows)
print("File location:", os.path.abspath(file_name))