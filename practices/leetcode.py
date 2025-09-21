import pandas as pd
from collections import Counter


pickup_id = int(input())
df = pd.read_csv(r"C:\Users\user\Downloads\rides_data.csv")
rides = df[df['pickup_location_id'] == pickup_id]


if rides.empty:
    print(0)

else:
    # Excluding where dropoff equals pickup
    valid_rides = rides[rides['dropoff_location_id'] != pickup_id]

    # If invalid, output 0
    if valid_rides.empty:
        print(0)

    else:
        counts = Counter(valid_rides['dropoff_location_id'])
        print(min(id for id, count in counts.items() if count == max(counts.values())))