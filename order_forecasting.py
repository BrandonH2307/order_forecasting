
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

DAYS = 365

day = np.arange(DAYS)
trend = 100 + 0.15 * day
weekly = 20 * np.sin(2 * np.pi * day / 7)
noise = rng.normal(0, 8, DAYS)

volume = trend + weekly + noise

# Split into training and testing data
split = 300
train, test = volume[:split], volume[split:]

# Graph 1: Full year
plt.figure(figsize=(12, 5))
plt.plot(day, volume)
plt.title("Daily Order Volume - Full Year")
plt.xlabel("Day")
plt.ylabel("Order Volume")
plt.grid()
plt.savefig("full_year.png")
plt.close()
# Graph 2: First 30 days
plt.figure(figsize=(12, 5))
plt.plot(day[:30], volume[:30], marker="o")
plt.title("Daily Order Volume - First 30 Days")
plt.xlabel("Day")
plt.ylabel("Order Volume")
plt.grid()
plt.savefig("first_30_days.png")
plt.close()

# Part 2: Three Baselines

def mae(actual, predicted):
    """Mean absolute error - average number of orders we were off by."""
    return np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)))

# Actual order volume for the last 65 days
actual = test

# 2.1 Average baseline
average_prediction = np.full(len(test), np.mean(train))
average_mae = mae(actual, average_prediction)

# 2.2 Naive baseline
naive_prediction = volume[split-1:-1]
naive_mae = mae(actual, naive_prediction)

# 2.3 Seasonal naive baseline
seasonal_prediction = volume[split-7:-7]
seasonal_mae = mae(actual, seasonal_prediction)

# Display results
print("\nPart 2: Baseline Results")
print("------------------------------")
print(f"Average MAE:        {average_mae:.2f}")
print(f"Naive MAE:          {naive_mae:.2f}")
print(f"Seasonal Naive MAE: {seasonal_mae:.2f}")
# Part 4: Give the Model the Day of the Week

# Create training data with the day number and weekday columns
X = np.column_stack(
    [day[:split]] +
    [(day[:split] % 7 == k).astype(float) for k in range(7)]
)

# Train the model
beta, *_ = np.linalg.lstsq(X, train, rcond=None)

# Create test data with the same columns
Xt = np.column_stack(
    [day[split:]] +
    [(day[split:] % 7 == k).astype(float) for k in range(7)]
)

# Make predictions
better = Xt @ beta

# Calculate MAE
better_mae = mae(test, better)

print("\nPart 4: Improved Model Results")
print("------------------------------")
print(f"Improved Model MAE: {better_mae:.2f}")