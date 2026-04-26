import pandas as pd
import matplotlib.pyplot as plt

# Load metrics
df = pd.read_csv("../metrics/metrics.csv")

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Sort values
df = df.sort_values("timestamp")

# Plot metrics over time
plt.figure()


plt.plot(df["timestamp"], df["accuracy"], label="Accuracy")
plt.plot(df["timestamp"], df["f1"], label="F1 Score")

plt.xlabel("Time")
plt.ylabel("Score")
plt.title("Model Performance Over Time")

plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

plt.figure()

plt.plot(df["timestamp"], df["f1_group_0"], label="Group 0")
plt.plot(df["timestamp"], df["f1_group_1"], label="Group 1")

plt.xlabel("Time")
plt.ylabel("F1 Score")
plt.title("Fairness Monitoring")

plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()