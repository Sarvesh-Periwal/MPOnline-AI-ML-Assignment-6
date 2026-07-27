# Weather Condition Classification using SVM and Open-Meteo API

## Objective
Fetch live weather data from the Open-Meteo API and build an SVM (RBF kernel) classification model to predict whether the weather is Cool or Warm, based on temperature, relative humidity, surface pressure, and wind speed.

## API Documentation Link
[Open-Meteo Weather API](https://open-meteo.com/) — free, no API key required.

## Libraries Used
- `requests` — fetching data from the Open-Meteo API
- `pandas` — data loading and manipulation
- `numpy` — numerical operations
- `matplotlib` / `seaborn` — data visualization
- `scikit-learn` — StandardScaler, train/test split, SVM Classifier (RBF kernel), evaluation metrics

## Methodology
1. **Data Collection and Understanding** — Pulled hourly `temperature_2m`, `relative_humidity_2m`, `surface_pressure`, and `wind_speed_10m` for a 7-day forecast from the Open-Meteo API, across 10 cities spanning different climates and hemispheres (e.g. New Delhi, Dubai, Singapore, London, Moscow, Reykjavik, Sydney, Cape Town, Nairobi, New York) to get a good mix of both Cool and Warm readings instead of one narrow range from a single city. Combined all responses into one DataFrame and created the target column `Weather_Class` (Warm if temperature ≥ 25°C, else Cool).
2. **Data Preprocessing** — Checked for missing values, dropped non-predictive columns (`time`, `city`), encoded the target (Warm/Cool → 1/0), split the data 80/20 into training and testing sets (stratified on the target), and standardized the four input features using `StandardScaler`.
3. **Model Development** — Trained an SVM Classifier with an RBF kernel on the scaled training data, then predicted the weather class on the test set.
4. **Model Evaluation** — Evaluated the model using Accuracy, Precision, Recall, and F1-score, and visualized results with a Confusion Matrix.

## Results
> This notebook pulls **live** weather data from the internet, so the exact metrics will differ slightly
> every time it's run (it's using the real current forecast). Fill in your own run's numbers here before
> submitting — for example:

| Metric | Value |
|---|---|
| Accuracy | *(fill in from your run)* |
| Precision | *(fill in from your run)* |
| Recall | *(fill in from your run)* |
| F1-Score | *(fill in from your run)* |

**Key observations (template — adjust to match your actual run):**
- The SVM model tends to get a high accuracy overall since temperature (which directly decides the Cool/Warm label through the 25°C cutoff) is itself one of the input features, giving the model a strong signal.
- Most misclassifications (if any) tend to happen for readings close to the 25°C boundary, since those are the hardest to separate.
- Pulling data from cities across very different climates (hot desert cities alongside cold ones) gives a better mix of both classes to learn from, compared to using just one city for one week.

## Conclusion
In this project I used the Open-Meteo API to pull live hourly weather data (temperature, humidity, surface pressure, wind speed) for 10 cities across different climates, and built an SVM classifier with an RBF kernel to predict whether the weather is Cool or Warm (using a 25°C cutoff). After checking for missing values, dropping non-predictive columns like time and city, encoding the target, scaling the features with StandardScaler, and splitting 80/20, I trained the model and evaluated it using accuracy, precision, recall, F1-score and a confusion matrix.

Feature scaling is really important for SVM because the algorithm works by finding the best boundary based on distances between data points, and if one feature like surface_pressure (values around 900-1030) is on a totally different scale than another like wind_speed_10m (single/double digit values), the larger-scale feature would dominate the distance calculation and mess up the boundary the model learns. StandardScaler puts all features on the same scale (mean 0, standard deviation 1) so each one contributes fairly.

One advantage of SVM is that with the RBF kernel it can draw non-linear, flexible boundaries between classes, which works well even when the classes aren't perfectly separable by a straight line. One limitation is that SVM doesn't scale that well to really large datasets (training can get slow) and needs careful tuning of parameters like C and gamma, plus feature scaling, to actually perform well.

---
**Note:** Since the dataset here comes from a live API rather than a fixed CSV, re-running this notebook at a different time will fetch different weather data and can produce slightly different results and observations than shown above. Update the Results/Observations/Conclusion sections with your own run's numbers before submitting.
