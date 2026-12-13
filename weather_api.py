"""
Real weather integration using the Open-Meteo API (https://open-meteo.com).

Open-Meteo is free, requires NO API key, and provides both geocoding
(city name -> latitude/longitude) and historical weather (actual recorded
temperature/humidity, not a forecast) going back decades. This module is
used by the Streamlit "Real Weather Simulation" page so the building
environment can be driven by real recorded weather for a city and date the
user picks, instead of the synthetic sine-wave model.

Requires internet access when called (obviously) — every function raises a
plain Exception with a human-readable message on failure, which the
Streamlit page catches and displays instead of crashing.
"""

import numpy as np
import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEOUT = 10


def geocode_city(city_name: str):
    """Resolve a free-text city name to coordinates.
    Returns dict: {name, country, admin1, latitude, longitude, timezone}
    Raises Exception with a friendly message if not found or network fails.
    """
    if not city_name or len(city_name.strip()) < 2:
        raise ValueError("Please enter at least 2 characters for the city name.")

    try:
        resp = requests.get(
            GEOCODING_URL,
            params={"name": city_name.strip(), "count": 1, "language": "en", "format": "json"},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.RequestException as e:
        raise Exception(
            f"Couldn't reach the weather geocoding service (no internet, or it's down). Details: {e}"
        )

    results = data.get("results")
    if not results:
        raise Exception(f"No city found matching '{city_name}'. Try a different spelling or a nearby major city.")

    r = results[0]
    return {
        "name": r.get("name"),
        "country": r.get("country", ""),
        "admin1": r.get("admin1", ""),
        "latitude": r["latitude"],
        "longitude": r["longitude"],
        "timezone": r.get("timezone", "auto"),
    }


def fetch_historical_weather(latitude: float, longitude: float, date_str: str):
    """Fetch REAL recorded hourly weather for one calendar date (YYYY-MM-DD).
    Returns dict: {hours: [0..23], temperature_c: [24 floats], humidity_pct: [24 floats]}
    Raises Exception with a friendly message on failure.
    """
    try:
        resp = requests.get(
            ARCHIVE_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "start_date": date_str,
                "end_date": date_str,
                "hourly": "temperature_2m,relative_humidity_2m",
                "timezone": "auto",
            },
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.RequestException as e:
        raise Exception(
            f"Couldn't reach the weather archive service (no internet, or it's down). Details: {e}"
        )

    hourly = data.get("hourly")
    if not hourly or "temperature_2m" not in hourly:
        raise Exception(
            f"No weather data available for {date_str} at this location. "
            f"Try a date at least a few days in the past."
        )

    temps = hourly["temperature_2m"]
    humidity = hourly.get("relative_humidity_2m", [50.0] * len(temps))

    if any(t is None for t in temps):
        raise Exception(
            f"Weather data for {date_str} is incomplete (some hours missing). Try a different date."
        )

    return {
        "hours": list(range(len(temps))),
        "temperature_c": [float(t) for t in temps],
        "humidity_pct": [float(h) if h is not None else 50.0 for h in humidity],
    }


def resample_hourly_to_steps(hourly_values, steps_per_day):
    """Linearly interpolate 24 (or N) hourly readings to `steps_per_day` steps
    (e.g. 96 steps for 15-minute intervals across a 24h day)."""
    hourly_values = np.asarray(hourly_values, dtype=np.float32)
    n_hours = len(hourly_values)
    # sample points: hour 0, 1, ..., n_hours-1 (wrap last->first for a smooth cycle)
    x_hours = np.arange(n_hours)
    x_target = np.linspace(0, n_hours, steps_per_day, endpoint=False)
    resampled = np.interp(x_target, x_hours, hourly_values, period=n_hours)
    return resampled.astype(np.float32)


def get_real_weather_series(city_name: str, date_str: str, steps_per_day: int):
    """Convenience wrapper: city name + date -> (outdoor_temp_series, humidity_series, location_info)
    all resampled to `steps_per_day` steps. Raises Exception on any failure."""
    location = geocode_city(city_name)
    weather = fetch_historical_weather(location["latitude"], location["longitude"], date_str)

    temp_series = resample_hourly_to_steps(weather["temperature_c"], steps_per_day)
    humidity_series = resample_hourly_to_steps(
        [h / 100.0 for h in weather["humidity_pct"]], steps_per_day
    )

    label_parts = [location["name"]]
    if location.get("admin1"):
        label_parts.append(location["admin1"])
    if location.get("country"):
        label_parts.append(location["country"])
    location_label = ", ".join(label_parts) + f" — {date_str}"

    return temp_series, humidity_series, location_label, location
