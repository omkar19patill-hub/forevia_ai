"""
Civic & Social Signals Tool
Generates simulated crowd and transit social signals for Mumbai locations.
No X/Twitter API is called.
"""

from clock import now_ist


def get_x_signals(location="Mumbai"):
    """
    Returns simulated crowd sentiment and report counts for a location,
    generated from its name and the time of day.
    """
    current_hour = now_ist().hour
    is_peak = 8 <= current_hour <= 11 or 17 <= current_hour <= 21

    # Dynamic variation based on location name and current hour
    seed = abs(hash(f"{location}_{current_hour}")) % 10
    if is_peak:
        sentiment = "High" if seed > 3 else "Moderate"
        reports = 12 + seed * 3
    else:
        sentiment = "Moderate" if seed > 6 else "Neutral"
        reports = 2 + seed

    return {
        "sentiment": sentiment,
        "recent_reports": reports,
        "status": "Simulated",
        "source": "simulated"
    }


if __name__ == "__main__":
    print(get_x_signals("Andheri"))
