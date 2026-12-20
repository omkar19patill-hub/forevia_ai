from datetime import datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def now_ist() -> datetime:
    """Current Mumbai time, whatever timezone the server clock is in (Render runs in UTC)."""
    return datetime.now(IST)
