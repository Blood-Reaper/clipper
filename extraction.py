"""Resolve explicit CLI options, common English requests and config defaults."""
import re

QUALITY = ("480p", "720p", "1080p", "1440p", "2160p", "best")


def seconds(value):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(m(?:in(?:ute)?s?)?|s(?:ec(?:ond)?s?)?)?", str(value).lower())
    if not match:
        raise ValueError("Use a duration like 45s, 120 or 5m")
    return round(float(match[1]) * (60 if (match[2] or "").startswith("m") else 1))


def resolve(args, config):
    text = args.request.lower()
    short = bool(re.search(r"\b(shorts?|reels?)\b", text))
    span = re.search(r"\b(\d+(?:\.\d+)?)\s*(minutes?|mins?|m|seconds?|secs?|s)?\s*(?:[-–—]|to)\s*(\d+(?:\.\d+)?)\s*(minutes?|mins?|m|seconds?|secs?|s)\b", text)
    count = re.search(r"\b(\d+)\s+(?:(?:vertical|horizontal|landscape|funny|best|short|long|viral)\s+)*(?:shorts?|reels?|clips?|highlights?)\b", text.replace(span[0], "") if span else text)
    low, high = config.get("min_clip_seconds", 15), config.get("max_clip_seconds", 60)
    if span:
        low, high = seconds(span[1] + (span[2] or span[4])), seconds(span[3] + span[4])
    elif re.search(r"\blong[- ]form\b", text):
        low, high = 120, 300
    if args.min_duration is not None:
        low = args.min_duration
    if args.max_duration is not None:
        high = args.max_duration
    n = args.clips if args.clips is not None else int(count[1]) if count else config.get("max_clips", 5)
    if n < 1 or low < 1 or high < low:
        raise ValueError("Count and durations must be positive and minimum cannot exceed maximum")
    quality = re.search(r"\b(\d{3,4}p|4k|best quality)\b", text)
    q = args.quality or (quality[1] if quality else config.get("quality", "1080p"))
    q = {"4k": "2160p", "best quality": "best"}.get(q, q)
    if q not in QUALITY:
        raise ValueError("Choose quality from " + ", ".join(QUALITY))
    mode = config.get("vertical_mode", "auto")
    if re.search(r"\b(landscape|horizontal|16:9)\b", text):
        mode = "off"
    elif short or re.search(r"\b(vertical|9:16)\b", text):
        mode = "blur"
    elif high > 60:
        mode = "off"
    return n, low, high, args.vertical or mode, q
