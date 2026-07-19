from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd


EVENT_AUDIT_COLUMNS = ("timestamp", "published_at", "status", "reason")


@dataclass(frozen=True)
class EventSchedule:
    batches: dict[pd.Timestamp, tuple[dict[str, object], ...]]
    audit: dict[pd.Timestamp, tuple[dict[str, object], ...]]


def prepare_event_schedule(
    events: Mapping[object, object] | list[dict[str, object]] | None,
    index: pd.DatetimeIndex,
) -> EventSchedule:
    batches: dict[pd.Timestamp, list[dict[str, object]]] = {}
    audit: dict[pd.Timestamp, list[dict[str, object]]] = {}
    if not events:
        return EventSchedule(batches={}, audit={})

    if isinstance(events, Mapping):
        first = pd.Timestamp(index[0])
        last = pd.Timestamp(index[-1])
        for key, raw_batch in events.items():
            timestamp, timestamp_reason = _mapping_timestamp(key)
            if timestamp_reason is not None:
                audit.setdefault(first, []).append(
                    _event_row(first, None, "rejected", timestamp_reason)
                )
                continue
            assert timestamp is not None
            if timestamp < first:
                audit.setdefault(first, []).append(
                    _event_row(
                        first,
                        None,
                        "rejected",
                        "mapping_timestamp_before_range",
                    )
                )
                continue
            if timestamp > last:
                audit.setdefault(last, []).append(
                    _event_row(
                        last,
                        None,
                        "rejected",
                        "mapping_timestamp_after_range",
                    )
                )
                continue
            if timestamp not in index:
                position = min(int(index.searchsorted(timestamp)), len(index) - 1)
                audit_timestamp = pd.Timestamp(index[position])
                audit.setdefault(audit_timestamp, []).append(
                    _event_row(
                        audit_timestamp,
                        None,
                        "rejected",
                        "mapping_timestamp_not_in_index",
                    )
                )
                continue
            if not isinstance(raw_batch, list):
                audit.setdefault(timestamp, []).append(
                    _event_row(
                        timestamp,
                        None,
                        "rejected",
                        "mapping_batch_not_list",
                    )
                )
                continue
            for event in raw_batch:
                accepted, row = _validate_event(event, timestamp)
                audit.setdefault(timestamp, []).append(row)
                if accepted is not None:
                    batches.setdefault(timestamp, []).append(accepted)
    else:
        first = pd.Timestamp(index[0])
        last = pd.Timestamp(index[-1])
        for event in events:
            published, reason = _event_published_at(event)
            if reason is not None:
                audit.setdefault(first, []).append(_event_row(first, published, "rejected", reason))
                continue
            assert published is not None
            timestamp = max(first, published.ceil("h"))
            if timestamp > last:
                audit.setdefault(last, []).append(
                    _event_row(last, published, "rejected", "published_after_as_of")
                )
                continue
            accepted, row = _validate_event(event, timestamp)
            audit.setdefault(timestamp, []).append(row)
            if accepted is not None:
                batches.setdefault(timestamp, []).append(accepted)

    return EventSchedule(
        batches={key: tuple(value) for key, value in batches.items()},
        audit={key: tuple(value) for key, value in audit.items()},
    )


def _validate_event(
    event: object,
    timestamp: pd.Timestamp,
) -> tuple[dict[str, object] | None, dict[str, object]]:
    published, reason = _event_published_at(event)
    if reason is None and published is not None and published > timestamp:
        reason = "published_after_as_of"
    if reason is not None:
        return None, _event_row(timestamp, published, "rejected", reason)
    assert isinstance(event, dict)
    normalized = dict(event)
    assert published is not None
    normalized["published_at"] = published.isoformat()
    return normalized, _event_row(timestamp, published, "accepted", "")


def _event_published_at(event: object) -> tuple[pd.Timestamp | None, str | None]:
    if not isinstance(event, dict):
        return None, "invalid_event"
    if "published_at" not in event:
        return None, "missing_published_at"
    try:
        published = pd.Timestamp(event["published_at"])
    except (TypeError, ValueError):
        return None, "invalid_published_at"
    if pd.isna(published):
        return None, "invalid_published_at"
    if published.tzinfo is None:
        return published, "naive_published_at"
    return published.tz_convert("UTC"), None


def _mapping_timestamp(value: object) -> tuple[pd.Timestamp | None, str | None]:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None, "invalid_mapping_timestamp"
    if pd.isna(timestamp):
        return None, "invalid_mapping_timestamp"
    if timestamp.tzinfo is None:
        return None, "naive_mapping_timestamp"
    return timestamp.tz_convert("UTC"), None


def _event_row(
    timestamp: pd.Timestamp,
    published: pd.Timestamp | None,
    status: str,
    reason: str,
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "published_at": published if published is not None else pd.NaT,
        "status": status,
        "reason": reason,
    }
