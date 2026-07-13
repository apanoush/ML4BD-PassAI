import ast
import os
from typing import Any

import polars as pl

from ....config import Config


def load_chatbot_raw(config: Config) -> pl.DataFrame:
    file_path = os.path.join(config.paths.data.gogymi_data_dir, "gymitrainer.csv")
    df = pl.read_csv(file_path)
    return df.rename({df.columns[0]: "thread_id"})


def load_chatbot_feedback(config: Config) -> pl.DataFrame:
    file_path = os.path.join(config.paths.data.gogymi_data_dir, "gymitrainer_feedback.csv")
    df = pl.read_csv(file_path)
    return df.rename({df.columns[0]: "feedback_row_id"})


def parse_content(content: str) -> tuple[list[dict[str, Any]], str]:
    try:
        raw_messages = ast.literal_eval(content)
    except (SyntaxError, ValueError):
        return [], "parse_error"

    if not isinstance(raw_messages, list):
        return [], "not_list"

    parsed_messages: list[dict[str, Any]] = []
    saw_non_dict = False

    for raw_message in raw_messages:
        if not isinstance(raw_message, dict):
            saw_non_dict = True
            continue

        text = raw_message.get("text", "")
        if text is None:
            text = ""

        role = "assistant" if raw_message.get("gymitrainer") is True else "student"
        turn_time = raw_message.get("time")

        parsed_messages.append(
            {
                "role": role,
                "text": str(text),
                "turn_time": int(turn_time) if turn_time is not None else None,
            }
        )

    if saw_non_dict:
        return parsed_messages, "partial"

    return parsed_messages, "ok"


def _join_text(messages: list[str]) -> str:
    return " ".join(message.strip() for message in messages if message and message.strip())


def build_chatbot_interaction_tables(config: Config) -> tuple[pl.DataFrame, pl.DataFrame]:
    raw_df = load_chatbot_raw(config)

    session_records: list[dict[str, Any]] = []
    turn_records: list[dict[str, Any]] = []

    for row in raw_df.iter_rows(named=True):
        thread_id = str(row["thread_id"])
        parsed_messages, parse_status = parse_content(row["content"])

        student_messages = [message["text"] for message in parsed_messages if message["role"] == "student"]
        assistant_messages = [message["text"] for message in parsed_messages if message["role"] == "assistant"]
        transcript_lines = [f"{message['role']}: {message['text']}" for message in parsed_messages]

        turn_times = [message["turn_time"] for message in parsed_messages if message["turn_time"] is not None]
        turn_latencies = [
            later - earlier
            for earlier, later in zip(turn_times, turn_times[1:])
            if later is not None and earlier is not None and later >= earlier
        ]

        student_text = _join_text(student_messages)
        assistant_text = _join_text(assistant_messages)
        transcript_text = "\n".join(transcript_lines)
        first_student_message = next((message for message in student_messages if message.strip()), None)
        last_student_message = next((message for message in reversed(student_messages) if message.strip()), None)

        conversation_duration_sec = 0
        if len(turn_times) >= 2:
            conversation_duration_sec = max(turn_times) - min(turn_times)

        mean_turn_latency_sec = float(sum(turn_latencies) / len(turn_latencies)) if turn_latencies else 0.0

        session_records.append(
            {
                "thread_id": thread_id,
                "user_id": row["user_id"],
                "url": row["url"],
                "start_time": row["startTime"],
                "parse_status": parse_status,
                "n_messages": len(parsed_messages),
                "n_student_messages": len(student_messages),
                "n_bot_messages": len(assistant_messages),
                "student_text": student_text,
                "bot_text": assistant_text,
                "transcript_text": transcript_text,
                "student_char_count": len(student_text),
                "bot_char_count": len(assistant_text),
                "conversation_duration_sec": conversation_duration_sec,
                "mean_turn_latency_sec": mean_turn_latency_sec,
                "first_student_message": first_student_message,
                "last_student_message": last_student_message,
            }
        )

        for turn_index, message in enumerate(parsed_messages):
            turn_records.append(
                {
                    "thread_id": thread_id,
                    "turn_index": turn_index,
                    "role": message["role"],
                    "text": message["text"],
                    "turn_time": message["turn_time"],
                    "parse_status": parse_status,
                    "user_id": row["user_id"],
                    "url": row["url"],
                    "start_time": row["startTime"],
                }
            )

    session_df = pl.DataFrame(session_records)
    turn_df = pl.DataFrame(turn_records)

    if turn_df.height > 0:
        turn_df = turn_df.sort(["thread_id", "turn_index"])

    return session_df, turn_df


def build_feedback_label_table(config: Config, session_df: pl.DataFrame | None = None) -> pl.DataFrame:
    if session_df is None:
        session_df, _ = build_chatbot_interaction_tables(config)

    feedback_df = load_chatbot_feedback(config)
    valid_thread_ids = set(session_df["thread_id"].to_list())

    label_records: list[dict[str, Any]] = []

    for row in feedback_df.iter_rows(named=True):
        thread_id = row.get("thread_id")
        normalized_thread_id = str(thread_id) if thread_id is not None else None
        is_join_valid = normalized_thread_id in valid_thread_ids if normalized_thread_id is not None else False
        label_records.append(
            {
                "feedback_row_id": row["feedback_row_id"],
                "thread_id": normalized_thread_id,
                "feedback_score": row.get("score"),
                "feedback_comment": row.get("comment"),
                "label_source": "gymitrainer_feedback.csv",
                "is_feedback_join_valid": is_join_valid,
            }
        )

    return pl.DataFrame(label_records)


def build_session_feedback_targets(label_df: pl.DataFrame) -> pl.DataFrame:
    grouped_rows: dict[str, dict[str, Any]] = {}

    for row in label_df.iter_rows(named=True):
        if not row["is_feedback_join_valid"] or row["thread_id"] is None:
            continue

        thread_id = row["thread_id"]
        entry = grouped_rows.setdefault(
            thread_id,
            {
                "thread_id": thread_id,
                "scores": [],
                "comments": [],
            },
        )

        if row["feedback_score"] is not None:
            entry["scores"].append(float(row["feedback_score"]))

        comment = row["feedback_comment"]
        if comment is not None and str(comment).strip():
            entry["comments"].append(str(comment).strip())

    session_targets: list[dict[str, Any]] = []
    for entry in grouped_rows.values():
        unique_scores = sorted(set(entry["scores"]))
        unique_comments = list(dict.fromkeys(entry["comments"]))
        resolved_score = unique_scores[0] if len(unique_scores) == 1 else None

        session_targets.append(
            {
                "thread_id": entry["thread_id"],
                "feedback_label_count": len(entry["scores"]),
                "feedback_comment_count": len(unique_comments),
                "n_unique_scores": len(unique_scores),
                "has_conflicting_scores": len(unique_scores) > 1,
                "resolved_feedback_score": resolved_score,
                "resolved_feedback_comment": " || ".join(unique_comments) if unique_comments else None,
                "is_usable_for_prediction": resolved_score is not None,
            }
        )

    return pl.DataFrame(session_targets).sort("thread_id")


def write_chatbot_interaction_artifacts(config: Config) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    session_df, turn_df = build_chatbot_interaction_tables(config)
    label_df = build_feedback_label_table(config, session_df=session_df)
    session_target_df = build_session_feedback_targets(label_df)

    return session_df, turn_df, label_df, session_target_df
