from __future__ import annotations

from collections.abc import Callable
from typing import Any

import polars as pl


def build_canonical_chatbot_line_table(
    turn_df: pl.DataFrame,
    *,
    target_url: str | None = None,
    target_user_id: int | None = None,
) -> pl.DataFrame:
    line_df = turn_df

    if target_url is not None:
        line_df = line_df.filter(pl.col("url") == target_url)
    if target_user_id is not None:
        line_df = line_df.filter(pl.col("user_id") == target_user_id)

    return (
        line_df.with_columns(
            [
                pl.when(pl.col("role") == "assistant")
                .then(pl.lit("chatbot"))
                .otherwise(pl.lit("user"))
                .alias("agent"),
                pl.col("text").alias("line"),
                pl.lit("chatbot_turn").alias("row_source_type"),
                pl.lit("gymitrainer.csv").alias("source_table"),
                pl.concat_str(
                    [
                        pl.col("thread_id"),
                        pl.lit(":"),
                        pl.col("turn_index").cast(pl.String),
                    ]
                ).alias("source_record_id"),
                pl.lit(True).alias("is_native_turn"),
            ]
        )
        .select(
            [
                "user_id",
                "url",
                "thread_id",
                "start_time",
                "turn_time",
                "turn_index",
                "agent",
                "line",
                "row_source_type",
                "source_table",
                "source_record_id",
                "is_native_turn",
            ]
        )
        .sort(["user_id", "url", "thread_id", "turn_index"])
    )


def annotate_line_rows(
    line_df: pl.DataFrame,
    *,
    annotator: Callable[[list[dict[str, Any]], dict[str, Any], dict[str, Any]], list[dict[str, Any]]],
    taxonomy_config: dict[str, Any],
    provider_config: dict[str, Any],
    batch_size: int,
) -> pl.DataFrame:
    rows = line_df.to_dicts()
    annotated_rows: list[dict[str, Any]] = []

    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        batch_annotations = annotator(batch_rows, taxonomy_config, provider_config)

        if len(batch_annotations) != len(batch_rows):
            raise ValueError("Annotation provider returned a different number of rows than requested.")

        for row, annotation in zip(batch_rows, batch_annotations):
            annotated_row = dict(row)
            annotated_row["dialogue_act"] = annotation.get("dialogue_act")
            annotated_row["speech_act"] = annotation.get("speech_act")
            annotated_row["scaffolding_move"] = annotation.get("scaffolding_move")
            annotated_row["annotation_provider"] = provider_config.get("provider_mode")
            annotated_row["annotation_model"] = provider_config.get("model_name")
            annotated_rows.append(annotated_row)

    return pl.DataFrame(annotated_rows)


def build_url_grouped_view(annotated_df: pl.DataFrame, *, target_url: str) -> pl.DataFrame:
    return annotated_df.filter(pl.col("url") == target_url).sort(["user_id", "thread_id", "turn_index"])


def build_user_grouped_view(annotated_df: pl.DataFrame, *, target_user_id: int) -> pl.DataFrame:
    return annotated_df.filter(pl.col("user_id") == target_user_id).sort(["url", "thread_id", "turn_index"])
