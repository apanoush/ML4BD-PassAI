import os
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

from ....config import Config
from .preprocessing import build_chatbot_interaction_tables


DEFAULT_GERMAN_MODEL = "distilbert/distilbert-base-german-cased"
ROLE_LABELS = {"student": "USER", "assistant": "CHATBOT"}
TEXT_VARIANTS = {"student_only", "bot_only", "transcript", "summary"}


def build_session_text(session_row: dict[str, Any], text_variant: str) -> str:
    if text_variant == "student_only":
        return session_row["student_text"]
    if text_variant == "bot_only":
        return session_row["bot_text"]
    if text_variant == "transcript":
        return session_row["transcript_text"]
    if text_variant == "summary":
        return (
            f"url: {session_row['url']}\n"
            f"student_messages: {session_row['n_student_messages']}\n"
            f"bot_messages: {session_row['n_bot_messages']}\n"
            f"duration_sec: {session_row['conversation_duration_sec']}\n"
            f"mean_turn_latency_sec: {session_row['mean_turn_latency_sec']}\n"
            f"student_text: {session_row['student_text']}\n"
            f"bot_text: {session_row['bot_text']}"
        )
    raise ValueError(f"Unsupported text_variant '{text_variant}'. Choose from {sorted(TEXT_VARIANTS)}.")


def build_model_input(
    *,
    user_text: str | None = None,
    assistant_text: str | None = None,
    turns: list[dict[str, str]] | None = None,
    sep_token: str = "[SEP]",
) -> str:
    if turns is None:
        turns = []
        if user_text is not None:
            turns.append({"role": "student", "text": user_text})
        if assistant_text is not None:
            turns.append({"role": "assistant", "text": assistant_text})

    segments: list[str] = []
    for turn in turns:
        text = str(turn.get("text", "")).strip()
        if not text:
            continue
        role = ROLE_LABELS.get(turn.get("role", ""), str(turn.get("role", "")).upper())
        segments.append(f"{role}: {text}")

    return f" {sep_token} ".join(segments)


def build_assistant_turn_inputs(
    turn_df: pl.DataFrame,
    *,
    target_url: str | None = None,
    sep_token: str = "[SEP]",
    context_window_turns: int | None = None,
) -> pl.DataFrame:
    if target_url is not None:
        turn_df = turn_df.filter(pl.col("url") == target_url)

    turn_df = turn_df.sort(["thread_id", "turn_index"])
    records: list[dict[str, Any]] = []

    current_thread_id: str | None = None
    context_turns: list[dict[str, str]] = []

    for row in turn_df.iter_rows(named=True):
        thread_id = str(row["thread_id"])
        if thread_id != current_thread_id:
            current_thread_id = thread_id
            context_turns = []

        text = str(row["text"] or "").strip()
        if not text:
            continue

        turn_payload = {"role": row["role"], "text": text}

        if row["role"] == "assistant":
            relevant_turns = context_turns + [turn_payload]
            if context_window_turns is not None and len(relevant_turns) > context_window_turns:
                relevant_turns = relevant_turns[-context_window_turns:]

            records.append(
                {
                    "thread_id": thread_id,
                    "turn_index": int(row["turn_index"]),
                    "url": row["url"],
                    "user_id": row["user_id"],
                    "start_time": row["start_time"],
                    "assistant_text": text,
                    "model_input": build_model_input(turns=relevant_turns, sep_token=sep_token),
                    "n_context_turns": len(relevant_turns),
                }
            )

        context_turns.append(turn_payload)

    return pl.DataFrame(records)


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_hidden = last_hidden_state * mask
    token_sums = masked_hidden.sum(dim=1)
    token_counts = mask.sum(dim=1).clamp(min=1e-9)
    return token_sums / token_counts


def _load_transformer_backbone(
    model_name_or_path: str,
    device: str | None,
) -> tuple[Any, Any, str]:
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = AutoModel.from_pretrained(model_name_or_path)
    except OSError as exc:
        raise RuntimeError(
            f"Could not load transformer model '{model_name_or_path}'. "
            "Ensure the model is cached locally or that network access is available for the first download."
        ) from exc
    model.to(resolved_device)
    model.eval()
    return tokenizer, model, resolved_device


def _transformer_embeddings(
    texts: list[str],
    *,
    tokenizer: Any,
    model: Any,
    batch_size: int,
    max_length: int,
    device: str,
) -> np.ndarray:
    batches: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            outputs = model(**encoded)
            pooled = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            batches.append(pooled.detach().cpu().numpy())

    return np.vstack(batches) if batches else np.zeros((0, 0))


def _fallback_dense_embeddings(texts: list[str], n_components: int, random_state: int) -> np.ndarray:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    sparse_matrix = vectorizer.fit_transform(texts)

    if sparse_matrix.shape[1] <= 1:
        return sparse_matrix.toarray()

    max_components = min(n_components, sparse_matrix.shape[0] - 1, sparse_matrix.shape[1] - 1)
    if max_components < 1:
        return sparse_matrix.toarray()

    reducer = TruncatedSVD(n_components=max_components, random_state=random_state)
    return reducer.fit_transform(sparse_matrix)


def create_chatbot_embedding_features(
    config: Config,
    *,
    session_df: pl.DataFrame | None = None,
    model_name_or_path: str | None = None,
    text_variant: str = "student_only",
    batch_size: int = 8,
    max_length: int = 256,
    fallback_components: int = 64,
    random_state: int = 42,
    output_path: str | None = None,
    device: str | None = None,
) -> pl.DataFrame:
    if text_variant not in TEXT_VARIANTS:
        raise ValueError(f"Unsupported text_variant '{text_variant}'. Choose from {sorted(TEXT_VARIANTS)}.")

    if session_df is None:
        session_df, _ = build_chatbot_interaction_tables(config)
    session_rows = session_df.iter_rows(named=True)
    texts = [build_session_text(row, text_variant) for row in session_rows]

    if model_name_or_path:
        tokenizer, model, resolved_device = _load_transformer_backbone(model_name_or_path, device)
        embeddings = _transformer_embeddings(
            texts=texts,
            tokenizer=tokenizer,
            model=model,
            batch_size=batch_size,
            max_length=max_length,
            device=resolved_device,
        )
    else:
        embeddings = _fallback_dense_embeddings(
            texts=texts,
            n_components=fallback_components,
            random_state=random_state,
        )

    embedding_columns = {
        f"embedding_{index:03d}": embeddings[:, index].tolist()
        for index in range(embeddings.shape[1])
    }

    output_df = pl.DataFrame(
        {
            "thread_id": session_df["thread_id"].to_list(),
            **embedding_columns,
        }
    )

    resolved_output_path = output_path or config.paths.results.chatbot_dense_features
    os.makedirs(os.path.dirname(resolved_output_path), exist_ok=True)
    output_df.write_csv(resolved_output_path)
    return output_df


def create_chatbot_output_embedding_features(
    config: Config,
    *,
    turn_df: pl.DataFrame | None = None,
    target_url: str | None = None,
    model_name_or_path: str = DEFAULT_GERMAN_MODEL,
    batch_size: int = 8,
    max_length: int = 256,
    context_window_turns: int | None = None,
    output_path: str | None = None,
    device: str | None = None,
) -> pl.DataFrame:
    if turn_df is None:
        _, turn_df = build_chatbot_interaction_tables(config)

    tokenizer, model, resolved_device = _load_transformer_backbone(model_name_or_path, device)
    sep_token = tokenizer.sep_token or tokenizer.eos_token or "[SEP]"
    assistant_turn_df = build_assistant_turn_inputs(
        turn_df,
        target_url=target_url,
        sep_token=sep_token,
        context_window_turns=context_window_turns,
    )

    if assistant_turn_df.height == 0:
        output_df = pl.DataFrame({"thread_id": [], "turn_index": []}, schema={"thread_id": pl.String, "turn_index": pl.Int64})
    else:
        embeddings = _transformer_embeddings(
            texts=assistant_turn_df["model_input"].to_list(),
            tokenizer=tokenizer,
            model=model,
            batch_size=batch_size,
            max_length=max_length,
            device=resolved_device,
        )
        embedding_columns = {
            f"embedding_{index:03d}": embeddings[:, index].tolist()
            for index in range(embeddings.shape[1])
        }
        output_df = pl.DataFrame(
            {
                "thread_id": assistant_turn_df["thread_id"].to_list(),
                "turn_index": assistant_turn_df["turn_index"].to_list(),
                **embedding_columns,
            }
        )

    resolved_output_path = output_path or config.paths.results.chatbot_llm_output_embeddings
    os.makedirs(os.path.dirname(resolved_output_path), exist_ok=True)
    output_df.write_csv(resolved_output_path)
    return output_df
