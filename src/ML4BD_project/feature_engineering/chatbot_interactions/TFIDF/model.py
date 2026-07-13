import ast
import os
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from ....config import Config


def create_chatbot_tfidf_features(config: Config) -> None:
    """
    Extract TF-IDF features from student messages in gymitrainer.csv.

    For each session (row), concatenate all student messages (gymitrainer=False)
    into a document. Compute TF-IDF across all documents and output features
    as a CSV with session_id and TF-IDF scores for each term.
    """
    # Load gymitrainer.csv
    file_path = os.path.join(config.paths.data.gogymi_data_dir, "gymitrainer.csv")
    df = pl.read_csv(file_path)

    # Rename empty column to session_id
    df = df.rename({df.columns[0]: "session_id"})

    # Parse content column and extract student messages
    def extract_student_messages(content_str: str) -> str:
        try:
            messages = ast.literal_eval(content_str)
        except (SyntaxError, ValueError):
            # If parsing fails, return empty string
            return ""
        # Filter student messages (gymitrainer=False) and concatenate text
        student_texts = [
            msg["text"]
            for msg in messages
            if isinstance(msg, dict) and msg.get("gymitrainer") is False
        ]
        return " ".join(student_texts)

    # Apply extraction
    df = df.with_columns(
        pl.col("content")
        .map_elements(extract_student_messages, return_dtype=pl.String)
        .alias("student_text")
    )

    # Remove sessions with empty student text
    df = df.filter(pl.col("student_text").str.len_chars() > 0)

    # Prepare documents for TF-IDF
    documents = df["student_text"].to_list()

    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=["german"],  # Assuming German text
        min_df=2,  # ignore terms that appear in less than 2 documents
        max_df=0.95,  # ignore terms that appear in more than 95% of documents
    )

    # Fit and transform
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Get feature names
    feature_names = vectorizer.get_feature_names_out()

    # Convert sparse matrix to dense and create Polars DataFrame
    # We'll create a DataFrame with session_id and each TF-IDF feature as column
    # For memory efficiency, we can keep as sparse but for simplicity we output dense
    tfidf_dense = tfidf_matrix.toarray()

    # Build column dictionary
    data_dict = {"session_id": df["session_id"].to_list()}
    for i, name in enumerate(feature_names):
        data_dict[name] = tfidf_dense[:, i]

    features_df = pl.DataFrame(data_dict)

    # Write to CSV
    output_path = config.paths.results.chatbot_tfidf_features
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    features_df.write_csv(output_path)
