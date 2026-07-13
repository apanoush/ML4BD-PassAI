from .config import Config
import polars as pl
import ast

def preprocess_chatbot_interactions(config: Config, write_csv = True) -> pl.LazyFrame:

    lf = pl.scan_csv(config.paths.data.gogymi_trainer_csv)

    # filter out rows with empty urls
    lf = lf.drop_nulls(subset=pl.col("url"))


    schema = pl.List(
        pl.Struct([
            pl.Field("text", pl.Utf8),
            pl.Field("gymitrainer", pl.Boolean),
            pl.Field("time", pl.Int64),
        ])
    )

    lf = (
        lf
        .with_columns(
            pl.col("content")
            #.str.replace_all("'", '"')
            #.str.replace_all("True", "true")
            #.str.replace_all("False", "false")
            #.str.json_decode(schema)
            .map_elements(lambda x: ast.literal_eval(x), return_dtype=schema)
            .alias("content")
        )
        .filter(pl.col("content").list.len() > 2)
        .explode("content")
        .unnest("content")
    )

    if write_csv:
        lf.collect().write_csv(config.paths.data.gogymi_trainer_preprocessed_csv)

    return lf
