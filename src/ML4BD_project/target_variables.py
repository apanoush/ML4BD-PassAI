"""computes the target variables
i.e. the column we want to predict or our clusters to relate to"""

from .config import Config
import polars as pl

def get_average_relative_math_points(config: Config) -> pl.LazyFrame:

    quiz_df = pl.scan_csv(config.paths.data.gogymi_quiz_csv)

    #lf = lf.with_columns(average_point = pl.col("points") / (pl.col("max_points") + 1e-4 ))

    #lf = lf.group_by("user_id").agg(pl.mean("average_point").alias("target"))

    #return lf.fill_null(0).fill_nan(0)
    return (
        quiz_df
            .with_columns(
                pl.when(pl.col("points").is_not_null())
                .then(pl.max_horizontal("max_points", "points"))
                .otherwise(pl.col("max_points"))
                .alias("adjusted_max_points")
            )
            .with_columns(
                pl.when(pl.col("adjusted_max_points") > 0)
                .then(pl.col("points") / pl.col("adjusted_max_points"))
                .otherwise(None)
                .alias("point_relative")
            )
            .group_by("user_id")
            .agg(
                #pl.col("points").mean().alias("average_point_math_absolute"),
                pl.col("point_relative").mean().alias("average_math_point")#.alias("average_point_math_relative"),
            )
            #.sort("user_id")
    )

def get_average_relation_structure_coherance(config: Config) -> pl.LazyFrame:
    essay_df = pl.scan_csv(config.paths.data.gogymi_essay_csv)
    essay_results_per_user = (
        essay_df
        .with_columns(
            (pl.col("structure__coherence") / pl.col("structure__coherence").max())
            .alias("structure_coherence_relative")
        )
        .group_by("user_id")
        .agg(
            #pl.col("structure__coherence").mean().alias("average_structure_coherence_absolute"),
            pl.col("structure_coherence_relative").mean().alias("average_essay_structure_coherence_relative"),
        )
        .sort("user_id")
    )
    return essay_results_per_user
