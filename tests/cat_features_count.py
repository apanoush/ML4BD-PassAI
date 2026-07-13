import polars as pl

df = pl.DataFrame({
    "id": [1, 2, 3, 4, 5],
    "category": ["A", "B", "A", "C", "A"]
})

df_count = df.with_columns(
    # Absolute frequency (count)
    pl.col("category").count().over("category").alias("cat_abs_freq"),
    
    # Relative frequency (proportion)
    (pl.col("category").count().over("category") / pl.len()).alias("cat_rel_freq")
)

df = pl.DataFrame({
    "id": [1, 1, 2, 2, 2, 3],
    "category": ["A", "B", "A", "A", "C", "B"]
})

"""
# 1. One-hot encode
df_ohe = df.with_columns(pl.col("category").to_dummies())

# 2. Group by ID and sum the dummy columns
result = df_ohe.group_by("id").agg(
    pl.col(pl.Boolean).sum()  # or pl.all().exclude("id").sum()
)

result_pivot = df.pivot(
    index="id", 
    on="category", 
    values=""
    aggregate_function="len",  # counts occurrences
    sort_columns=True          # ensures consistent column order
)
"""

result_pivot = df.with_columns(pl.lit(1).alias("dummy")).pivot(
    index="id",
    on="category",
    values="dummy",
    aggregate_function="len",  # Sums the 1s → gives counts
    sort_columns=True
).fill_null(0)  #  Crucial: pivot returns null for missing combos

"""
result_pivot_2 = df.pivot(
    index="id",
    on="category",
    aggregate_function="len"
).fill_null(0)
"""


result_groupy_pivot = (
    df
    .group_by(["id", "category"])
    .agg(pl.len().alias("count"))
    .pivot(
        index="id",
        on="category",
        values="count",
        sort_columns=True
    )
)


breakpoint()
