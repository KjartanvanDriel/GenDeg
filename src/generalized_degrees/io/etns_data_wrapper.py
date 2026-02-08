"""
we assume to have a duckdb database with the following tables:
- links
- links_pivot

we create a class that wraps around the database and provides a convenient way to access the data

the class has the following methods:
- __init__
"""

import polars as pl
import torch


class ETNSDataWrapper_parquet:
    def __init__(self, links_pivot_path, links_path):
        self.links_lf = pl.scan_parquet(links_path).select(pl.all())
        self.links_pivot_lf = pl.scan_parquet(links_pivot_path).select(pl.all())

    def get_training_data_ETNs(
        self,
        return_links: bool | str = False,
        date: int | list[int] = None,
        mode="all",
        attributed=False,
        tensorized=True,
        return_node_id=False,
        return_node_date=False,
        return_links_date=False,
    ):
        """
        Get training data from the database, optionally filtered by date.

        Args:
            return_links (bool|str): If True/str, include link data. String specifies link type filter.
            date (int, optional): Filter data for specific date.

        Returns:
            pandas.DataFrame: Node features matrix
            pandas.DataFrame: Link data (if return_links=True)
        """

        if isinstance(date, int):
            date_filter = pl.col("date") == date
        elif isinstance(date, list):
            assert len(date) == 2, "Date range must be a list of length 2"
            date_filter = pl.col("date").is_between(date[0], date[1])
        elif date is None:
            date_filter = pl.lit(True)
        else:
            raise ValueError("Date must be an integer or a list of two integers")


        if tensorized:
            assert not return_node_id, (
                "return_node_id must be False when tensorized is True"
            )

        node_data = self.links_pivot_lf.filter(date_filter)

        # we create a mapping from (firm_id, date) to an index
        # Create mapping from (id_node, date) pairs to sequential indices
        mapping_lf = node_data.select(
            pl.col("id_node"),
            pl.col("date"),
            pl.int_range(0, pl.count()).alias("new_id"),
        )

        if return_links:
            # link_columns = self.links_lf.collect_schema().names()
            link_data = (
                (
                    self.links_lf.filter(date_filter)
                    .join(
                        mapping_lf,
                        left_on=["id_source", "date"],
                        right_on=["id_node", "date"],
                        how="left",
                    )
                    .drop("id_source")
                    .rename({"new_id": "id_source"})
                    .join(
                        mapping_lf,
                        left_on=["id_target", "date"],
                        right_on=["id_node", "date"],
                        how="left",
                    )
                    .drop("id_target")
                    .rename({"new_id": "id_target"})
                    .select(
                        *[
                            "id_source",
                            "id_target",
                            "date",
                            "link_type",
                            "source_attr",
                            "target_attr",
                        ]
                    )
                )
                if date is not None
                else self.links_lf.filter(date_filter)
            )
            if not return_links_date:
                link_data = link_data.drop("date")
            # link_data = link_data.drop("date") if date is not None else link_data

            # check if contains nan
            if link_data.select(pl.all().is_null().any()).collect().to_numpy().any():
                raise ValueError("Link data contains NaN")

        # drop the firm_id and date columns
        if not return_node_id:
            node_data = node_data.select(pl.col("*").exclude(["id_node"]))
        if not return_node_date:
            node_data = node_data.select(pl.col("*").exclude(["date"]))

        # we add a row to the node data with zero values
        # node_data.loc[len(node_data)] = [0] * len(node_data.columns)

        # convert the data to a tensor
        node_data = (
            torch.tensor(
                node_data.collect().to_numpy().astype(float), dtype=torch.float32
            )
            if tensorized
            else node_data
        )
        if mode == "in":
            node_data = node_data[:, : node_data.shape[1] // 2]
        elif mode == "out":
            node_data = node_data[:, node_data.shape[1] // 2 :]

        if return_links:
            link_data = (
                torch.tensor(
                    link_data.collect().to_numpy().astype(float), dtype=torch.float32
                ).t()
                if tensorized
                else link_data
            )
            return node_data, link_data
        return node_data

    def get_firm_ids(self, date: int | list[int] = None):
        if isinstance(date, int):
            return_value = self.links_pivot_lf.filter(pl.col("date") == date)
        elif isinstance(date, list):
            return_value = self.links_pivot_lf.filter(
                pl.col("date").is_between(date[0], date[1])
            )
        else:
            raise ValueError("Date must be an integer or a list of two integers")
        return_value = return_value.select(pl.col("id_node")).collect().to_numpy()
        return return_value
