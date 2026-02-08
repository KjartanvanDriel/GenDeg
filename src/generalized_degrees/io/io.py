import torch
import pandas as pd

# from ec_data_dagster.config import source_config
import os
import re


# Constant for the output path, which is relative to the current working directory
OUTPUT_PATH = os.path.join(os.getcwd(), "output")
DATA_PATH = os.path.join(os.getcwd(), "data")


def save_net(net, edge_index, edge_attr, new_index, filename):
    torch.save(
        {
            "net": net,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "new_index": new_index,
        },
        filename,
    )


def load_net(filename):
    file = torch.load(filename)
    net, edge_index, edge_attr, new_index = (
        file["net"],
        file["edge_index"],
        file["edge_attr"],
        file["new_index"],
    )
    return net, edge_index, edge_attr, new_index
