"""Vendored, trimmed-down subset of PaddleHelix's pahelix package.

Only the pieces GeoGNNModel + the compound featurizer need are included here
(model_zoo.gem_model, networks.{basic_block,compound_encoder,gnn_block},
utils.{compound_tools,compound_constants,basic_utils}). Everything else from
the original pahelix package (datasets, other model zoo entries, etc.) was
intentionally left out to keep this deployment small.

Source: https://github.com/PaddlePaddle/PaddleHelix (Apache-2.0)
"""
