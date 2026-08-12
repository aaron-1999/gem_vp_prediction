#!/usr/bin/python                                                                                                
#-*-coding:utf-8-*- 
#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
gnn network
"""

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
import pgl

from pahelix.networks.basic_block import MLP
from equation import get_equation


class DownstreamModel(nn.Layer):
    """
    Docstring for DownstreamModel,it is an supervised 
    GNN model which predicts the tasks shown in num_tasks and so on.
    """
    def __init__(self, model_config, compound_encoder):
        super(DownstreamModel, self).__init__()
        self.task_type = model_config['task_type']
        self.num_tasks = model_config['num_tasks']

        self.compound_encoder = compound_encoder
        self.norm = nn.LayerNorm(compound_encoder.graph_dim)
        self.equation = get_equation("Wagner25")
        self.trunk = MLP(
                model_config['layer_num'],
                in_size=compound_encoder.graph_dim,
                hidden_size=model_config['hidden_size'],
                out_size=model_config['hidden_size'],
                act=model_config['act'],
                dropout_rate=model_config['dropout_rate'])

        # ---- 5 independent heads ----
        # Each head predicts ONE coefficient. Use 1-layer or multi-layer MLP.
        self.head_layer_num = model_config.get('head_layer_num', 2)
        self.head_hidden_size = model_config.get('head_hidden_size', model_config['hidden_size'])
        self.head_act = model_config.get('head_act', model_config['act'])
        self.head_dropout_rate = model_config.get('head_dropout_rate', model_config['dropout_rate'])

        def _make_head():
            return MLP(
                self.head_layer_num,
                in_size=model_config['hidden_size'],      # trunk output dim
                hidden_size=self.head_hidden_size,
                out_size=1,                               # one coefficient
                act=self.head_act,
                dropout_rate=self.head_dropout_rate
            )

        # 5 separate heads
        self.head_A = _make_head()
        self.head_B = _make_head()
        self.head_C = _make_head()
        self.head_D = _make_head()
        self.head_E = _make_head()

    def forward(self, atom_bond_graphs, bond_angle_graphs, T_batch):
        """
        Define the forward function,set the parameter layer options.compound_encoder 
        creates a graph data holders that attributes and features in the graph.
        Returns:
            pred: the model prediction.
        """
        node_repr, edge_repr, graph_repr = self.compound_encoder(atom_bond_graphs, bond_angle_graphs)
        graph_repr = self.norm(graph_repr)

        h = self.trunk(graph_repr)              # [B, hidden]
        
        A = self.head_A(h)
        B = self.head_B(h)
        C = self.head_C(h)
        D = self.head_D(h)
        E = self.head_E(h)

        # T_batch shape = [B,1]
        if len(T_batch.shape) == 1:
            T_batch = T_batch.unsqueeze(-1)

        pred = self.equation(A, B, C, D, E, T_batch)   # [B,1]

        return pred

