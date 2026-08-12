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
downstream featurizer
"""

import numpy as np
import pgl
from rdkit.Chem import AllChem
import copy

from pahelix.utils.compound_tools import mol_to_geognn_graph_data_MMFF3d


class DownstreamTransformFn(object):
    """Gen features for downstream model"""
    def __init__(self, is_inference=False, cache_by_smiles=True):
        self.is_inference = is_inference
        self.cache_by_smiles = cache_by_smiles
        self._graph_cache = {}

    def _build_graph(self, smiles: str):
        mol = AllChem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # heavy part: 3D + MMFF + graph featurization
        data = mol_to_geognn_graph_data_MMFF3d(mol)
        return data

    def __call__(self, raw_data):
        """
        Gen features according to raw data and return a single graph data.
        Args:
            raw_data: It contains smiles and label,we convert smiles 
            to mol by rdkit,then convert mol to graph data.
        Returns:
            data: It contains reshape label and smiles.
        """
        smiles = raw_data['smiles']
        T = raw_data['temperature']
        T = float(T)

        #print(smiles)

        # ---- cache: same SMILES compute MMFF3d only once ----
        if self.cache_by_smiles and smiles in self._graph_cache:
            data = copy.deepcopy(self._graph_cache[smiles])
        else:
            data = self._build_graph(smiles)
            if data is None:
                return None
            if self.cache_by_smiles:
                self._graph_cache[smiles] = copy.deepcopy(data)

        # ---- per-row fields (temperature/label can differ) ----
        if not self.is_inference:
            try:
                y = float(raw_data['label'])
            except Exception:
                return None
            data['label'] = np.array([y], dtype='float32')  # shape [1]

        data['smiles'] = smiles
        data['temperature'] = np.array([T], dtype='float32')
        return data



class DownstreamCollateFn(object):
    """CollateFn for downstream model"""
    def __init__(self, 
            atom_names, 
            bond_names, 
            bond_float_names,
            bond_angle_float_names,
            task_type,
            is_inference=False):
        self.atom_names = atom_names
        self.bond_names = bond_names
        self.bond_float_names = bond_float_names
        self.bond_angle_float_names = bond_angle_float_names
        self.task_type = task_type
        self.is_inference = is_inference

    def _flat_shapes(self, d):
        """TODO: reshape due to pgl limitations on the shape"""
        for name in d:
            d[name] = d[name].reshape([-1])
    
    def __call__(self, data_list):
        """
        Collate features about a sublist of graph data and return join_graph, 
        masked_node_indice and masked_node_labels.
        Args:
            data_list : the graph data in gen_features.for data in data_list,
            create node features and edge features according to pgl graph,and then 
            use graph wrapper to feed join graph, then the label can be arrayed to batch label.
        Returns:
            The batch data contains finetune label and valid,which are 
            collected from batch_label and batch_valid.  
        """
        atom_bond_graph_list = []
        bond_angle_graph_list = []
        temp_list = []
        label_list = []
        for data in data_list:
            ab_g = pgl.Graph(
                    num_nodes=len(data[self.atom_names[0]]),
                    edges=data['edges'],
                    node_feat={name: data[name].reshape([-1, 1]) for name in self.atom_names},
                    edge_feat={name: data[name].reshape([-1, 1]) for name in self.bond_names + self.bond_float_names})
            ba_g = pgl.Graph(
                    num_nodes=len(data['edges']),
                    edges=data['BondAngleGraph_edges'],
                    node_feat={},
                    edge_feat={name: data[name].reshape([-1, 1]) for name in self.bond_angle_float_names})
            atom_bond_graph_list.append(ab_g)
            bond_angle_graph_list.append(ba_g)

            if 'temperature' not in data:
                raise KeyError(f"Missing 'temperature' in data keys: {list(data.keys())}")
            temp_list.append(data['temperature'])

            if not self.is_inference:
                label_list.append(data['label'])

        atom_bond_graph = pgl.Graph.batch(atom_bond_graph_list)
        bond_angle_graph = pgl.Graph.batch(bond_angle_graph_list)
        # TODO: reshape due to pgl limitations on the shape
        self._flat_shapes(atom_bond_graph.node_feat)
        self._flat_shapes(atom_bond_graph.edge_feat)
        self._flat_shapes(bond_angle_graph.node_feat)
        self._flat_shapes(bond_angle_graph.edge_feat)

        T_batch = np.stack(temp_list, axis=0).astype('float32')

        if not self.is_inference:
            if self.task_type == 'class':
                labels = np.array(label_list)
                # label: -1 -> 0, 1 -> 1
                labels = ((labels + 1.0) / 2)
                valids = (labels != 0.5)
                return [atom_bond_graph, bond_angle_graph, valids, labels, T_batch]
            else:
                labels = np.array(label_list, 'float32')
                return atom_bond_graph, bond_angle_graph, labels, T_batch
        else:
            return atom_bond_graph, bond_angle_graph, T_batch

