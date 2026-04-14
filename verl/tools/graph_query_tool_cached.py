# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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

import logging
import os
import threading
from typing import Any, Optional
from uuid import uuid4

import torch
from datasets import load_dataset

# from TAGLAS import get_dataset

from verl.utils.rollout_trace import rollout_trace_op

from .base_tool import BaseTool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

from TAGLAS import get_dataset
        
        
class GraphQueryToolCached(BaseTool):
    """A tool for querying k-hop neighbor information from graph datasets with dataset caching.

    This tool caches datasets in memory to avoid reloading them on each query, which significantly
    improves performance during training.

    - `get_openai_tool_schema`: return the tool schema in OpenAI format.
    - `create`: create a tool instance for a trajectory.
    - `execute`: execute the tool to query neighbor information.
    - `calc_reward`: calculate the reward respect to tool state.
    - `release`: release the tool instance.
    """

    # Class-level cache for datasets to avoid reloading during training
    _dataset_cache: dict = {}
    _train_test_edge_cache: dict = {}
    _cache_lock = None
    
    # Data source categories
    node_sources = ["arxiv", "cora", "pubmed", "wikics", "products"]
    link_sources = ["fb15k237", "wn18rr", "ml1m"]

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        """
        Initialize the tool with dataset caching support.

        Config options:
            - parent_dir: Root directory for datasets (default: hardcoded path)
            - train_dir: Root directory for train/test edge datasets (default: hardcoded path)
            - preload_data_sources: List of dataset names to preload (optional)
            - enable_cache: Whether to enable dataset caching (default: True)

        _tool_schema = OpenAIFunctionToolSchema.model_validate({
            "type": "function",
            "function": {
                "name": "query_neighbor_information",
                "description": "A tool for querying k-hop neighbor information from graph datasets",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "node_index": {
                            "type": "integer",
                            "description": "The index of the node to query",
                        },
                        "dataset_name": {
                            "type": "string",
                            "description": "The dataset name (e.g., 'arxiv')",
                        },
                        "k": {
                            "type": "integer",
                            "description": "The number of hops to query",
                        },
                    },
                    "required": ["node_index", "dataset_name", "k"],
                },
            }
        })
        """
        super().__init__(config, tool_schema)
        self._instance_dict = {}
        
        # Get parent_dir from config or use default
        self.parent_dir = config.get(
            "parent_dir",
            "datasets/taglas"
        )
        
        # Get train_dir from config or use default
        self.train_dir = config.get(
            "train_dir",
            "datasets/GRASP"
        )
        
        # Enable/disable caching (default: True)
        self.enable_cache = config.get("enable_cache", True)
        
        # Initialize lock for thread-safe caching (lazy initialization)
        if GraphQueryToolCached._cache_lock is None:
            GraphQueryToolCached._cache_lock = threading.Lock()
        
        # Preload datasets if specified in config
        preload_data_sources = config.get("preload_data_sources", [])
        if preload_data_sources and self.enable_cache:
            logger.info(f"Preloading datasets: {preload_data_sources}")
            for dataset_name in preload_data_sources:
                self._get_or_load_dataset(dataset_name)
            logger.info(f"Preloaded {len(preload_data_sources)} dataset(s)")

    def _get_or_load_dataset(self, dataset_name: str):
        """Get dataset from cache or load it if not cached.
        
        Args:
            dataset_name: The dataset name (e.g., 'arxiv').
            
        Returns:
            The dataset object.
        """
        if not self.enable_cache:
            # If caching is disabled, always load fresh
            return get_dataset(dataset_name, root=self.parent_dir)
        
        # Check cache first (use tuple as key to match user's code)
        cache_key = (dataset_name, self.parent_dir)
        
        if cache_key in GraphQueryToolCached._dataset_cache:
            logger.debug(f"Using cached dataset for {dataset_name}")
            return GraphQueryToolCached._dataset_cache[cache_key]
        
        # Load dataset and cache it (thread-safe)
        if GraphQueryToolCached._cache_lock is None:
            GraphQueryToolCached._cache_lock = threading.Lock()
        
        with GraphQueryToolCached._cache_lock:
            # Double-check after acquiring lock (another thread might have loaded it)
            if cache_key in GraphQueryToolCached._dataset_cache:
                return GraphQueryToolCached._dataset_cache[cache_key]
            
            logger.info(f"Loading dataset {dataset_name} from {self.parent_dir} (this may take a while...)")
            dataset = get_dataset(dataset_name, root=self.parent_dir)
            GraphQueryToolCached._dataset_cache[cache_key] = dataset
            logger.info(f"Cached dataset {dataset_name}")
            return dataset
    
    def _get_or_load_train_test_edges(self, dataset_name: str):
        """Get train/test edges from cache or load them if not cached.
        
        Args:
            dataset_name: The dataset name (e.g., 'fb15k237').
            
        Returns:
            A set of normalized edges (tuples of (min, max)).
        """
        if not self.enable_cache:
            # If caching is disabled, always load fresh
            return self._load_train_test_edges(dataset_name)
        
        # Check cache first
        edge_cache_key = (dataset_name, self.train_dir)
        
        if edge_cache_key in GraphQueryToolCached._train_test_edge_cache:
            logger.debug(f"Using cached train/test edges for {dataset_name}")
            return GraphQueryToolCached._train_test_edge_cache[edge_cache_key]
        
        # Load edges and cache them (thread-safe)
        if GraphQueryToolCached._cache_lock is None:
            GraphQueryToolCached._cache_lock = threading.Lock()
        
        with GraphQueryToolCached._cache_lock:
            # Double-check after acquiring lock
            if edge_cache_key in GraphQueryToolCached._train_test_edge_cache:
                return GraphQueryToolCached._train_test_edge_cache[edge_cache_key]
            
            logger.info(f"Loading train/test edges for {dataset_name} (this may take a while...)")
            train_test_edge_set = self._load_train_test_edges(dataset_name)
            GraphQueryToolCached._train_test_edge_cache[edge_cache_key] = train_test_edge_set
            logger.info(f"Cached train/test edges for {dataset_name}")
            return train_test_edge_set
    
    def _load_train_test_edges(self, dataset_name: str):
        """Load train/test edges from parquet files and normalize them.
        
        Args:
            dataset_name: The dataset name.
            
        Returns:
            A set of normalized edges (tuples of (min, max)).
        """
        train_test_dataset = load_dataset(
            "parquet",
            data_files={
                'train': f"{self.train_dir}/{dataset_name}_train.parquet",
                'test': f"{self.train_dir}/{dataset_name}_test.parquet"
            }
        )
        train_edges = train_test_dataset["train"]["edge_index"]
        test_edges = train_test_dataset["test"]["edge_index"]
        
        # Convert edges to set for fast lookup, normalize edges as (min, max) format
        train_test_edge_set = set()
        for edges in [train_edges, test_edges]:
            for edge in edges:
                n1, n2 = int(edge[0]), int(edge[1])
                train_test_edge_set.add((n1, n2))

        return train_test_edge_set

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(
        self, instance_id: Optional[str] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        """Create a tool instance.

        Args:
            instance_id: The instance id of the tool.

        Returns:
            The instance id of the tool.
            tool_creation_response: The response of the tool when creating the instance.
        """
        if instance_id is None:
            instance_id = str(uuid4())
        self._instance_dict[instance_id] = {
            "neighbor_information": "",
        }
        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Execute the tool to query neighbor information.

        Args:
            instance_id: The instance id of the tool.
            parameters: The parameters containing node_index, dataset_name, and k.

        Returns:
            tool_response: The ToolResponse object containing the neighbor information.
            tool_reward_score: The step reward score of the tool.
            tool_metrics: The metrics of the tool.
        """
        node_index = parameters.get("node_index")
        dataset_name = parameters.get("dataset_name", "")
        k = parameters.get("k", 1)

        # Normalize dataset_name to lowercase
        dataset_name = dataset_name.lower()
        
        all_sources = GraphQueryToolCached.node_sources + GraphQueryToolCached.link_sources
        if dataset_name not in all_sources:
            return ToolResponse(text=f"Error: dataset_name {dataset_name} is not supported."), 0.0, {}

        # Validate parameters
        if node_index is None:
            return ToolResponse(text="Error: node_index is required"), 0.0, {}
        if not isinstance(node_index, int):
            try:
                node_index = int(node_index)
            except (ValueError, TypeError):
                return ToolResponse(text="Error: node_index must be an integer"), 0.0, {}
        if not isinstance(k, int) or k < 1:
            try:
                k = int(k)
                if k < 1:
                    k = 1
            except (ValueError, TypeError):
                k = 1

        logger.info(f"Query {k}-hop neighbor information for node {node_index}")

        # Query neighbor information (uses cached dataset)
        neighbor_information = self._query_neighbor_information(node_index, dataset_name, k)
        
        # Store the result
        self._instance_dict[instance_id]["neighbor_information"] = neighbor_information

        return ToolResponse(text=neighbor_information), 0.0, {}

    def _query_neighbor_information(self, node_index: int, dataset_name: str, k: int) -> str:
        """Query k-hop neighbor information for a given node.

        This method uses cached datasets to avoid reloading on each query.
        Supports both node-based sources (arxiv, cora, etc.) and link-based sources (fb15k237, etc.).

        Args:
            node_index: The index of the node to query.
            dataset_name: The dataset name (e.g., 'arxiv').
            k: The number of hops to query.

        Returns:
            A string containing the neighbor information.
        """
        print(f"  [Tool Exec] Query {k}-hop neighbor information for node {node_index} from {dataset_name}")

        # Normalize dataset_name to lowercase
        dataset_name = dataset_name.lower()
        
        all_sources = GraphQueryToolCached.node_sources + GraphQueryToolCached.link_sources
        if dataset_name not in all_sources:
            error_msg = f"Error: dataset_name {dataset_name} is not supported."
            return error_msg

        # Use cached dataset (or load if not cached)
        dataset = self._get_or_load_dataset(dataset_name)
        data = dataset.data

        # Handle node-based sources
        if dataset_name in GraphQueryToolCached.node_sources:
            if dataset_name in ["arxiv"]:
                k = min(k, 1)

            row, col = data.edge_index
            current_nodes = torch.tensor([node_index], dtype=row.dtype, device=row.device)

            visited = torch.zeros(data.num_nodes, dtype=torch.bool, device=row.device)
            visited[node_index] = True

            neighbor_information = ""
            hop_index = 1
            for hop in range(k):
                out_mask = torch.isin(row, current_nodes)
                in_mask = torch.isin(col, current_nodes)
                next_neighbors = torch.cat([col[out_mask], row[in_mask]]).unique()

                # Mark new neighbors as visited and filter them
                new_neighbors_mask = ~visited[next_neighbors]
                next_neighbors = next_neighbors[new_neighbors_mask]

                if next_neighbors.numel() == 0:
                    break

                visited[next_neighbors] = True

                valid_neighbors = next_neighbors[next_neighbors != node_index]

                # Directly output the neighbors' information instead of storing them all
                neighbor_information += f"\n{hop_index}-hop neighbor information:\n"
                for idx in valid_neighbors:
                    idx_int = int(idx.item())
                    node_info = data.x[data.node_map[idx_int]]
                    neighbor_information += f"Node index {idx_int}: {node_info}\n"

                hop_index += 1
                current_nodes = next_neighbors.unique()

            return neighbor_information

        # Handle link-based sources
        elif dataset_name in GraphQueryToolCached.link_sources:
            # Get or load train/test edges
            train_test_edge_set = self._get_or_load_train_test_edges(dataset_name)

            row, col = data.edge_index
            current_nodes = torch.tensor([node_index], dtype=row.dtype, device=row.device)

            visited = torch.zeros(data.num_nodes, dtype=torch.bool, device=row.device)
            visited[node_index] = True

            neighbor_information = ""
            hop_index = 1
            for hop in range(k):
                out_mask = torch.isin(row, current_nodes)
                in_mask = torch.isin(col, current_nodes)

                # Get indices of out-edges and in-edges
                out_edge_indices = torch.where(out_mask)[0]
                in_edge_indices = torch.where(in_mask)[0]

                # Get next-hop neighbors
                next_neighbors = torch.cat([col[out_mask], row[in_mask]]).unique()

                # Mark new neighbors and filter
                new_neighbors_mask = ~visited[next_neighbors]
                next_neighbors = next_neighbors[new_neighbors_mask]

                if next_neighbors.numel() == 0:
                    break

                visited[next_neighbors] = True

                # Only process newly discovered neighbors (neighbors of current hop)
                valid_neighbors = next_neighbors[next_neighbors != node_index]

                if valid_neighbors.numel() == 0:
                    hop_index += 1
                    current_nodes = next_neighbors.unique()
                    continue

                # Convert valid neighbors to set for fast lookup
                valid_neighbors_set = set(valid_neighbors.cpu().tolist())

                # Output neighbor information
                neighbor_information += f"\n{hop_index}-hop neighbor information:\n"

                # Merge out-edge and in-edge indices for unified processing
                all_edge_indices = torch.cat([out_edge_indices, in_edge_indices]).unique()

                # Use set to record processed edges (normalized), avoid duplicates
                processed_edges = set()
                # Record outputted nodes, limit to max 10 nodes
                outputted_nodes = set()
                max_nodes = 10

                # Unified processing of all edges (out-edges and in-edges)
                for edge_idx in all_edge_indices:
                    source = int(row[edge_idx].item())
                    target = int(col[edge_idx].item())

                    # Normalize edge as (min, max) format, so [1,2] and [2,1] are treated as same edge
                    normalized_edge = (min(source, target), max(source, target))

                    # If this edge has been processed, skip
                    if normalized_edge in processed_edges:
                        continue

                    # Check if both nodes of the edge are valid neighbors (at least one is)
                    if source not in valid_neighbors_set and target not in valid_neighbors_set:
                        continue

                    # Limit to max 10 nodes
                    if len(outputted_nodes) >= max_nodes:
                        break

                    # Determine which node to output (prioritize new neighbors)
                    node_to_output = None
                    if source in valid_neighbors_set and source not in outputted_nodes:
                        node_to_output = source
                    elif target in valid_neighbors_set and target not in outputted_nodes:
                        node_to_output = target

                    # If no new node to output, skip
                    if node_to_output is None:
                        continue

                    processed_edges.add(normalized_edge)
                    outputted_nodes.add(node_to_output)

                    # Check if edge is in train/test set (using normalized edge)
                    is_in_cache = (source, target) in train_test_edge_set or (target, source) in train_test_edge_set

                    relation = data.edge_attr[data.edge_map[edge_idx]]

                    # If in cache, mask relation information
                    if is_in_cache:
                        relation_str = "missing"
                    else:
                        relation_str = str(relation)

                    # Get node information
                    source_info = data.x[data.node_map[source]].replace("Entity in the knowledge graph. ", "").replace("English word and its description. ", "")
                    target_info = data.x[data.node_map[target]].replace("Entity in the knowledge graph. ", "").replace("English word and its description. ", "")

                    neighbor_information += f"Source node {source}: {source_info}\nTarget node {target}: {target_info}\n{relation_str}\n"

                hop_index += 1
                current_nodes = next_neighbors.unique()
            
            return neighbor_information

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        """Calculate the reward of the tool.

        Args:
            instance_id: The instance id of the tool.

        Returns:
            The reward of the tool (default: 0.0 for query tools).
        """
        return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        """Release the tool instance.

        Args:
            instance_id: The instance id of the tool.
        """
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]

    @classmethod
    def clear_cache(cls):
        """Clear the dataset cache and train/test edge cache. Useful for testing or memory management."""
        if cls._cache_lock is None:
            cls._cache_lock = threading.Lock()
        with cls._cache_lock:
            cls._dataset_cache.clear()
            cls._train_test_edge_cache.clear()
            logger.info("Dataset cache and train/test edge cache cleared")

    @classmethod
    def get_cache_size(cls) -> int:
        """Get the number of datasets currently cached.
        
        Returns:
            The number of cached datasets.
        """
        return len(cls._dataset_cache)
    
    @classmethod
    def get_edge_cache_size(cls) -> int:
        """Get the number of train/test edge sets currently cached.
        
        Returns:
            The number of cached edge sets.
        """
        return len(cls._train_test_edge_cache)