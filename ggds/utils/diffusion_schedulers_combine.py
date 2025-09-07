
import random
import torch
from argparse import ArgumentParser
import torch.nn as nn
import math
import torch.nn.functional as F
import torch.optim as optim
import tsplib95
import numpy as np
from itertools import combinations
import matplotlib
from tqdm import tqdm
import matplotlib.pyplot as plt

matplotlib.use('TkAgg')
from sklearn.neighbors import KDTree
from torch_geometric.data import Data as GraphData


class TSPGraphDataset(torch.utils.data.Dataset):
    def __init__(self, data_file, sparse_factor=-1):
        self.data_file = data_file
        self.sparse_factor = sparse_factor
        self.file_lines = open(data_file).read().splitlines()
        print(f'Loaded "{data_file}" with {len(self.file_lines)} lines')

    def __len__(self):
        return len(self.file_lines)

    def get_example(self, idx):
        line = self.file_lines[idx]

        line = line.strip()


        points = line.split(' output ')[0]
        points = points.split(' ')
        points = np.array([[float(points[i]), float(points[i + 1])] for i in range(0, len(points), 2)])
        tour = line.split(' output ')[1]
        tour = tour.split(' ')
        tour = np.array([int(t) for t in tour])
        tour -= 1

        return points, tour

    def __getitem__(self, idx):
        points, tour = self.get_example(idx)
        if self.sparse_factor <= 0:
            adj_matrix = np.zeros((points.shape[0], points.shape[0]))
            for i in range(tour.shape[0] - 1):
                adj_matrix[tour[i], tour[i + 1]] = 1
            return (
                torch.LongTensor(np.array([idx], dtype=np.int64)),
                torch.from_numpy(points).float(),
                torch.from_numpy(adj_matrix).float(),
                torch.from_numpy(tour).long(),
            )
        else:
            sparse_factor = self.sparse_factor
            kdt = KDTree(points, leaf_size=30, metric='euclidean')
            dis_knn, idx_knn = kdt.query(points, k=sparse_factor, return_distance=True)

            edge_index_0 = torch.arange(points.shape[0]).reshape((-1, 1)).repeat(1, sparse_factor).reshape(-1)
            edge_index_1 = torch.from_numpy(idx_knn.reshape(-1))

            edge_index = torch.stack([edge_index_0, edge_index_1], dim=0)

            tour_edges = np.zeros(points.shape[0], dtype=np.int64)
            tour_edges[tour[:-1]] = tour[1:]
            tour_edges = torch.from_numpy(tour_edges)
            tour_edges = tour_edges.reshape((-1, 1)).repeat(1, sparse_factor).reshape(-1)
            tour_edges = torch.eq(edge_index_1, tour_edges).reshape(-1, 1)
            graph_data = GraphData(x=torch.from_numpy(points).float(),
                                   edge_index=edge_index,
                                   edge_attr=tour_edges)

            point_indicator = np.array([points.shape[0]], dtype=np.int64)
            edge_indicator = np.array([edge_index.shape[1]], dtype=np.int64)
            return (
                torch.LongTensor(np.array([idx], dtype=np.int64)),
                graph_data,
                torch.from_numpy(point_indicator).long(),
                torch.from_numpy(edge_indicator).long(),
                torch.from_numpy(tour).long(),
            )


def sigmoid_numpy(x):

    return 1 / (1 + np.exp(-x))


def load_tsp_file_to_adjacency_matrix(file_path):
    problem = tsplib95.load(file_path)

    num_nodes = len(problem.node_coords)

    adjacency_matrix = np.zeros((num_nodes, num_nodes))


    for u in range(1, num_nodes + 1):
        for v in range(1, num_nodes + 1):
            if u != v:
                distance = problem.get_weight(u, v)
                adjacency_matrix[u - 1, v - 1] = distance
                adjacency_matrix[v - 1, u - 1] = distance

    return adjacency_matrix


def load_tsp_file_to_binary_adjacency_matrix(file_path):
    problem = tsplib95.load(file_path)

    num_nodes = len(problem.node_coords)

    adjacency_matrix = np.zeros((num_nodes, num_nodes), dtype=int)


    for u in range(1, num_nodes + 1):
        for v in range(1, num_nodes + 1):
            if u != v:
                distance = problem.get_weight(u, v)

                if distance != float('inf'):
                    adjacency_matrix[u - 1, v - 1] = 1
                    adjacency_matrix[v - 1, u - 1] = 1

    return adjacency_matrix


class GNNEncoder(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=32, num_layers=12, aggregation="sum", norm="batch",
                 learn_norm=True, track_norm=False, gated=True, node_feature_only=False):
        super(GNNEncoder, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.node_embed = nn.Linear(hidden_dim, hidden_dim)
        self.edge_embed = nn.Linear(hidden_dim, hidden_dim)
        self.num_layers = num_layers

        self.gnn_layers = nn.ModuleList([
            GNNLayer(hidden_dim, aggregation=aggregation, norm=norm, learn_norm=learn_norm, track_norm=track_norm,
                     gated=gated)
            for _ in range(num_layers)
        ])

        if not node_feature_only:

            self.pos_embed = PositionEmbeddingSine(hidden_dim // 2, normalize=True)
            self.edge_pos_embed = ScalarEmbeddingSine(hidden_dim, normalize=False)
        else:

            self.pos_embed = ScalarEmbeddingSine1D(hidden_dim, normalize=False)

    def forward(self, x, graph, edge_index=None, sparse=False):

        x = self.node_embed(self.pos_embed(x))
        e = self.edge_embed(self.edge_pos_embed(graph))


        for gnn_layer in self.gnn_layers:
            x, e = gnn_layer(x, e, graph, mode="residual", edge_index=edge_index, sparse=sparse)


        return x, e


class GNNLayer(nn.Module):
    def __init__(self, hidden_dim, aggregation="sum", norm="batch", learn_norm=True, track_norm=False, gated=True):

        super(GNNLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.aggregation = aggregation
        self.norm = norm
        self.learn_norm = learn_norm
        self.track_norm = track_norm
        self.gated = gated
        assert self.gated, "Use gating with GCN, pass the `--gated` flag"

        self.U = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.V = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.A = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.B = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.C = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.norm_h = {
            "layer": nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
            "batch": nn.BatchNorm1d(hidden_dim, affine=learn_norm, track_running_stats=track_norm)
        }.get(self.norm, None)

        self.norm_e = {
            "layer": nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
            "batch": nn.BatchNorm1d(hidden_dim, affine=learn_norm, track_running_stats=track_norm)
        }.get(self.norm, None)


    def forward(self, h, e, graph, mode="residual", edge_index=None, sparse=False):
        if not sparse:
            batch_size, num_nodes, hidden_dim = h.shape
        else:
            batch_size = None
            num_nodes, hidden_dim = h.shape
        h_in = h
        e_in = e


        Uh = self.U(h)

        if not sparse:

            Vh = self.V(h).unsqueeze(1).expand(-1, num_nodes, -1, -1)
        else:

            Vh = self.V(h[edge_index[1]])


        Ah = self.A(h)
        Bh = self.B(h)
        Ce = self.C(e)


        if not sparse:
            e = Ah.unsqueeze(1) + Bh.unsqueeze(2) + Ce  #
        else:
            e = Ah[edge_index[1]] + Bh[edge_index[0]] + Ce

        gates = torch.sigmoid(e)


        h = Uh + self.aggregate(Vh, graph, gates, edge_index=edge_index, sparse=sparse)

        if not sparse:
            h = self.norm_h(
                h.view(batch_size * num_nodes, hidden_dim)
            ).view(batch_size, num_nodes, hidden_dim) if self.norm_h else h
        else:
            h = self.norm_h(h) if self.norm_h else h

        if not sparse:
            e = self.norm_e(
                e.view(batch_size * num_nodes * num_nodes, hidden_dim)
            ).view(batch_size, num_nodes, num_nodes, hidden_dim) if self.norm_e else e
        else:
            e = self.norm_e(e) if self.norm_e else e


        h = F.relu(h)
        e = F.relu(e)


        if mode == "residual":
            h = h_in + h
            e = e_in + e

        return h, e

    def aggregate(self, Vh, graph, gates, mode=None, edge_index=None, sparse=False):
        Vh = gates * Vh
        if (mode or self.aggregation) == "mean":
            return torch.sum(Vh, dim=2) / (torch.sum(graph, dim=2).unsqueeze(-1).type_as(Vh))
        elif (mode or self.aggregation) == "max":
            return torch.max(Vh, dim=2)[0]
        else:
            return torch.sum(Vh, dim=2)


class PositionEmbeddingSine(nn.Module):

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        y_embed = x[:, :, 0]
        x_embed = x[:, :, 1]
        if self.normalize:
            y_embed = y_embed * self.scale
            x_embed = x_embed * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2.0 * (torch.div(dim_t, 2, rounding_mode='trunc')) / self.num_pos_feats)

        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x), dim=2).contiguous()
        return pos


class ScalarEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        x_embed = x
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode='trunc') / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return pos_x


class ScalarEmbeddingSine1D(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        x_embed = x
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode='trunc') / self.num_pos_feats)

        pos_x = x_embed[:, None] / dim_t
        pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
        return pos_x


class FeatureExtraction(nn.Module):
    def __init__(self, num_samples=32):
        super(FeatureExtraction, self).__init__()
        self.num_samples = num_samples
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=1024, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=1024, out_channels=128, kernel_size=3)
        self.conv3 = nn.Conv1d(in_channels=128, out_channels=32, kernel_size=3)

    def forward(self, num_citys, edge_features):

        node_pair_avg = torch.mean(edge_features, dim=-1)

        flat_features = node_pair_avg.view(1, num_citys * num_citys)

        features = flat_features.unsqueeze(1)

        extracted_features = self.conv1(features)
        extracted_features = F.relu(extracted_features)

        extracted_features = self.conv2(extracted_features)
        extracted_features = F.relu(extracted_features)

        extracted_features = self.conv3(extracted_features)
        extracted_features = F.sigmoid(extracted_features)


        extracted_features = extracted_features.view(1, -1)
        indices = torch.randperm(extracted_features.size(1))[:self.num_samples]
        extracted_features = extracted_features[:, indices]

        extracted_features = extracted_features.view(1, self.num_samples)

        return extracted_features


class GNN_NoiseLevelGenerator(nn.Module):

    def __init__(self):
        super(GNN_NoiseLevelGenerator, self).__init__()

    def forward(self, features):


        features = torch.mean(features)
        features = torch.sigmoid(features)

        return features


class NoiseInjector:

    def __init__(self, total_time_steps, lambda_decay=0.065, epsilon=1e-3):

        self.total_time_steps = total_time_steps
        self.lambda_decay = lambda_decay
        self.epsilon = epsilon


    def inject_noise(self, graph_noise, time_noise):

        graph_noise_tensor = torch.tensor(graph_noise, dtype=torch.float32) if isinstance(graph_noise, (
            int, float, np.ndarray)) else graph_noise

        time_noise_tensor = torch.tensor(time_noise, dtype=torch.float32) if not isinstance(time_noise,
                                                                                            torch.Tensor) else time_noise
        total_noise_tensor = graph_noise_tensor * 0.1 + time_noise_tensor * 0.9


        total_noise = total_noise_tensor.numpy()

        return total_noise


class DenseMonotone(nn.Module):

    def __init__(self, in_features, out_features, bias=True):
        super(DenseMonotone, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        weight = torch.abs(self.linear.weight)
        bias = self.linear.bias if self.linear.bias is not None else None
        output = F.linear(x, weight, bias)
        return output


class NoiseSchedule_NNet(nn.Module):

    def __init__(self, n_features=1024, nonlinear=True):
        super(NoiseSchedule_NNet, self).__init__()
        # self.config = config
        self.n_features = n_features
        self.nonlinear = nonlinear

        init_bias = 0.1
        init_scale = 0.9

        self.l1 = DenseMonotone(1, 1)
        self.l1.linear.weight.data.fill_(1.0)
        self.l1.linear.bias.data.fill_(init_bias * 4)

        if self.nonlinear:
            self.l2 = DenseMonotone(1, n_features)
            self.l3 = DenseMonotone(n_features, 1, bias=False)

    def forward(self, t):
        # 处理输入
        if isinstance(t, (int, float)):
            t = torch.tensor([t], dtype=torch.float32).unsqueeze(1)
        elif isinstance(t, np.ndarray):
            t = torch.tensor(t, dtype=torch.float32).unsqueeze(1)
        elif t.dim() == 0:
            t = t.unsqueeze(0).unsqueeze(1)
        elif t.dim() == 1:
            t = t.unsqueeze(1)

        t = (t - t.min()) / (t.max() - t.min())
        h = self.l1(t)

        if self.nonlinear:
            _h = self.l2(t)
            _h = 2 * (torch.sigmoid(_h) - 0.5)
            _h = self.l3(_h) / self.n_features
            h += _h

        time_weight = torch.log(1 + t)

        h = h * time_weight
        scale_factor = 1 / (1 + torch.exp(-(t / (t.max() - t.min())) * 100))
        h = h * scale_factor


        epsilon = 1e-5
        h = torch.clamp(h, min=epsilon)
        h = h.flip(dims=[0])
        return h.squeeze(-1)

class GaussianDiffusion_combine(object):

    def __init__(self, T, schedule, file_path=None):

        self.T = T
        self.file_path = file_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        if schedule == 'linear':
            b0 = 1e-4
            bT = 2e-2
            self.beta = np.linspace(b0, bT, T)
        elif schedule == 'cosine':
            self.alphabar = self.__cos_noise(np.arange(0, T + 1, 1)) / self.__cos_noise(
                0)
            self.beta = np.clip(1 - (self.alphabar[1:] / self.alphabar[:-1]), None, 0.999)
        elif schedule == 'nn':
            self.alphabar = self.__nn_noise(np.arange(0, T + 1, 1))
            self.beta = np.clip(1 - (self.alphabar[1:] / self.alphabar[:-1]), None, 0.999, dtype=np.float64)
        elif schedule == 'cos_combine':
            self.alphabar = self.__cos_combine(np.arange(0, T + 1, 1), file_path)
            alphabar_gcm = np.insert(self.alphabar, 0, 1)
            self.beta = np.clip(1 - (self.alphabar[1:] / alphabar_gcm[:-2]), None, 0.999, dtype=np.float64)

        elif schedule == 'nn_combine':
            self.alphabar = self.__nn_combine(np.arange(0, T + 1, 1), file_path)
            alphabar_gnm = np.insert(self.alphabar, 0, 1)
            self.beta = np.clip(1 - (self.alphabar[1:] / alphabar_gnm[:-2]), None, 0.999, dtype=np.float64)


        self.betabar = np.cumprod(self.beta)
        self.alpha = np.concatenate((np.array([1.0]), 1 - self.beta))
        self.alphabar = np.cumprod(self.alpha)

    def __cos_noise(self, t):
        offset = 0.008
        return np.cos(math.pi * 0.5 * (t / self.T + offset) / (1 + offset)) ** 2

    def __nn_noise(self, t):
        nn_noise = NoiseSchedule_NNet()
        t_tensor = torch.tensor(t, dtype=torch.float32)
        _nn_noise = nn_noise(t_tensor).detach().numpy()
        return _nn_noise

    def gnn_noise(self, file_path):
        tsp_graph = TSPGraphDataset(file_path)

        num_examples = len(tsp_graph)

        all_points = []
        all_adj_matrices = []

        gnn_encod = GNNEncoder().to(self.device)
        feature_model = FeatureExtraction().to(self.device)
        noise_gen = GNN_NoiseLevelGenerator().to(self.device)


        for idx in range(num_examples):
            _, points, adj_matrix, _ = tsp_graph.__getitem__(idx)

            points = points.numpy() if isinstance(points, torch.Tensor) else points
            adj_matrix = adj_matrix.numpy() if isinstance(adj_matrix, torch.Tensor) else adj_matrix

            all_points.append(points)
            all_adj_matrices.append(adj_matrix)

        all_points_array = np.array(all_points)
        all_adj_matrices_array = np.array(all_adj_matrices)

        total_samples = all_points_array.shape[0]

        sample_indices = random.sample(range(total_samples), 10)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        total_gnn_noise = []

        for i in sample_indices:

            points1 = all_points_array[i]
            points1 = torch.from_numpy(points1).unsqueeze(0).to(device)
            adj1 = all_adj_matrices_array[i]
            adj1 = torch.from_numpy(adj1).unsqueeze(0).to(device)

            _, e = gnn_encod(points1, adj1)

            num_city = points1.shape[1]

            features = feature_model.forward(num_city, e)
            features = torch.sigmoid(torch.mean(features))

            noise_level_gnn = noise_gen(features)

            print(f"Noise level for sample {i + 1}:", noise_level_gnn)

            noise_level_gnn = noise_level_gnn.cpu()
            total_gnn_noise.append(noise_level_gnn)

        average_gnn_noise = torch.mean(torch.stack(total_gnn_noise))
        average_gnn_noise = average_gnn_noise.unsqueeze(0)
        average_gnn_noise = average_gnn_noise.detach().numpy()
        return average_gnn_noise

    def __cos_combine(self, t, file_path):
        if file_path is None:
            raise ValueError("file_path must be provided for cos_combine")

        total_time_steps = len(t)
        noise_injector = NoiseInjector(total_time_steps)
        noise_level_gnn = self.gnn_noise(file_path)
        offset = 0.008
        cos_alphabar = np.cos(math.pi * 0.5 * (t / self.T + offset) / (1 + offset)) ** 2
        combine_noise = noise_injector.inject_noise(noise_level_gnn, cos_alphabar)
        return combine_noise

    def __nn_combine(self, t, file_path):
        if file_path is None:
            raise ValueError("file_path must be provided for nn_combine")
        total_time_steps = len(t)
        noise_injector = NoiseInjector(total_time_steps)
        noise_level_gnn = self.gnn_noise(file_path)
        nn_noise = NoiseSchedule_NNet()
        t_tensor = torch.tensor(t, dtype=torch.float32)
        _nn_noise = nn_noise(t_tensor).detach().numpy()
        combine_noise = noise_injector.inject_noise(noise_level_gnn, _nn_noise)
        return combine_noise

    def sample(self, x0, t):
        noise_dims = (x0.shape[0],) + tuple((1 for _ in x0.shape[1:]))
        atbar = torch.from_numpy(self.alphabar[t]).view(noise_dims).to(x0.device)
        assert len(atbar.shape) == len(x0.shape), 'Shape mismatch'

        epsilon = torch.randn_like(x0)
        xt = torch.sqrt(atbar) * x0 + torch.sqrt(1.0 - atbar) * epsilon
        return xt, epsilon, atbar


class CategoricalDiffusion_combine(object):

    def __init__(self, T, schedule, file_path=None):
        # Diffusion steps
        self.T = T
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Noise schedule
        if schedule == 'linear':
            b0 = 1e-4
            bT = 2e-2
            self.beta = np.linspace(b0, bT, T)
        elif schedule == 'cosine':
            self.alphabar = self.__cos_noise(np.arange(0, T + 1, 1)) / self.__cos_noise(
                0)  # Generate an extra alpha for bT
            self.beta = np.clip(1 - (self.alphabar[1:] / self.alphabar[:-1]), None, 0.999)
        elif schedule == 'nn':
            self.alphabar = self.__nn_noise(np.arange(0, T + 1, 1))  # / self.__nn_noise(0)
            self.beta = np.clip(1 - (self.alphabar[1:] / self.alphabar[:-1]), None, 0.999, dtype=np.float64)
        elif schedule == 'cos_combine':
            self.alphabar = self.__cos_combine(np.arange(0, T + 1, 1), file_path)
            alphabar_ccm = np.insert(self.alphabar, 0, 1)
            self.beta = np.clip(1 - (self.alphabar[1:] / alphabar_ccm[:-2]), None, 0.999, dtype=np.float64)
        elif schedule == 'nn_combine':
            self.alphabar = self.__nn_combine(np.arange(0, T + 1, 1), file_path)
            alphabar_cnm = np.insert(self.alphabar, 0, 1)
            self.beta = np.clip(1 - (self.alphabar[1:] / alphabar_cnm[:-2]), None, 0.999, dtype=np.float64)

        beta = self.beta.reshape((-1, 1, 1))
        eye = np.eye(2).reshape((1, 2, 2))
        ones = np.ones((2, 2)).reshape((1, 2, 2))

        self.Qs = (1 - beta) * eye + (beta / 2) * ones

        Q_bar = [np.eye(2)]
        for Q in self.Qs:
            Q_bar.append(Q_bar[-1] @ Q)
        self.Q_bar = np.stack(Q_bar, axis=0)

    def __cos_noise(self, t):
        offset = 0.008
        return np.cos(math.pi * 0.5 * (t / self.T + offset) / (1 + offset)) ** 2

    def __nn_noise(self, t):
        nn_noise = NoiseSchedule_NNet()
        t_tensor = torch.tensor(t, dtype=torch.float32)
        _nn_noise = nn_noise(t_tensor).detach().numpy()
        return _nn_noise

    def gnn_noise(self, file_path):
        tsp_graph = TSPGraphDataset(file_path)

        num_examples = len(tsp_graph)

        all_points = []
        all_adj_matrices = []

        gnn_encod = GNNEncoder().to(self.device)
        feature_model = FeatureExtraction().to(self.device)
        noise_gen = GNN_NoiseLevelGenerator().to(self.device)


        for idx in range(num_examples):
            _, points, adj_matrix, _ = tsp_graph.__getitem__(idx)

            points = points.numpy() if isinstance(points, torch.Tensor) else points
            adj_matrix = adj_matrix.numpy() if isinstance(adj_matrix, torch.Tensor) else adj_matrix

            all_points.append(points)
            all_adj_matrices.append(adj_matrix)

        all_points_array = np.array(all_points)
        all_adj_matrices_array = np.array(all_adj_matrices)


        total_samples = all_points_array.shape[0]

        sample_indices = random.sample(range(total_samples), 60)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        total_gnn_noise = []

        for i in sample_indices:

            points1 = all_points_array[i]
            points1 = torch.from_numpy(points1).unsqueeze(0).to(device)
            adj1 = all_adj_matrices_array[i]
            adj1 = torch.from_numpy(adj1).unsqueeze(0).to(device)

            _, e = gnn_encod(points1, adj1)

            num_city = points1.shape[1]


            features = feature_model.forward(num_city, e)
            features = torch.sigmoid(torch.mean(features))

            noise_level_gnn = noise_gen(features)

            print(f"Noise level for sample {i + 1}:", noise_level_gnn)

            noise_level_gnn = noise_level_gnn.cpu()

            total_gnn_noise.append(noise_level_gnn)

        scaled_noise = self.min_max_scale([n.item() for n in total_gnn_noise])
        total_gnn_noise = [torch.tensor(x) for x in scaled_noise]
        average_gnn_noise = torch.mean(torch.stack(total_gnn_noise))
        average_gnn_noise = average_gnn_noise.unsqueeze(0)
        average_gnn_noise = average_gnn_noise.detach().numpy()
        return average_gnn_noise
    def min_max_scale(self,noise):
        min_val = np.min(noise)
        max_val = np.max(noise)
        return (noise - min_val) / (max_val - min_val)
    def __cos_combine(self, t, file_path):
        if file_path is None:
            raise ValueError("file_path must be provided for cos_combine")

        total_time_steps = len(t)
        noise_injector = NoiseInjector(total_time_steps)
        noise_level_gnn = self.gnn_noise(file_path)
        offset = 0.008
        cos_alphabar = np.cos(math.pi * 0.5 * (t / self.T + offset) / (1 + offset)) ** 2
        combine_noise = noise_injector.inject_noise(noise_level_gnn, cos_alphabar)
        return combine_noise

    def __nn_combine(self, t, file_path):
        if file_path is None:
            raise ValueError("file_path must be provided for nn_combine")
        total_time_steps = len(t)
        noise_injector = NoiseInjector(total_time_steps)
        noise_level_gnn = self.gnn_noise(file_path)
        nn_noise = NoiseSchedule_NNet()
        t_tensor = torch.tensor(t, dtype=torch.float32)
        _nn_noise = nn_noise(t_tensor).detach().numpy()
        combine_noise = noise_injector.inject_noise(noise_level_gnn, _nn_noise)
        return combine_noise

    def sample(self, x0_onehot, t):
        # Select noise scales
        Q_bar = torch.from_numpy(self.Q_bar[t]).float().to(x0_onehot.device)
        xt = torch.matmul(x0_onehot, Q_bar.reshape((Q_bar.shape[0], 1, 2, 2)))
        return torch.bernoulli(xt[..., 1].clamp(0, 1)),Q_bar


class InferenceSchedule(object):
    def __init__(self, inference_schedule="linear", T=1000, inference_T=1000):
        self.inference_schedule = inference_schedule
        self.T = T
        self.inference_T = inference_T

    def __call__(self, i):
        assert 0 <= i < self.inference_T

        if self.inference_schedule == "linear":
            t1 = self.T - int((float(i) / self.inference_T) * self.T)
            t1 = np.clip(t1, 1, self.T)

            t2 = self.T - int((float(i + 1) / self.inference_T) * self.T)
            t2 = np.clip(t2, 0, self.T - 1)
            return t1, t2
        elif self.inference_schedule == "cosine":
            t1 = self.T - int(
                np.sin((float(i) / self.inference_T) * np.pi / 2) * self.T)
            t1 = np.clip(t1, 1, self.T)

            t2 = self.T - int(
                np.sin((float(i + 1) / self.inference_T) * np.pi / 2) * self.T)
            t2 = np.clip(t2, 0, self.T - 1)
            return t1, t2
        elif self.inference_schedule == "nn":

            t1 = self.T - int((float(i) / self.inference_T) * self.T)
            t1 = np.clip(t1, 1, self.T)

            t2 = self.T - int((float(i + 1) / self.inference_T) * self.T)
            t2 = np.clip(t2, 0, self.T - 1)
            return t1, t2
        else:
            raise ValueError("Unknown inference schedule: {}".format(self.inference_schedule))
