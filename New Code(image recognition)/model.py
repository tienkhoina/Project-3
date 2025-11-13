import os
import json
import time
import re
import torch
import torch.nn as nn
from copy import deepcopy

def adapter_to_str(adapter):
    import re
    rep = repr(adapter)
    rep = re.sub(r'(?<!nn\.)\b(Sequential|Flatten|Linear|Unflatten|Conv2d)\b', r'nn.\1', rep)
    return rep


class Model:
    """
    Đại diện cho 1 module (hoặc model con) trong CoDeepNEAT.
    Dùng để ghép thành blueprint trong bài toán NAS cho nhận diện hình ảnh.
    """

    def __init__(self, ID: str, model_type: str, layer_list: list[nn.Module]):
        """
        Constructor:
        - ID: định danh duy nhất (ví dụ 'M1', 'M2', ...)
        - model_type: kiểu module ('conv_block', 'res_block', ...)
        - layer_list: danh sách các lớp (nn.Module) cấu thành model
        """
        self.ID = ID
        self.type = model_type
        self.layers = nn.Sequential(*layer_list)
        # keep original list (useful for genetic ops)
        self.layer_list = list(layer_list)

        # Các thuộc tính liên quan đến đánh giá
        self.fitness_acc = []      # danh sách độ chính xác thu được từ các blueprint
        self.fitness_params = None # số tham số (sẽ tính 1 lần)
        
        # Tính toán ngay số lượng tham số khi khởi tạo
        self.fitness_params = self.count_parameters()

    # ======================
    # ⚙️ Các phương thức logic
    # ======================

    def count_parameters(self):
        """Đếm số lượng tham số huấn luyện được."""
        return sum(p.numel() for p in self.layers.parameters() if p.requires_grad)

    def add_accuracy(self, acc: float):
        """Thêm một giá trị độ chính xác từ blueprint đã sử dụng module này."""
        self.fitness_acc.append(acc)

    def get_mean_accuracy(self):
        """Trả về độ chính xác trung bình từ các blueprint."""
        return sum(self.fitness_acc) / len(self.fitness_acc) if self.fitness_acc else 0.0

    def get_fitness_summary(self):
        """Tổng hợp fitness hiện tại (accuracy trung bình, params)."""
        return {
            "ID": self.ID,
            "Type": self.type,
            "MeanAccuracy": self.get_mean_accuracy(),
            "Parameters": self.fitness_params,
            "NumEvaluations": len(self.fitness_acc)
        }
        
    def to_code(self):
        # Sinh code sạch cho từng lớp (không lấy các thuộc tính runtime như training)
        parts = []
        for layer in self.layer_list:
            if isinstance(layer, nn.Conv2d):
                parts.append(
                    f"nn.Conv2d({layer.in_channels}, {layer.out_channels}, kernel_size={repr(layer.kernel_size)}, "
                    f"stride={repr(layer.stride)}, padding={repr(layer.padding)}, dilation={repr(layer.dilation)}, "
                    f"groups={layer.groups}, bias={layer.bias is not None})"
                )
            elif isinstance(layer, nn.Linear):
                parts.append(f"nn.Linear({layer.in_features}, {layer.out_features}, bias={layer.bias is not None})")
            elif isinstance(layer, nn.BatchNorm2d):
                parts.append(
                    f"nn.BatchNorm2d({layer.num_features}, eps={layer.eps}, momentum={layer.momentum}, "
                    f"affine={layer.affine}, track_running_stats={layer.track_running_stats})"
                )
            elif isinstance(layer, nn.MaxPool2d):
                parts.append(
                    f"nn.MaxPool2d(kernel_size={repr(layer.kernel_size)}, stride={repr(layer.stride)}, "
                    f"padding={repr(layer.padding)}, dilation={repr(getattr(layer,'dilation',1))}, ceil_mode={getattr(layer,'ceil_mode', False)})"
                )
            elif isinstance(layer, nn.AvgPool2d):
                parts.append(
                    f"nn.AvgPool2d(kernel_size={repr(layer.kernel_size)}, stride={repr(layer.stride)}, padding={repr(layer.padding)})"
                )
            elif isinstance(layer, nn.Flatten):
                parts.append(f"nn.Flatten(start_dim={getattr(layer,'start_dim',1)}, end_dim={getattr(layer,'end_dim',-1)})")
            elif isinstance(layer, nn.Dropout):
                parts.append(f"nn.Dropout(p={layer.p}, inplace={getattr(layer,'inplace', False)})")
            elif isinstance(layer, (nn.ReLU, nn.ReLU6)):
                parts.append(f"nn.{layer.__class__.__name__}(inplace={getattr(layer,'inplace', False)})")
            elif isinstance(layer, nn.LeakyReLU):
                parts.append(f"nn.LeakyReLU(negative_slope={getattr(layer,'negative_slope',0.01)}, inplace={getattr(layer,'inplace', False)})")
            elif isinstance(layer, (nn.Sigmoid, nn.Tanh, nn.Identity)):
                parts.append(f"nn.{layer.__class__.__name__}()")
            else:
                # Fallback: sanitize repr by prefixing nn. and strip runtime-only attrs
                rep = repr(layer)
                rep = re.sub(r'^([A-Za-z_][A-Za-z0-9_]*)\(', r'nn.\1(', rep)
                rep = rep.replace('training=True, ', '').replace('training=False, ', '')
                parts.append(rep)

        return "nn.Sequential(" + ", ".join(parts) + ")"

    # ======================
    # 💾 Lưu trữ & xuất JSON
    # ======================

    def to_json(self):
        """
        Lưu kiến trúc model (chỉ class name và config các lớp) vào thư mục 'models'.
        Không lưu state_dict / weights để file JSON nhẹ hơn.
        """
        def layer_config(layer):
            cfg = {}
            if isinstance(layer, nn.Conv2d):
                cfg = {
                    "in_channels": layer.in_channels,
                    "out_channels": layer.out_channels,
                    "kernel_size": layer.kernel_size,
                    "stride": layer.stride,
                    "padding": layer.padding,
                    "dilation": layer.dilation,
                    "groups": layer.groups,
                    "bias": layer.bias is not None
                }
            elif isinstance(layer, nn.Linear):
                cfg = {
                    "in_features": layer.in_features,
                    "out_features": layer.out_features,
                    "bias": layer.bias is not None
                }
            elif isinstance(layer, nn.BatchNorm2d):
                cfg = {
                    "num_features": layer.num_features,
                    "eps": layer.eps,
                    "momentum": layer.momentum,
                    "affine": layer.affine,
                    "track_running_stats": layer.track_running_stats
                }
            elif isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d)):
                cfg = {
                    "kernel_size": layer.kernel_size,
                    "stride": layer.stride,
                    "padding": layer.padding,
                    "dilation": getattr(layer, "dilation", None),
                    "ceil_mode": getattr(layer, "ceil_mode", False)
                }
            elif isinstance(layer, (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.Sigmoid, nn.Tanh)):
                cfg = {"inplace": getattr(layer, "inplace", False)}
            elif isinstance(layer, nn.Dropout):
                cfg = {"p": layer.p, "inplace": getattr(layer, "inplace", False)}
            elif isinstance(layer, nn.Flatten):
                cfg = {"start_dim": getattr(layer, "start_dim", 1), "end_dim": getattr(layer, "end_dim", -1)}
            else:
                for k, v in vars(layer).items():
                    if isinstance(v, (int, float, str, bool, tuple, list)):
                        cfg[k] = v
            return cfg

        base_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir = os.path.join(base_dir, "models")
        os.makedirs(save_dir, exist_ok=True)

        file_path = os.path.join(save_dir, f"{self.ID}.json")

        layers_info = []
        for layer in self.layers:
            layers_info.append({
                "class": layer.__class__.__name__,
                "config": layer_config(layer)
                # state_dict intentionally omitted
            })

        data = {
            "ID": self.ID,
            "type": self.type,
            "layers": layers_info,
            "fitness_acc": list(self.fitness_acc),
            "fitness_summary": self.get_fitness_summary()
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Model saved to: {file_path}")

    @classmethod
    def from_json(cls, path_or_id: str, base_dir: str | None = None):
        """
        Khởi tạo Model từ file JSON đã lưu trong thư mục 'models' hoặc từ đường dẫn đầy đủ.
        - path_or_id: nếu là ID (ví dụ 'M1') sẽ tìm file models/M1.json cạnh file này.
                      nếu là đường dẫn tới file .json sẽ mở trực tiếp.
        - base_dir: tuỳ chọn để ghi đè thư mục gốc (mặc định là thư mục hiện tại file này).
        Trả về instance của Model.
        """
        def _ensure_tuple(v):
            if isinstance(v, list):
                # convert single-length [n] -> n, else tuple
                return tuple(v) if len(v) != 1 else v[0]
            return v

        def create_layer(entry: dict):
            cls_name = entry.get("class")
            cfg = entry.get("config", {}) or {}

            # normalize some cfg values
            if "kernel_size" in cfg:
                cfg["kernel_size"] = _ensure_tuple(cfg["kernel_size"])
            if "stride" in cfg:
                cfg["stride"] = _ensure_tuple(cfg["stride"])
            if "padding" in cfg:
                cfg["padding"] = _ensure_tuple(cfg["padding"])
            if "dilation" in cfg:
                cfg["dilation"] = _ensure_tuple(cfg["dilation"])

            mapping = {
                "Conv2d": lambda c: nn.Conv2d(c["in_channels"], c["out_channels"],
                                              kernel_size=c.get("kernel_size", 1),
                                              stride=c.get("stride", 1),
                                              padding=c.get("padding", 0),
                                              dilation=c.get("dilation", 1),
                                              groups=c.get("groups", 1),
                                              bias=c.get("bias", True)),
                "Linear": lambda c: nn.Linear(c["in_features"], c["out_features"], bias=c.get("bias", True)),
                "BatchNorm2d": lambda c: nn.BatchNorm2d(c["num_features"],
                                                       eps=c.get("eps", 1e-5),
                                                       momentum=c.get("momentum", 0.1),
                                                       affine=c.get("affine", True),
                                                       track_running_stats=c.get("track_running_stats", True)),
                "MaxPool2d": lambda c: nn.MaxPool2d(c.get("kernel_size", 2),
                                                    stride=c.get("stride", None),
                                                    padding=c.get("padding", 0),
                                                    dilation=c.get("dilation", 1),
                                                    ceil_mode=c.get("ceil_mode", False)),
                "AvgPool2d": lambda c: nn.AvgPool2d(c.get("kernel_size", 2),
                                                    stride=c.get("stride", None),
                                                    padding=c.get("padding", 0)),
                "ReLU": lambda c: nn.ReLU(inplace=c.get("inplace", False)),
                "ReLU6": lambda c: nn.ReLU6(inplace=c.get("inplace", False)),
                "LeakyReLU": lambda c: nn.LeakyReLU(negative_slope=c.get("negative_slope", 0.01),
                                                    inplace=c.get("inplace", False)),
                "Sigmoid": lambda c: nn.Sigmoid(),
                "Tanh": lambda c: nn.Tanh(),
                "Dropout": lambda c: nn.Dropout(p=c.get("p", 0.5), inplace=c.get("inplace", False)),
                "Flatten": lambda c: nn.Flatten(start_dim=c.get("start_dim", 1), end_dim=c.get("end_dim", -1)),
                "Identity": lambda c: nn.Identity()
            }

            if cls_name in mapping:
                return mapping[cls_name](cfg)
            else:
                # fallback: try to get attribute from torch.nn
                nn_cls = getattr(nn, cls_name, None)
                if nn_cls is not None:
                    try:
                        return nn_cls(**cfg)
                    except Exception:
                        # can't construct with cfg -> return Identity and warn
                        print(f"Warning: couldn't construct {cls_name} with config {cfg}, using Identity.")
                        return nn.Identity()
                print(f"Warning: unknown layer class '{cls_name}', using Identity placeholder.")
                return nn.Identity()

        # resolve file path
        if not os.path.isabs(path_or_id):
            # try as ID in models folder
            root = base_dir if base_dir is not None else os.path.dirname(os.path.abspath(__file__))
            candidate = os.path.join(root, "models", f"{path_or_id}.json")
            if os.path.exists(candidate):
                file_path = candidate
            elif os.path.exists(path_or_id):
                file_path = path_or_id
            else:
                raise FileNotFoundError(f"Cannot find JSON for '{path_or_id}' (checked {candidate} and path).")
        else:
            file_path = path_or_id
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ID = data.get("ID", os.path.splitext(os.path.basename(file_path))[0])
        model_type = data.get("type", "unknown")
        layers_info = data.get("layers", [])

        layer_modules = [create_layer(li) for li in layers_info]

        model = cls(ID=ID, model_type=model_type, layer_list=layer_modules)

        # restore fitness_acc if present
        if "fitness_acc" in data:
            try:
                model.fitness_acc = list(data.get("fitness_acc", []))
            except Exception:
                model.fitness_acc = []
        # recompute params
        model.fitness_params = model.count_parameters()

        return model

    def exists(self) -> bool:
        """
        Kiểm tra xem model hiện tại đã tồn tại trong thư mục 'models' hay chưa.
        So sánh bằng cấu trúc (class + config) theo cùng 1 chuẩn như khi lưu JSON.
        Nếu tìm thấy 1 file trùng -> gán self.ID và trả về True.
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, "models")
        if not os.path.exists(models_dir):
            return False

        # same layer_config as to_json -> ensure comparable format
        def layer_config(layer):
            cfg = {}
            if isinstance(layer, nn.Conv2d):
                cfg = {
                    "in_channels": layer.in_channels,
                    "out_channels": layer.out_channels,
                    "kernel_size": layer.kernel_size,
                    "stride": layer.stride,
                    "padding": layer.padding,
                    "dilation": layer.dilation,
                    "groups": layer.groups,
                    "bias": layer.bias is not None
                }
            elif isinstance(layer, nn.Linear):
                cfg = {
                    "in_features": layer.in_features,
                    "out_features": layer.out_features,
                    "bias": layer.bias is not None
                }
            elif isinstance(layer, nn.BatchNorm2d):
                cfg = {
                    "num_features": layer.num_features,
                    "eps": layer.eps,
                    "momentum": layer.momentum,
                    "affine": layer.affine,
                    "track_running_stats": layer.track_running_stats
                }
            elif isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d)):
                cfg = {
                    "kernel_size": layer.kernel_size,
                    "stride": layer.stride,
                    "padding": layer.padding,
                    "dilation": getattr(layer, "dilation", None),
                    "ceil_mode": getattr(layer, "ceil_mode", False)
                }
            elif isinstance(layer, (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.Sigmoid, nn.Tanh)):
                cfg = {"inplace": getattr(layer, "inplace", False)}
            elif isinstance(layer, nn.Dropout):
                cfg = {"p": layer.p, "inplace": getattr(layer, "inplace", False)}
            elif isinstance(layer, nn.Flatten):
                cfg = {"start_dim": getattr(layer, "start_dim", 1), "end_dim": getattr(layer, "end_dim", -1)}
            else:
                for k, v in vars(layer).items():
                    if isinstance(v, (int, float, str, bool, tuple, list)):
                        cfg[k] = v
            return cfg

        # normalize values so Python types match JSON-serialized ones
        def normalize(obj):
            if isinstance(obj, dict):
                return {k: normalize(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [normalize(v) for v in obj]
            # torch.Size etc.
            try:
                import torch
                if isinstance(obj, torch.Size):
                    return list(obj)
            except Exception:
                pass
            return obj

        def extract_structure(layers: nn.Sequential):
            structure = []
            for layer in layers:
                info = {"class": layer.__class__.__name__}
                info["config"] = normalize(layer_config(layer))
                structure.append(info)
            return structure

        current_structure = extract_structure(self.layers)

        # iterate saved jsons and compare (use json dumps with sorted keys for stable comparison)
        for file in os.listdir(models_dir):
            if not file.endswith(".json"):
                continue
            path = os.path.join(models_dir, file)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                stored_layers = data.get("layers", [])
                if json.dumps(stored_layers, sort_keys=True) == json.dumps(current_structure, sort_keys=True):
                    self.ID = data.get("ID", os.path.splitext(file)[0])
                    print(f"Model structure matches saved model {self.ID}, will reuse it.")
                    return True
            except Exception as e:
                print(f"Warning: error reading {file}: {e}")

        return False
    
def topological_sort(module_ids, edges):
    from collections import defaultdict, deque

    graph = defaultdict(list)
    in_degree = {i: 0 for i in range(len(module_ids))}

    for src, dst in edges:
        graph[src].append(dst)
        in_degree[dst] += 1

    queue = deque([i for i in range(len(module_ids)) if in_degree[i] == 0])
    sorted_idx = []

    while queue:
        u = queue.popleft()
        sorted_idx.append(u)
        for v in graph[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)
    return sorted_idx

    
import random
import copy


def crossover(modelA, modelB):
    """
    Crossover two Models to produce a child Model.
    Preserves architectural validity and handles feature map dimensions.
    """
    def get_output_shape(layer, input_shape):
        """Calculate output shape after this layer"""
        if isinstance(layer, nn.Conv2d):
            N, C, H, W = input_shape
            padding = layer.padding if isinstance(layer.padding, (int, tuple)) else (0, 0)
            if isinstance(padding, int):
                padding = (padding, padding)
            kernel = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size, layer.kernel_size)
            stride = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
            H = (H + 2 * padding[0] - kernel[0]) // stride[0] + 1
            W = (W + 2 * padding[1] - kernel[1]) // stride[1] + 1
            return (N, layer.out_channels, H, W)
        elif isinstance(layer, nn.MaxPool2d):
            N, C, H, W = input_shape
            kernel = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size, layer.kernel_size)
            stride = layer.stride if isinstance(layer.stride, tuple) else kernel
            padding = layer.padding if isinstance(layer.padding, tuple) else (layer.padding, layer.padding)
            H = (H + 2 * padding[0] - kernel[0]) // stride[0] + 1
            W = (W + 2 * padding[1] - kernel[1]) // stride[1] + 1
            return (N, C, H, W)
        elif isinstance(layer, nn.Linear):
            return (input_shape[0], layer.out_features)
        elif isinstance(layer, nn.Flatten):
            N = input_shape[0]
            flattened = 1
            for dim in input_shape[1:]:
                flattened *= dim
            return (N, flattened)
        elif isinstance(layer, (nn.BatchNorm2d, nn.ReLU, nn.ReLU6, nn.LeakyReLU)):
            return input_shape
        return input_shape

    # Get layer lists with shape tracking
    layersA = getattr(modelA, "layer_list", list(modelA.layers))
    layersB = getattr(modelB, "layer_list", list(modelB.layers))

    if not layersA or not layersB:
        raise ValueError("Both parents must have non-empty layer lists.")

    # Calculate feature map sizes
    def track_shapes(layers, input_shape=(1, 3, 32, 32)):
        shapes = [input_shape]
        for layer in layers:
            shapes.append(get_output_shape(layer, shapes[-1]))
        return shapes

    shapesA = track_shapes(layersA)
    shapesB = track_shapes(layersB)

    # Choose valid crossover points (similar feature map sizes)
    la, lb = len(layersA), len(layersB)
    valid_points = []
    for i in range(1, la):
        for j in range(1, lb):
            if shapesA[i][1:] == shapesB[j][1:]:  # Compare C,H,W
                valid_points.append((i, j))

    if not valid_points and la >= 2 and lb >= 2:
        # No exact matches - find closest points by channel count
        min_diff = float('inf')
        best_pair = None
        for i in range(1, la):
            for j in range(1, lb):
                diff = abs(shapesA[i][1] - shapesB[j][1])
                if diff < min_diff:
                    min_diff = diff
                    best_pair = (i, j)
        if best_pair:
            valid_points.append(best_pair)

    if valid_points:
        pointA, pointB = random.choice(valid_points)
        child_layers = deepcopy(layersA[:pointA]) + deepcopy(layersB[pointB:])
    else:
        # Fallback: concatenate with proper adapter
        child_layers = deepcopy(layersA) + deepcopy(layersB)

    # Repair and sanitize
    child_layers = fix_mismatch(child_layers)
    child_layers = sanitize_layers(child_layers)

    timestamp = int(time.time() * 1000) % 10000
    child = Model(
        ID=f"Child_{modelA.ID}_{modelB.ID}_{timestamp}",
        model_type="mixed",  # Mixed type for crossover results
        layer_list=child_layers
    )
    return child

def fix_mismatch(layers):
    """
    Fix architectural mismatches in the layer sequence:
    - Insert 1x1 Conv adapters for channel mismatches
    - Adjust BatchNorm layers to match channels
    - Handle spatial dimension changes
    Returns fixed layer list.
    """
    def get_output_shape(layer, input_shape):
        """Calculate output shape after this layer"""
        if isinstance(layer, nn.Conv2d):
            N, C, H, W = input_shape
            padding = layer.padding if isinstance(layer.padding, (int, tuple)) else (0, 0)
            if isinstance(padding, int):
                padding = (padding, padding)
            kernel = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size, layer.kernel_size)
            stride = layer.stride if isinstance(layer.stride, tuple) else (layer.stride, layer.stride)
            H = (H + 2 * padding[0] - kernel[0]) // stride[0] + 1
            W = (W + 2 * padding[1] - kernel[1]) // stride[1] + 1
            return (N, layer.out_channels, H, W)
        elif isinstance(layer, nn.MaxPool2d):
            N, C, H, W = input_shape
            kernel = layer.kernel_size if isinstance(layer.kernel_size, tuple) else (layer.kernel_size, layer.kernel_size)
            stride = layer.stride if isinstance(layer.stride, tuple) else kernel
            padding = layer.padding if isinstance(layer.padding, tuple) else (layer.padding, layer.padding)
            H = (H + 2 * padding[0] - kernel[0]) // stride[0] + 1
            W = (W + 2 * padding[1] - kernel[1]) // stride[1] + 1
            return (N, C, H, W)
        elif isinstance(layer, nn.Linear):
            return (input_shape[0], layer.out_features)
        elif isinstance(layer, nn.Flatten):
            N = input_shape[0]
            flattened = 1
            for dim in input_shape[1:]:
                flattened *= dim
            return (N, flattened)
        elif isinstance(layer, (nn.BatchNorm2d, nn.ReLU, nn.ReLU6, nn.LeakyReLU)):
            return input_shape
        return input_shape

    fixed = []
    current_shape = (1, 3, 32, 32)  # Assume standard input shape
    spatial_mode = True  # True while processing spatial (Conv/Pool) layers

    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Conv2d):
            if not spatial_mode:
                # We encountered a Conv after transitioning to linear - skip it
                continue
            
            if layer.in_channels != current_shape[1]:
                # Channel mismatch - insert 1x1 conv adapter
                adapter = nn.Conv2d(current_shape[1], layer.in_channels, kernel_size=1)
                fixed.append(adapter)
                current_shape = get_output_shape(adapter, current_shape)
            
            fixed.append(layer)
            current_shape = get_output_shape(layer, current_shape)

        elif isinstance(layer, nn.BatchNorm2d):
            if spatial_mode and layer.num_features == current_shape[1]:
                fixed.append(layer)
            elif spatial_mode:
                # Channel count mismatch - create new BatchNorm
                fixed.append(nn.BatchNorm2d(current_shape[1]))

        elif isinstance(layer, nn.Linear):
            if spatial_mode:
                # First Linear - need flatten
                fixed.append(nn.Flatten())
                current_shape = get_output_shape(fixed[-1], current_shape)
                spatial_mode = False
            
            if not isinstance(fixed[-1], nn.Flatten):
                # Check if input features match
                if layer.in_features != current_shape[1]:
                    # Insert adapter linear layer
                    adapter = nn.Linear(current_shape[1], layer.in_features)
                    fixed.append(adapter)
                    current_shape = get_output_shape(adapter, current_shape)
            
            fixed.append(layer)
            current_shape = get_output_shape(layer, current_shape)

        elif isinstance(layer, nn.Flatten):
            if spatial_mode:
                fixed.append(layer)
                current_shape = get_output_shape(layer, current_shape)
                spatial_mode = False

        else:
            # Other layers (MaxPool2d, activation functions, etc.)
            fixed.append(layer)
            current_shape = get_output_shape(layer, current_shape)

    return fixed


def sanitize_layers(layers):
    """
    Clean and optimize layer sequence for better architecture:
    - Handle activation functions properly
    - Manage BatchNorm placement
    - Ensure proper layer ordering
    - Remove redundant operations
    - Preserve important layer combinations
    """
    layers = list(deepcopy(layers))

    # Layer type groups
    conv_types = (nn.Conv2d,)
    pool_types = (nn.MaxPool2d, nn.AvgPool2d)
    norm_types = (nn.BatchNorm2d,)
    activation_types = (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.Sigmoid, nn.Tanh)
    linear_types = (nn.Linear,)
    dropout_types = (nn.Dropout, nn.Dropout2d)

    def is_type(layer, types):
        return isinstance(layer, types)

    sanitized = []
    i = 0
    n = len(layers)
    
    while i < n:
        layer = layers[i]
        
        # Skip empty or None layers
        if layer is None:
            i += 1
            continue

        # 1. Handle Conv layers
        if is_type(layer, conv_types):
            sanitized.append(layer)
            
            # Look ahead for BatchNorm/Activation
            if i + 1 < n and is_type(layers[i + 1], norm_types):
                sanitized.append(layers[i + 1])
                i += 1
            if i + 1 < n and is_type(layers[i + 1], activation_types):
                sanitized.append(layers[i + 1])
                i += 1

        # 2. Handle Pool layers
        elif is_type(layer, pool_types):
            # Remove redundant pools
            if sanitized and is_type(sanitized[-1], pool_types):
                # Keep the one with larger kernel
                if layer.kernel_size > sanitized[-1].kernel_size:
                    sanitized[-1] = layer
            else:
                sanitized.append(layer)

        # 3. Handle Linear layers
        elif is_type(layer, linear_types):
            # Ensure Flatten before first Linear
            if not any(isinstance(m, nn.Flatten) for m in sanitized):
                sanitized.append(nn.Flatten())
            
            # Collect all consecutive layers until we hit something that's not Linear or Activation
            layer_group = []
            j = i
            while j < n:
                current = layers[j]
                if is_type(current, linear_types):
                    layer_group.append(('linear', current))
                elif is_type(current, activation_types):
                    layer_group.append(('activation', current))
                else:
                    break
                j += 1
            i = j - 1  # Update i to last processed layer
            
            # Process the collected group
            linear_chunks = []  # List of lists of consecutive Linear layers
            current_chunk = []
            
            for type_layer in layer_group:
                type_, layer_ = type_layer
                if type_ == 'linear':
                    current_chunk.append(layer_)
                elif type_ == 'activation' and current_chunk:
                    # Found activation - end current chunk and add activation
                    if len(current_chunk) > 1:
                        # Merge multiple linears
                        in_f = current_chunk[0].in_features
                        out_f = current_chunk[-1].out_features
                        has_bias = any(l.bias is not None for l in current_chunk)
                        sanitized.append(nn.Linear(in_f, out_f, bias=has_bias))
                    else:
                        # Single linear
                        sanitized.append(current_chunk[0])
                    sanitized.append(layer_)  # Add the activation
                    current_chunk = []
            
            # Handle any remaining linear layers
            if current_chunk:
                if len(current_chunk) > 1:
                    # Merge multiple linears
                    in_f = current_chunk[0].in_features
                    out_f = current_chunk[-1].out_features
                    has_bias = any(l.bias is not None for l in current_chunk)
                    sanitized.append(nn.Linear(in_f, out_f, bias=has_bias))
                else:
                    # Single linear
                    sanitized.append(current_chunk[0])

        # 4. Handle BatchNorm
        elif is_type(layer, norm_types):
            # Only add if after Conv and not duplicate
            if sanitized and is_type(sanitized[-1], conv_types):
                sanitized.append(layer)

        # 5. Handle Activations
        elif is_type(layer, activation_types):
            # Remove duplicate activations
            if not sanitized or not is_type(sanitized[-1], activation_types):
                # Don't add activation before Linear unless specifically needed
                next_layer = layers[i + 1] if i + 1 < n else None
                if not is_type(next_layer, linear_types):
                    sanitized.append(layer)

        # 6. Handle Dropout
        elif is_type(layer, dropout_types):
            # Only keep dropout between compute layers
            prev_compute = sanitized and is_type(sanitized[-1], (conv_types + linear_types + activation_types))
            next_compute = i + 1 < n and is_type(layers[i + 1], (conv_types + linear_types))
            
            if prev_compute and next_compute:
                sanitized.append(layer)

        # 7. Handle Flatten
        elif isinstance(layer, nn.Flatten):
            # Only add if transitioning to Linear and not already flattened
            next_linear = i + 1 < n and is_type(layers[i + 1], linear_types)
            if next_linear and not any(isinstance(m, nn.Flatten) for m in sanitized):
                sanitized.append(layer)

        # 8. Other layers - add as is
        else:
            sanitized.append(layer)

        i += 1

    return sanitized
def find_adapter_layer_optimized(prev_shapes, next_shape, next_is_flatten=False):
    """
    COMPLETE ADAPTER FUNCTION - Embedded trong to_code
    """
    import torch
    import torch.nn as nn
    import math
    
    if not isinstance(prev_shapes, list):
        prev_shapes = [prev_shapes]
    
    def get_shape_info(shape):
        if len(shape) == 4:
            return shape[1], shape[2], shape[3], 'conv'
        elif len(shape) == 2:
            return shape[1], 1, 1, 'linear'
        else:
            if len(shape) >= 2:
                return shape[1], 1, 1, 'unknown'
            else:
                return shape[0], 1, 1, 'unknown'
    
    def find_optimal_spatial_for_reshape(total_features, target_channels):
        if total_features < target_channels:
            return 1, 1, True
            
        spatial_area = total_features // target_channels
        remainder = total_features % target_channels
        
        if remainder != 0:
            return 1, 1, True
        
        best_h, best_w = 1, spatial_area
        min_diff = abs(1 - spatial_area)
        
        for h in range(1, int(math.sqrt(spatial_area)) + 1):
            if spatial_area % h == 0:
                w = spatial_area // h
                diff = abs(h - w)
                if diff < min_diff:
                    min_diff = diff
                    best_h, best_w = h, w
        
        return best_h, best_w, False
    
    def get_unified_target_spatial(prev_shapes, next_shape):
        next_channels, next_h, next_w, next_type = get_shape_info(next_shape)
        
        if next_type == 'linear':
            all_conv_shapes = [s for s in prev_shapes if len(s) == 4]
            if all_conv_shapes:
                min_h = min(s[2] for s in all_conv_shapes)
                min_w = min(s[3] for s in all_conv_shapes)
                return min_h, min_w
            return (1, 1)
        else:
            return (next_h, next_w)
    
    def optimize_conv_to_linear(prev_channels, prev_h, prev_w, next_channels):
        total_features = prev_channels * prev_h * prev_w
        
        if total_features > next_channels * 4:
            target_spatial_area = max(1, next_channels // prev_channels)
            spatial_size = max(1, int(math.sqrt(target_spatial_area)))
            
            if prev_h > spatial_size or prev_w > spatial_size:
                return [nn.AdaptiveAvgPool2d((spatial_size, spatial_size)), 
                    nn.Flatten(),
                    nn.Linear(prev_channels * spatial_size * spatial_size, next_channels)]
        
        return [nn.Flatten(),
                nn.Linear(total_features, next_channels)]
    
    # Lấy thông tin next module
    next_channels, next_h, next_w, next_type = get_shape_info(next_shape)
    target_h, target_w = get_unified_target_spatial(prev_shapes, next_shape)
    
    print(f"🔧 Adapter Optimization:")
    print(f"   Next: {next_type} {next_channels}x{next_h}x{next_w}")
    print(f"   Target Spatial: {target_h}x{target_w}")
    print(f"   Input Branches: {len(prev_shapes)}")
    
    branch_adapters = []
    branch_output_shapes = []
    branch_output_types = []
    
    for i, prev_shape in enumerate(prev_shapes):
        prev_channels, prev_h, prev_w, prev_type = get_shape_info(prev_shape)
        
        adapter_layers = []
        current_shape = prev_shape
        print(f"   Branch {i}: {prev_type.upper()} {prev_channels}x{prev_h}x{prev_w}")

        if prev_type == 'conv' and next_type == 'linear':
            adapter_layers.extend(optimize_conv_to_linear(prev_channels, prev_h, prev_w, next_channels))
            current_shape = torch.Size([prev_shape[0], next_channels])
            print(f"      Conv→Linear: {prev_channels*prev_h*prev_w} → {next_channels} features")
            
        elif prev_type == 'linear' and next_type == 'conv':
            current_features = prev_channels
            
            spatial_h, spatial_w, needs_projection = find_optimal_spatial_for_reshape(
                current_features, next_channels
            )
            
            if needs_projection:
                required_features = next_channels * spatial_h * spatial_w
                adapter_layers.append(nn.Linear(current_features, required_features))
                current_features = required_features
                print(f"      Linear projection: {prev_channels} → {required_features}")
            
            adapter_layers.append(nn.Unflatten(1, (next_channels, spatial_h, spatial_w)))
            current_shape = torch.Size([prev_shape[0], next_channels, spatial_h, spatial_w])
            print(f"      Linear→Conv: reshape to {next_channels}x{spatial_h}x{spatial_w}")
            
            if spatial_h != target_h or spatial_w != target_w:
                adapter_layers.append(nn.AdaptiveAvgPool2d((target_h, target_w)))
                current_shape = torch.Size([prev_shape[0], next_channels, target_h, target_w])
                print(f"      Spatial adjustment: {spatial_h}x{spatial_w} → {target_h}x{target_w}")
                
        elif prev_type == 'linear' and next_type == 'linear':
            if prev_channels != next_channels:
                adapter_layers.append(nn.Linear(prev_channels, next_channels))
                current_shape = torch.Size([prev_shape[0], next_channels])
                print(f"      Linear adjustment: {prev_channels} → {next_channels}")
                
        elif prev_type == 'conv' and next_type == 'conv':
            if prev_h != target_h or prev_w != target_w:
                if prev_h < target_h or prev_w < target_w:
                    adapter_layers.append(nn.Upsample(size=(target_h, target_w), mode='bilinear', align_corners=False))
                else:
                    adapter_layers.append(nn.AdaptiveAvgPool2d((target_h, target_w)))
                print(f"      Spatial: {prev_h}x{prev_w} → {target_h}x{target_w}")
            
            if prev_channels != next_channels:
                adapter_layers.append(nn.Conv2d(prev_channels, next_channels, kernel_size=1))
                print(f"      Channels: {prev_channels} → {next_channels}")
            
            current_shape = torch.Size([prev_shape[0], next_channels, target_h, target_w])
        
        if len(adapter_layers) == 0:
            branch_adapter = nn.Identity()
        elif len(adapter_layers) == 1:
            branch_adapter = adapter_layers[0]
        else:
            branch_adapter = nn.Sequential(*adapter_layers)
        
        branch_adapters.append(branch_adapter)
        branch_output_shapes.append(current_shape)
        branch_output_types.append('linear' if len(current_shape) == 2 else 'conv')
        
        print(f"      Final: {tuple(current_shape)}")

    if len(prev_shapes) > 1:
        print(f"   Multi-input merge:")
        
        all_same_type = all(t == branch_output_types[0] for t in branch_output_types)
        all_same_spatial = True
        
        if all_same_type and branch_output_types[0] == 'conv':
            first_spatial = (branch_output_shapes[0][2], branch_output_shapes[0][3])
            for shape in branch_output_shapes[1:]:
                if (shape[2], shape[3]) != first_spatial:
                    all_same_spatial = False
                    break
        
        if next_type == 'linear' or not all_same_type or not all_same_spatial:
            flattened_features = []
            for shape in branch_output_shapes:
                if len(shape) == 4:
                    features = shape[1] * shape[2] * shape[3]
                    flattened_features.append(features)
                else:
                    flattened_features.append(shape[1])
            
            total_features = sum(flattened_features)
            
            if total_features != next_channels:
                merge_layers = [nn.Flatten()] if any(len(s) == 4 for s in branch_output_shapes) else []
                merge_layers.append(nn.Linear(total_features, next_channels))
                merge_adapter = nn.Sequential(*merge_layers) if merge_layers else nn.Linear(total_features, next_channels)
                print(f"   Merge: Flatten + Linear({total_features}, {next_channels})")
            else:
                merge_adapter = nn.Flatten() if any(len(s) == 4 for s in branch_output_shapes) else nn.Identity()
                print(f"   Merge: Flatten only")
        else:
            merge_adapter = nn.Identity()
            print(f"   Merge: Identity - conv concat")
    else:
        merge_adapter = nn.Identity()
        print(f"   Merge: Identity - single input")
    
    total_params = 0
    for adapter in branch_adapters:
        total_params += sum(p.numel() for p in adapter.parameters())
    total_params += sum(p.numel() for p in merge_adapter.parameters())
    
    print(f"   Total parameters: {total_params:,}")
    
    return {
        'branch_adapters': branch_adapters,
        'merge_adapter': merge_adapter,
        'branch_output_shapes': branch_output_shapes,
        'total_params': total_params
    }









class Blueprint:
    """
    Đại diện cho blueprint trong CoDeepNEAT.
    Chứa các module (Model) được sắp xếp thành đồ thị có hướng không chu trình,
    với các cạnh là các adapter layer để khớp input/output giữa các module.
    """

    def __init__(self, ID, module_ids, edges, num_epoch_train=0):
        """
        Args:
            ID: định danh duy nhất của blueprint
            module_ids: list[str] danh sách ID của các module
            edges: list[tuple[int, int]] danh sách cạnh (from_idx, to_idx)
            num_epoch_train: số epoch đã train (full training)
        """
        self.ID = ID
        self.module_ids = module_ids
        self.edges = edges
        self.num_epoch_train = num_epoch_train
        self.fitness_acc = []
        self.fitness_params = None
        
        # Đảm bảo có đủ in và out nodes
        if not edges:
            if len(module_ids) > 1:
                # Nối tuần tự các module
                self.edges = [(i, i+1) for i in range(len(module_ids)-1)]
            elif len(module_ids) == 1:
                # Chỉ có 1 module
                self.edges = []

    def add_accuracy(self, acc):
        """Thêm độ chính xác vào lịch sử."""
        self.fitness_acc.append(acc)

    def get_mean_accuracy(self):
        """Tính độ chính xác trung bình."""
        return sum(self.fitness_acc) / len(self.fitness_acc) if self.fitness_acc else 0.0

    def count_parameters(self, module_loader):
        """
        Tính tổng số tham số của blueprint.
        Args:
            module_loader: Callable[[str], Model] hàm load module từ ID
        """
        total = 0
        # Đếm tham số của các module
        for mid in self.module_ids:
            m = module_loader(mid)
            total += m.count_parameters()
        
        # Đếm tham số của các adapter layer (tính khi cần)
        for f, t in self.edges:
            m_from = module_loader(self.module_ids[f])
            m_to = module_loader(self.module_ids[t])
            
            # Tính shape output của from_module
            x = torch.zeros(1, 3, 32, 32)  # CIFAR10 input shape
            with torch.no_grad():
                out = m_from.layers(x)
            out_shape = out.shape
            
            # Tính shape input của to_module
            first_layer = m_to.layer_list[0]
            if isinstance(first_layer, nn.Conv2d):
                in_shape = torch.Size((1, first_layer.in_channels, out_shape[2], out_shape[3]))
            elif isinstance(first_layer, nn.Linear):
                in_shape = torch.Size((1, first_layer.in_features))
            else:
                in_shape = out_shape
                
            # Tạo adapter và đếm tham số
            adapter = find_adapter_layer_optimized(out_shape, in_shape)
            total += sum(p.numel() for p in adapter.parameters())
            
        self.fitness_params = total
        return total

    def to_json(self):
        """Lưu blueprint vào file blue_print/ID.json"""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir = os.path.join(base_dir, "blue_print")
        os.makedirs(save_dir, exist_ok=True)
        
        file_path = os.path.join(save_dir, f"{self.ID}.json")
        data = {
            "ID": self.ID,
            "module_ids": self.module_ids,
            "edges": self.edges,
            "num_epoch_train": self.num_epoch_train,
            "fitness_acc": self.fitness_acc,
            "fitness_params": self.fitness_params
        }
        
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path_or_id):
        """
        Khôi phục blueprint từ file json.
        Args:
            path_or_id: đường dẫn file json hoặc ID của blueprint
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if not os.path.isabs(path_or_id):
            file_path = os.path.join(base_dir, "blue_print", f"{path_or_id}.json")
        else:
            file_path = path_or_id
            
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        blueprint = cls(
            ID=data["ID"],
            module_ids=data["module_ids"],
            edges=data["edges"],
            num_epoch_train=data.get("num_epoch_train", 0)
        )
        blueprint.fitness_acc = data.get("fitness_acc", [])
        blueprint.fitness_params = data.get("fitness_params", None)
        return blueprint

    def check_exists(self):
        """
        Kiểm tra blueprint có tồn tại trong thư mục blue_print không.
        Blueprint tồn tại nếu có cùng cấu trúc (modules và edges).
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))
        dir_path = os.path.join(base_dir, "blue_print")
        if not os.path.exists(dir_path):
            return False
            
        for file in os.listdir(dir_path):
            if not file.endswith(".json"):
                continue
            with open(os.path.join(dir_path, file), "r", encoding="utf-8") as f:
                data = json.load(f)
                
            if (data["module_ids"] == self.module_ids and 
                data["edges"] == self.edges):
                self.ID = data["ID"]  # Cập nhật ID nếu tìm thấy
                return True
                
        return False
    def to_code(self, load_model_by_id):
        """
        FULL-FEATURE to_code (phiên bản B - ĐẦY ĐỦ).
        - load_model_by_id(mid) -> Model instance (class Model ở cùng file).
        - Mục tiêu: xuất mã Python cho 1 BlueprintModel có thể forward/validate.
        - Xử lý:
            1) Tìm first/last shape-defining layer mỗi module (bỏ qua activation/bn/dropout...)
            2) Dò shapes qua đồ thị (provisional + final with canonical multi-input)
            3) Tạo adapters cho từng cạnh (single và multi), tạo input adapter nếu cần so với CIFAR10.
            4) Sinh code chứa modules, adapters, forward, validate_shapes.
        - Logging cực kỳ chi tiết (stdout).
        """
        import torch
        import torch.nn as nn
        import math
        from collections import defaultdict, deque
        import traceback

        # ---------- helpers: topological sort & robust shape calc ----------
        def topo_sort(n_nodes, edges):
            g = defaultdict(list)
            indeg = {i: 0 for i in range(n_nodes)}
            for s, d in edges:
                g[s].append(d)
                indeg[d] += 1
            q = deque([i for i in range(n_nodes) if indeg[i] == 0])
            order = []
            while q:
                u = q.popleft()
                order.append(u)
                for v in g[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        q.append(v)
            if len(order) != n_nodes:
                # graph has cycles or disconnected nodes; warn and attempt to break cycles
                print("⚠️ topo_sort: graph may be cyclic or invalid. order len", len(order), "nodes", n_nodes)
            return order

        def layer_preserves_shape(layer):
            return isinstance(layer, (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.Sigmoid, nn.Tanh,
                                      nn.BatchNorm2d, nn.Dropout, nn.Dropout2d, nn.Identity))

        def is_shape_defining(layer):
            return isinstance(layer, (nn.Conv2d, nn.Linear, nn.MaxPool2d, nn.AvgPool2d,
                                      nn.AdaptiveAvgPool2d, nn.Flatten, nn.Unflatten, nn.Upsample))

        def get_output_shape_single(layer, input_shape):
            """Best-effort single-layer output shape calculation."""
            try:
                # Conv2d
                if isinstance(layer, nn.Conv2d):
                    if len(input_shape) != 4:
                        return input_shape
                    N, C, H, W = input_shape
                    # normalize paddings/strides/kernels
                    pad_h = pad_w = 0
                    if isinstance(layer.padding, tuple):
                        pad_h, pad_w = layer.padding
                    elif isinstance(layer.padding, int):
                        pad_h = pad_w = layer.padding
                    if isinstance(layer.kernel_size, tuple):
                        kh, kw = layer.kernel_size
                    else:
                        kh = kw = layer.kernel_size
                    if isinstance(layer.stride, tuple):
                        sh, sw = layer.stride
                    else:
                        sh = sw = layer.stride
                    H_out = (H + 2 * pad_h - kh) // sh + 1
                    W_out = (W + 2 * pad_w - kw) // sw + 1
                    return torch.Size([N, layer.out_channels, max(1, H_out), max(1, W_out)])

                # Pooling (MaxPool2d / AvgPool2d)
                if isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d)):
                    if len(input_shape) != 4:
                        return input_shape
                    N, C, H, W = input_shape
                    if isinstance(layer.kernel_size, tuple):
                        kh, kw = layer.kernel_size
                    else:
                        kh = kw = layer.kernel_size
                    if layer.stride is None:
                        sh, sw = kh, kw
                    else:
                        if isinstance(layer.stride, tuple):
                            sh, sw = layer.stride
                        else:
                            sh = sw = layer.stride
                    pad_h = pad_w = 0
                    if isinstance(layer.padding, tuple):
                        pad_h, pad_w = layer.padding
                    elif isinstance(layer.padding, int):
                        pad_h = pad_w = layer.padding
                    H_out = (H + 2 * pad_h - kh) // sh + 1
                    W_out = (W + 2 * pad_w - kw) // sw + 1
                    return torch.Size([N, C, max(1, H_out), max(1, W_out)])

                # AdaptiveAvgPool2d
                if isinstance(layer, nn.AdaptiveAvgPool2d):
                    if len(input_shape) != 4:
                        return input_shape
                    N, C, H, W = input_shape
                    outsz = layer.output_size
                    if isinstance(outsz, int):
                        return torch.Size([N, C, outsz, outsz])
                    else:
                        return torch.Size([N, C, outsz[0], outsz[1]])

                # Linear
                if isinstance(layer, nn.Linear):
                    return torch.Size([input_shape[0], layer.out_features])

                # Flatten
                if isinstance(layer, nn.Flatten):
                    N = input_shape[0]
                    start = getattr(layer, 'start_dim', 1)
                    end = getattr(layer, 'end_dim', -1)
                    # compute product dims
                    dims = list(input_shape[start: end+1 if end != -1 else None])
                    prod = 1
                    for v in dims:
                        prod *= v
                    return torch.Size([N, prod])

                # Unflatten (PyTorch >=1.8 exposes unflattened_size via attributes sometimes)
                if isinstance(layer, nn.Unflatten):
                    N = input_shape[0]
                    if len(input_shape) == 2:
                        features = input_shape[1]
                        unfl = getattr(layer, 'unflattened_size', None)
                        if unfl is None:
                            # attempt to parse via repr fallback
                            return input_shape
                        if len(unfl) == 3:
                            c, h, w = unfl
                            if c * h * w == features:
                                return torch.Size([N, int(c), int(h), int(w)])
                        return input_shape

                # Upsample
                if isinstance(layer, nn.Upsample):
                    if len(input_shape) != 4:
                        return input_shape
                    N, C, H, W = input_shape
                    if getattr(layer, 'size', None):
                        s = layer.size
                        if isinstance(s, int):
                            return torch.Size([N, C, s, s])
                        else:
                            return torch.Size([N, C, s[0], s[1]])
                    sf = getattr(layer, 'scale_factor', None)
                    if sf is not None:
                        if isinstance(sf, (int, float)):
                            return torch.Size([N, C, int(H * sf), int(W * sf)])
                        else:
                            return torch.Size([N, C, int(H * sf[0]), int(W * sf[1])])
                    return input_shape

                # Non-shape-defining: preserve
                if layer_preserves_shape(layer):
                    return input_shape

                # fallback
                return input_shape
            except Exception as e:
                print(f"    [WARN] get_output_shape error for {type(layer).__name__}: {e}")
                return input_shape

        # ---------- helpers: find first/last shape-defining layer in a module ----------
        def first_shape_layer(module):
            """Return first shape-defining layer instance or None."""
            for layer in module.layer_list:
                if is_shape_defining(layer):
                    return layer
            return None

        def last_shape_layer(module):
            """Return last shape-defining layer instance or None."""
            for layer in reversed(module.layer_list):
                if is_shape_defining(layer):
                    return layer
            return None

        # ---------- helper: infer canonical input shape for module given previous shapes ----------
        def infer_canonical_input(module, prev_shapes):
            """
            Prev_shapes: list of torch.Size from predecessors (may be 4D or 2D)
            Rules:
                - If module's first shape layer is Conv2d -> pick in_channels and choose safe spatial:
                    * Prefer smallest spatial among prev convs (to avoid huge feature vectors)
                    * If no prev convs: fallback to (1,1)
                - If first shape layer is Linear -> use in_features
                - If Flatten -> prefer any prev conv shape -> return that conv shape
                - If Unflatten -> prefer prev linear shape
            """
            first = first_shape_layer(module)
            # If none, fallback to (1,1)
            if first is None:
                # prefer conv prev
                convs = [s for s in prev_shapes if len(s) == 4]
                if convs:
                    # choose smallest spatial to be safe
                    min_h = min(s[2] for s in convs)
                    min_w = min(s[3] for s in convs)
                    return torch.Size([1, convs[0][1], min_h, min_w])
                # fallback 1-D
                return torch.Size([1, 1])

            if isinstance(first, nn.Conv2d):
                in_ch = first.in_channels
                convs = [s for s in prev_shapes if len(s) == 4]
                if convs:
                    min_h = min(s[2] for s in convs)
                    min_w = min(s[3] for s in convs)
                    # cap spatial to avoid crazy sizes (configurable)
                    cap = 64
                    min_h = max(1, min(min_h, cap))
                    min_w = max(1, min(min_w, cap))
                    return torch.Size([1, in_ch, min_h, min_w])
                # no conv prev -> fallback small spatial
                return torch.Size([1, in_ch, 1, 1])

            if isinstance(first, nn.Linear):
                return torch.Size([1, first.in_features])

            if isinstance(first, nn.Flatten):
                convs = [s for s in prev_shapes if len(s) == 4]
                if convs:
                    # prefer first conv prev
                    return convs[0]
                return torch.Size([1, 1, 1, 1])

            if isinstance(first, nn.Unflatten):
                linears = [s for s in prev_shapes if len(s) == 2]
                if linears:
                    return torch.Size([1, linears[0][1]])
                # try to reconstruct from unflatten config
                unfl = getattr(first, 'unflattened_size', None)
                if isinstance(unfl, (list, tuple)) and len(unfl) == 3:
                    c, h, w = unfl
                    return torch.Size([1, c * h * w])
                return torch.Size([1, 1])

            if isinstance(first, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.Upsample)):
                convs = [s for s in prev_shapes if len(s) == 4]
                if convs:
                    ch = convs[0][1]
                    min_h = min(s[2] for s in convs)
                    min_w = min(s[3] for s in convs)
                    return torch.Size([1, ch, min_h, min_w])
                return torch.Size([1, 1, 1, 1])

            return torch.Size([1, 1])

        # ---------- helper: code generation for a layer ----------
        def gen_layer_code(layer):
            # mirror earlier Model.to_code generator but include more types
            if isinstance(layer, nn.Conv2d):
                return f"nn.Conv2d({layer.in_channels}, {layer.out_channels}, kernel_size={repr(layer.kernel_size)}, stride={repr(layer.stride)}, padding={repr(layer.padding)}, bias={layer.bias is not None})"
            if isinstance(layer, nn.Linear):
                return f"nn.Linear({layer.in_features}, {layer.out_features}, bias={layer.bias is not None})"
            if isinstance(layer, nn.BatchNorm2d):
                return f"nn.BatchNorm2d({layer.num_features})"
            if isinstance(layer, nn.MaxPool2d):
                return f"nn.MaxPool2d(kernel_size={repr(layer.kernel_size)}, stride={repr(layer.stride)}, padding={repr(layer.padding)})"
            if isinstance(layer, nn.AvgPool2d):
                return f"nn.AvgPool2d(kernel_size={repr(layer.kernel_size)}, stride={repr(layer.stride)}, padding={repr(layer.padding)})"
            if isinstance(layer, nn.AdaptiveAvgPool2d):
                return f"nn.AdaptiveAvgPool2d(output_size={repr(layer.output_size)})"
            if isinstance(layer, nn.Flatten):
                s = getattr(layer, 'start_dim', 1); e = getattr(layer, 'end_dim', -1)
                return f"nn.Flatten(start_dim={s}, end_dim={e})"
            if isinstance(layer, nn.Unflatten):
                return f"nn.Unflatten({layer.dim}, {repr(getattr(layer,'unflattened_size', None))})"
            if isinstance(layer, nn.Upsample):
                size = getattr(layer, 'size', None)
                sf = getattr(layer, 'scale_factor', None)
                if size:
                    return f"nn.Upsample(size={repr(size)}, mode='{getattr(layer,'mode','nearest')}', align_corners={getattr(layer,'align_corners',None)})"
                return f"nn.Upsample(scale_factor={repr(sf)}, mode='{getattr(layer,'mode','nearest')}')"
            if isinstance(layer, nn.ReLU):
                return f"nn.ReLU(inplace={getattr(layer,'inplace',False)})"
            if isinstance(layer, nn.LeakyReLU):
                return f"nn.LeakyReLU(negative_slope={getattr(layer,'negative_slope',0.01)}, inplace={getattr(layer,'inplace',False)})"
            if isinstance(layer, nn.Dropout):
                return f"nn.Dropout(p={getattr(layer,'p',0.5)})"
            if isinstance(layer, nn.Identity):
                return "nn.Identity()"
            # fallback by class name
            return f"nn.{type(layer).__name__}()"

        # ---------- start main flow ----------
        print("🔧 to_code() - start generating code for blueprint:", self.ID)
        print("   Modules:", len(self.module_ids), "Edges:", len(self.edges))
        print("=" * 80)

        # Load modules
        models = []
        for mid in self.module_ids:
            try:
                m = load_model_by_id(mid)
                models.append(m)
            except Exception as e:
                print(f"  [ERROR] load_model_by_id failed for {mid}: {e}\n{traceback.format_exc()}")
                # fallback to identity module
                models.append(Model(ID=f"fallback_{mid}", model_type="fallback", layer_list=[nn.Identity()]))

        n = len(models)
        # Basic graph repair: ensure edges reference valid indices
        valid_edges = []
        for s, d in self.edges:
            if 0 <= s < n and 0 <= d < n:
                valid_edges.append((s, d))
            else:
                print(f"  [WARN] Edge ({s}->{d}) invalid for {n} modules - ignored.")
        if not valid_edges and n > 1:
            print("  [WARN] No valid edges found - creating sequential chain by index.")
            valid_edges = [(i, i+1) for i in range(n-1)]
        # remove duplicate edges
        edges = list(dict.fromkeys(valid_edges))
        # Remove self-loops
        edges = [e for e in edges if e[0] != e[1]]

        # detect isolated nodes and warn/repair: attach isolated nodes sequentially at end
        indeg = {i: 0 for i in range(n)}
        outdeg = {i: 0 for i in range(n)}
        for s, d in edges:
            indeg[d] += 1
            outdeg[s] += 1
        isolated = [i for i in range(n) if indeg[i] == 0 and outdeg[i] == 0]
        if isolated:
            print(f"  [WARN] Found isolated modules: {isolated}. Attaching them sequentially at end.")
            last = max(range(n), key=lambda x: (outdeg[x], indeg[x])) if n>0 else 0
            for iso in isolated:
                if iso == last: continue
                edges.append((last, iso))
                outdeg[last] += 1
                indeg[iso] += 1
                last = iso

        # topological order (best-effort)
        order = topo_sort(n, edges)
        if len(order) != n:
            # fallback to simple 0..n-1
            order = list(range(n))
            print("  [WARN] Topological sort incomplete, falling back to numeric order.")

        print("  Topological order:", order)

        # ---------- Step 1: Provisional shape propagation ----------
        cifar_shape = torch.Size([1, 3, 32, 32])
        provisional_in = {}
        provisional_out = {}
        print("\n📡 Provisional propagation (skip activations/bn when inferring shapes).")
        for idx in order:
            model = models[idx]
            incoming = [s for s, d in edges if d == idx]
            if not incoming:
                # root - assume CIFAR10 input (but still calculate module outputs)
                in_sh = cifar_shape
                # compute output shape by applying module layers sequentially (best-effort)
                cur = in_sh
                for layer in model.layer_list:
                    cur = get_output_shape_single(layer, cur)
                provisional_in[idx] = in_sh
                provisional_out[idx] = cur
                print(f"  M{idx} (root): in {tuple(in_sh)} -> out {tuple(cur)}")
            elif len(incoming) == 1:
                prev = incoming[0]
                prev_out = provisional_out.get(prev, cifar_shape)
                in_sh = prev_out
                cur = in_sh
                for layer in model.layer_list:
                    cur = get_output_shape_single(layer, cur)
                provisional_in[idx] = in_sh
                provisional_out[idx] = cur
                print(f"  M{idx} (single from M{prev}): in {tuple(in_sh)} -> out {tuple(cur)}")
            else:
                # multi-input provisional: pick first predecessor's out as provisional (will refine)
                prev = incoming[0]
                prev_out = provisional_out.get(prev, cifar_shape)
                in_sh = prev_out
                cur = in_sh
                for layer in model.layer_list:
                    cur = get_output_shape_single(layer, cur)
                provisional_in[idx] = in_sh
                provisional_out[idx] = cur
                print(f"  M{idx} (multi provisional): using M{prev} out as provisional - in {tuple(in_sh)} -> out {tuple(cur)}")

        # ---------- Step 2: For each module, record first/last shape-defining layers and canonical shapes ----------
        module_first_layer = {}
        module_last_layer = {}
        module_first_type = {}  # 'conv' or 'linear' or 'unknown'
        module_canonical_in = {}  # inferred canonical input shape (before adapters)
        module_canonical_out = {}  # inferred canonical output shape
        print("\n🔎 Extracting first/last shape-defining layers and canonical shapes per module.")
        for idx, model in enumerate(models):
            first = first_shape_layer(model)
            last = last_shape_layer(model)
            module_first_layer[idx] = first
            module_last_layer[idx] = last
            ftype = 'unknown'
            if isinstance(first, nn.Conv2d):
                ftype = 'conv'
            elif isinstance(first, nn.Linear):
                ftype = 'linear'
            module_first_type[idx] = ftype
            # Determine canonical input shape using provisional predecessor outputs
            preds = [s for s, d in edges if d == idx]
            prev_shapes = [provisional_out[p] for p in preds] if preds else []
            canon_in = infer_canonical_input(model, prev_shapes if prev_shapes else [cifar_shape])
            # compute canonical output by applying module layers to canon_in
            cur = canon_in
            for layer in model.layer_list:
                cur = get_output_shape_single(layer, cur)
            canon_out = cur
            module_canonical_in[idx] = canon_in
            module_canonical_out[idx] = canon_out
            print(f"  M{idx}: first={type(first).__name__ if first else None}, last={type(last).__name__ if last else None}, canonical_in={tuple(canon_in)}, canonical_out={tuple(canon_out)}")

        # ---------- Step 3: Build adapters ----------
        # We'll create:
        #  - input_adapters: for modules without incoming edges if canonical_in != cifar_shape
        #  - multi_adapters: for dst nodes with multiple incoming edges (one adapter handles all branches)
        #  - single_adapters: for single edges not covered by multi_adapters
        input_adapters = {}
        multi_adapters = {}
        single_adapters = {}
        print("\n🧩 Building adapters (multi-inputs first).")

        # Multi-input handling
        for idx in order:
            incoming = [s for s, d in edges if d == idx]
            if len(incoming) <= 1:
                continue
            prev_shapes = [module_canonical_out[s] for s in incoming]
            target = module_canonical_in[idx]  # canonical desired input for module idx
            print(f"  M{idx} multi-input from {incoming}: prev_shapes={[tuple(s) for s in prev_shapes]}, target={tuple(target)}")
            try:
                adapter_info = find_adapter_layer_optimized(prev_shapes, target)
                # adapter_info expected dict with branch_adapters (list), merge_adapter (module), branch_output_shapes
                if not isinstance(adapter_info, dict):
                    raise RuntimeError("find_adapter_layer_optimized did not return dict")
                # If merge_adapter absent, we'll determine if we need one
                branch_outs = adapter_info.get('branch_output_shapes', [])
                # If adapter returned no branch outputs, approximate
                if not branch_outs:
                    if len(target) == 4:
                        branch_outs = [torch.Size([1, target[1], target[2], target[3]]) for _ in prev_shapes]
                    else:
                        branch_outs = [torch.Size([1, target[1]]) for _ in prev_shapes]
                    adapter_info['branch_output_shapes'] = branch_outs
                # Ensure merge adapter aligns to target
                # If conv concat case (all branch outs conv and same spatial) -> concat channels then maybe 1x1 conv
                all_conv = all(len(s) == 4 for s in branch_outs)
                if all_conv:
                    # check spatial uniformity
                    spatial = (branch_outs[0][2], branch_outs[0][3])
                    same_spatial = all((s[2], s[3]) == spatial for s in branch_outs)
                    concat_ch = sum(s[1] for s in branch_outs)
                    if same_spatial and concat_ch != target[1]:
                        # attach 1x1 conv to reduce channels to expected
                        adapter_info['merge_adapter'] = nn.Conv2d(concat_ch, target[1], kernel_size=1)
                        print(f"    Created merge Conv2d({concat_ch} -> {target[1]}) for M{idx}")
                else:
                    # flatten all branches into features
                    total_feat = 0
                    for s in branch_outs:
                        if len(s) == 4:
                            total_feat += s[1] * s[2] * s[3]
                        elif len(s) == 2:
                            total_feat += s[1]
                        else:
                            total_feat += 1
                    if total_feat != target[1]:
                        adapter_info['merge_adapter'] = nn.Linear(total_feat, target[1])
                        print(f"    Created merge Linear({total_feat} -> {target[1]}) for M{idx}")
                multi_adapters[idx] = adapter_info
                print(f"    ✅ Multi-adapter created for M{idx} (branches: {len(adapter_info.get('branch_adapters',[]))})")
            except Exception as e:
                print(f"    ❌ Failed to create multi-adapter for M{idx}: {e}\n{traceback.format_exc()}")
                # fallback: identity adapters per branch + flatten+linear merge to target if needed
                branch_adapters = [nn.Identity() for _ in incoming]
                merge = nn.Identity()
                # compute total features fallback
                branch_outs = [module_canonical_out[s] for s in incoming]
                total_feat = 0
                for s in branch_outs:
                    if len(s) == 4:
                        total_feat += s[1] * s[2] * s[3]
                    elif len(s) == 2:
                        total_feat += s[1]
                if total_feat != target[1]:
                    merge = nn.Sequential(nn.Flatten(), nn.Linear(total_feat, target[1]))
                multi_adapters[idx] = {'branch_adapters': branch_adapters, 'merge_adapter': merge, 'branch_output_shapes': branch_outs}
                print(f"    ⚠️ Fallback multi-adapter created for M{idx}")

        # Input adapters for root modules
        roots = [i for i in range(n) if all((s,d)[1] != i for s,d in edges) and all((s,d)[0] != i for s,d in edges)==False]  # not ideal but we'll just use incoming==0
        # Simpler: modules with no incoming
        roots = [i for i in range(n) if not any(d == i for s, d in edges)]
        print(f"\n  Root modules (no incoming): {roots}")
        for idx in roots:
            target = module_canonical_in[idx]
            if target != cifar_shape:
                print(f"  Creating input adapter for root M{idx}: cifar{tuple(cifar_shape)} -> target{tuple(target)}")
                try:
                    adapter_info = find_adapter_layer_optimized([cifar_shape], target)
                    input_adapters[idx] = adapter_info
                    print(f"    ✅ input adapter created for M{idx}")
                except Exception as e:
                    print(f"    ❌ input adapter creation failed for M{idx}: {e}\n{traceback.format_exc()}")
                    input_adapters[idx] = {'branch_adapters': [nn.Identity()], 'merge_adapter': nn.Identity(), 'branch_output_shapes': [cifar_shape]}

        # Single-edge adapters: for edges whose dst not handled by multi_adapters
        print("\n  Creating single-edge adapters for remaining edges.")
        for s, d in edges:
            if d in multi_adapters:
                print(f"    Edge M{s}->M{d} skipped because M{d} has multi-adapter.")
                continue
            src_out = module_canonical_out[s]
            dst_in = module_canonical_in[d]
            if src_out == dst_in:
                print(f"    Edge M{s}->M{d} shapes match: {tuple(src_out)} -> {tuple(dst_in)} -> no adapter needed.")
                continue
            key = (s, d)
            print(f"    Creating adapter for edge M{s}->M{d}: {tuple(src_out)} -> {tuple(dst_in)}")
            try:
                adapter_info = find_adapter_layer_optimized([src_out], dst_in)
                single_adapters[key] = adapter_info
                print(f"      ✅ Single adapter created for edge M{s}->{d}")
            except Exception as e:
                print(f"      ❌ Single adapter failed for edge M{s}->{d}: {e}\n{traceback.format_exc()}")
                single_adapters[key] = {'branch_adapters': [nn.Identity()], 'merge_adapter': nn.Identity(), 'branch_output_shapes': [src_out]}

        # ---------- Step 4: Final propagation using canonical multi inputs ----------
        print("\n🔁 Final canonical propagation (apply multi-input canonical shapes).")
        final_in = {}
        final_out = {}
        for idx in order:
            preds = [s for s, d in edges if d == idx]
            if not preds:
                in_sh = input_adapters.get(idx, {}).get('branch_output_shapes', [cifar_shape])[0] if idx in input_adapters else cifar_shape
            elif len(preds) == 1:
                s = preds[0]
                # if there is single adapter (s->idx) use its branch_output_shapes if available
                ad = single_adapters.get((s, idx))
                if ad:
                    out_sh = ad.get('branch_output_shapes', [module_canonical_out[s]])[0]
                    in_sh = out_sh
                else:
                    in_sh = final_out.get(s, module_canonical_out[s])
            else:
                # multi adapters produce canonical_multi shapes
                ma = multi_adapters.get(idx)
                if ma:
                    # if merge_adapter exists that is conv -> final input is conv target; else use module_canonical_in
                    in_sh = module_canonical_in[idx]
                else:
                    # fallback to provisional
                    in_sh = module_canonical_in[idx]
            # compute output by applying module layers
            cur = in_sh
            for layer in models[idx].layer_list:
                cur = get_output_shape_single(layer, cur)
            final_in[idx] = in_sh
            final_out[idx] = cur
            print(f"  M{idx}: final_in={tuple(in_sh)} -> final_out={tuple(cur)}")

        # ---------- Step 5: Emit code lines ----------
        code_lines = []
        code_lines.append("import torch")
        code_lines.append("import torch.nn as nn\n")
        code_lines.append("class BlueprintModel(nn.Module):")
        code_lines.append("    def __init__(self):")
        code_lines.append("        super().__init__()\n")

        # Emit module definitions
        for i, model in enumerate(models):
            layer_codes = [gen_layer_code(l) for l in model.layer_list]
            seq = ", ".join(layer_codes) if layer_codes else "nn.Identity()"
            code_lines.append(f"        # Module {i} (ID={self.module_ids[i]}, type={getattr(models[i],'type',None)})")
            code_lines.append(f"        self.module_{i} = nn.Sequential({seq})")
        code_lines.append("")

        # helper to emit adapter declarations
        def emit_adapter(adapter_info, name_prefix):
            lines = []
            branches = adapter_info.get('branch_adapters', [])
            merge = adapter_info.get('merge_adapter', None)
            for j, br in enumerate(branches):
                var = f"adapter_{name_prefix}_{j}"
                if isinstance(br, nn.Sequential):
                    layers_code = [gen_layer_code(l) for l in br]
                    lines.append(f"        self.{var} = nn.Sequential({', '.join(layers_code)})")
                else:
                    # single layer or Identity
                    if isinstance(br, nn.Identity):
                        lines.append(f"        self.{var} = nn.Identity()")
                    else:
                        try:
                            lines.append(f"        self.{var} = {gen_layer_code(br)}")
                        except Exception:
                            lines.append(f"        self.{var} = nn.Identity()")
            # merge
            if merge is not None and not isinstance(merge, nn.Identity):
                mvar = f"merge_adapter_{name_prefix}"
                if isinstance(merge, nn.Conv2d):
                    lines.append(f"        self.{mvar} = nn.Conv2d({merge.in_channels}, {merge.out_channels}, kernel_size={repr(merge.kernel_size)})")
                elif isinstance(merge, nn.Linear):
                    lines.append(f"        self.{mvar} = nn.Linear({merge.in_features}, {merge.out_features})")
                elif isinstance(merge, nn.Sequential):
                    layers_code = [gen_layer_code(l) for l in merge]
                    lines.append(f"        self.{mvar} = nn.Sequential({', '.join(layers_code)})")
                else:
                    try:
                        lines.append(f"        self.{mvar} = {gen_layer_code(merge)}")
                    except Exception:
                        lines.append(f"        self.{mvar} = nn.Identity()")
            return lines

        # Emit input adapters
        if input_adapters:
            code_lines.append("        # Input adapters")
            for idx, info in input_adapters.items():
                lines = emit_adapter(info, f"input_{idx}")
                code_lines.extend(lines)
            code_lines.append("")
            print(f"  Emitted {len(input_adapters)} input adapters")

        # Emit multi adapters
        if multi_adapters:
            code_lines.append("        # Multi-input adapters")
            for idx, info in multi_adapters.items():
                code_lines.append(f"        # multi adapter for module {idx}")
                code_lines.extend(emit_adapter(info, f"multi_{idx}"))
            code_lines.append("")
            print(f"  Emitted {len(multi_adapters)} multi adapters")

        # Emit single adapters
        if single_adapters:
            code_lines.append("        # Single-edge adapters")
            for (s, d), info in single_adapters.items():
                code_lines.append(f"        # adapter for edge {s}->{d}")
                code_lines.extend(emit_adapter(info, f"single_{s}_{d}"))
            code_lines.append("")
            print(f"  Emitted {len(single_adapters)} single adapters")

        # Forward implementation
        code_lines.append("    def forward(self, x):")
        code_lines.append("        outputs = {}")
        # Evaluate modules following order
        for idx in order:
            preds = [s for s, d in edges if d == idx]
            if not preds:
                # root
                code_lines.append("")
                code_lines.append(f"        # Module {idx} (root)")
                if idx in input_adapters:
                    # use adapter_ input_ idx _0
                    code_lines.append(f"        a_in_{idx} = self.adapter_input_{idx}_0(x)")
                    code_lines.append(f"        outputs[{idx}] = self.module_{idx}(a_in_{idx})")
                else:
                    code_lines.append(f"        outputs[{idx}] = self.module_{idx}(x)")
            elif len(preds) == 1:
                s = preds[0]
                key = (s, idx)
                code_lines.append("")
                code_lines.append(f"        # Module {idx} - single from {s}")
                if key in single_adapters:
                    # apply adapter then module
                    code_lines.append(f"        a_{s}_{idx} = self.adapter_single_{s}_{idx}_0(outputs[{s}])")
                    code_lines.append(f"        outputs[{idx}] = self.module_{idx}(a_{s}_{idx})")
                else:
                    # direct
                    code_lines.append(f"        outputs[{idx}] = self.module_{idx}(outputs[{s}])")
            else:
                # multi-input: apply branch adapters then merge
                code_lines.append("")
                code_lines.append(f"        # Module {idx} - multi-input from {preds}")
                info = multi_adapters.get(idx, None)
                branch_vars = []
                for j, s in enumerate(preds):
                    # if multi adapter declared, branch adapter becomes adapter_multi_idx_j
                    if info:
                        branch_vars.append(f"a_{idx}_{j}")
                        code_lines.append(f"        a_{idx}_{j} = self.adapter_multi_{idx}_{j}(outputs[{s}])")
                    else:
                        # no multi adapter - try to find single adapter for s->idx
                        if (s, idx) in single_adapters:
                            branch_vars.append(f"a_{s}_{idx}")
                            code_lines.append(f"        a_{s}_{idx} = self.adapter_single_{s}_{idx}_0(outputs[{s}])")
                        else:
                            branch_vars.append(f"b_{idx}_{j}")
                            code_lines.append(f"        b_{idx}_{j} = outputs[{s}]")
                # Merge
                ma = info.get('merge_adapter') if info else None
                if ma is not None and not isinstance(ma, nn.Identity):
                    # concatenate first (safe), then pass to merge adapter
                    code_lines.append(f"        merged_{idx} = torch.cat([{', '.join(branch_vars)}], dim=1)")
                    code_lines.append(f"        adapted_{idx} = self.merge_adapter_multi_{idx}(merged_{idx})")
                    code_lines.append(f"        outputs[{idx}] = self.module_{idx}(adapted_{idx})")
                else:
                    # either module expects concat directly or merge not needed
                    code_lines.append(f"        merged_{idx} = torch.cat([{', '.join(branch_vars)}], dim=1)")
                    code_lines.append(f"        outputs[{idx}] = self.module_{idx}(merged_{idx})")

        # choose output module (those with no outgoing edges)
        srcs = set(s for s, d in edges)
        outs = [i for i in range(n) if i not in srcs]

        if len(outs) == 0:
            # fallback nếu graph lạ: lấy node cuối trong topo order
            outs = [order[-1]]

        output_node = outs[0]

        code_lines.append("")
        code_lines.append(f"        return outputs[{output_node}]")
                # validate_shapes helper
        code_lines.append("")
        code_lines.append("    def validate_shapes(self, batch_size=2):")
        code_lines.append("        \"\"\"Quick forward signal to validate generated model shapes.\"\"\"")
        code_lines.append("        x = torch.randn(batch_size, 3, 32, 32)")
        code_lines.append("        try:")
        code_lines.append("            out = self.forward(x)")
        code_lines.append("            print('✅ validate_shapes OK, output:', out.shape)")
        code_lines.append("            return True")
        code_lines.append("        except Exception as e:")
        code_lines.append("            import traceback")
        code_lines.append("            print('❌ validate_shapes failed:', e)")
        code_lines.append("            traceback.print_exc()")
        code_lines.append("            return False")

        # ---------- analysis & finalize ----------
        final_code = "\n".join(code_lines)
        print("\n✅ to_code generation completed for blueprint", self.ID)
        # Summary logging
        print("  Modules:", n)
        print("  Edges (used):", edges)
        print("  Input adapters:", list(input_adapters.keys()))
        print("  Multi adapters:", list(multi_adapters.keys()))
        print("  Single adapters:", list(single_adapters.keys()))
        return final_code













































import torch
import torch.nn as nn
import json
import os
from model import Blueprint, Model

def create_complex_blueprint_demo():
    """
    Tạo blueprint siêu phức tạp với mọi loại kết nối và input
    """
    print("🚀 TẠO BLUEPRINT SIÊU PHỨC TẠP")
    print("=" * 70)
    
    # Định nghĩa các module phức tạp
    def create_multi_input_module():
        """Module nhận nhiều input với các shape khác nhau"""
        return [
            # Sẽ nhận 3 input khác nhau: conv, linear, và processed features
            nn.Identity()  # Placeholder, thực tế sẽ có adapter
        ]
    
    def create_residual_block():
        """Residual block với skip connection"""
        return [
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64)
        ]
    
    def create_parallel_conv_branches():
        """Nhiều nhánh conv song song"""
        return [
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU()
        ]
    
    def create_attention_module():
        """Module attention-like"""
        return [
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.Sigmoid()
        ]
    
    def create_complex_classifier():
        """Classifier phức tạp với multiple pathways"""
        return [
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128*4*4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        ]
    
    def create_feature_extractor():
        """Feature extractor với nhiều loại layer"""
        return [
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        ]
    
    def create_skip_connection_adapter():
        """Adapter cho skip connection"""
        return [
            nn.Conv2d(32, 64, 1),  # 1x1 conv để match channels
            nn.BatchNorm2d(64)
        ]
    
    def create_spatial_reducer():
        """Giảm spatial dimensions"""
        return [
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Conv2d(128, 64, 1),
            nn.ReLU()
        ]
    
    def create_feature_merger():
        """Merge nhiều feature streams"""
        return [
            nn.Conv2d(256, 128, 1),  # Merge từ nhiều branches
            nn.BatchNorm2d(128),
            nn.ReLU()
        ]

    # Tạo các Model instances
    models = {
        "feature_extractor": Model("FE1", "feature_extractor", create_feature_extractor()),
        "parallel_conv1": Model("PC1", "parallel_conv", create_parallel_conv_branches()),
        "parallel_conv2": Model("PC2", "parallel_conv", create_parallel_conv_branches()),
        "residual_block1": Model("RB1", "residual", create_residual_block()),
        "residual_block2": Model("RB2", "residual", create_residual_block()),
        "attention_module": Model("ATT1", "attention", create_attention_module()),
        "spatial_reducer": Model("SR1", "spatial_reducer", create_spatial_reducer()),
        "skip_adapter1": Model("SA1", "skip_adapter", create_skip_connection_adapter()),
        "feature_merger": Model("FM1", "merger", create_feature_merger()),
        "multi_input_module": Model("MIM1", "multi_input", create_multi_input_module()),
        "complex_classifier": Model("CC1", "classifier", create_complex_classifier()),
        "final_merger": Model("FM2", "final_merger", create_feature_merger())
    }

    # Tạo blueprint với đồ thị cực kỳ phức tạp
    complex_blueprint = Blueprint(
        ID="hyper_complex_blueprint",
        module_ids=[
            "feature_extractor",      # 0
            "parallel_conv1",         # 1  
            "parallel_conv2",         # 2
            "residual_block1",        # 3
            "residual_block2",        # 4
            "attention_module",       # 5
            "spatial_reducer",        # 6
            "skip_adapter1",          # 7
            "feature_merger",         # 8
            "multi_input_module",     # 9
            "complex_classifier",     # 10
            "final_merger"            # 11
        ],
        edges=[
            # Multiple direct inputs từ x
            (0, 1),   # feature_extractor → parallel_conv1
            (0, 2),   # feature_extractor → parallel_conv2  
            (0, 3),   # feature_extractor → residual_block1
            (0, 5),   # feature_extractor → attention_module
            (0, 6),   # feature_extractor → spatial_reducer
            
            # Parallel processing paths
            (1, 8),   # parallel_conv1 → feature_merger
            (2, 8),   # parallel_conv2 → feature_merger
            (3, 8),   # residual_block1 → feature_merger
            (6, 8),   # spatial_reducer → feature_merger
            
            # Skip connections và residual paths
            (0, 7),   # feature_extractor → skip_adapter1 (skip connection)
            (7, 4),   # skip_adapter1 → residual_block2
            (3, 4),   # residual_block1 → residual_block2
            
            # Attention mechanism
            (5, 9),   # attention_module → multi_input_module
            (8, 9),   # feature_merger → multi_input_module
            (4, 9),   # residual_block2 → multi_input_module
            
            # Multiple pathways to classifier
            (9, 10),  # multi_input_module → complex_classifier
            (8, 11),  # feature_merger → final_merger
            (4, 11),  # residual_block2 → final_merger
            (11, 10), # final_merger → complex_classifier
            
            # Additional cross connections
            (1, 3),   # parallel_conv1 → residual_block1
            (2, 4),   # parallel_conv2 → residual_block2
            (5, 8),   # attention_module → feature_merger
        ]
    )

    return complex_blueprint, models

def analyze_blueprint_complexity(blueprint):
    """
    Phân tích độ phức tạp của blueprint
    """
    print("\n📊 PHÂN TÍCH ĐỘ PHỨC TẠP BLUEPRINT")
    print("=" * 50)
    
    # Thống kê các loại kết nối
    incoming_edges = {}
    outgoing_edges = {}
    
    for src, dst in blueprint.edges:
        outgoing_edges[src] = outgoing_edges.get(src, 0) + 1
        incoming_edges[dst] = incoming_edges.get(dst, 0) + 1
    
    print("📈 Số lượng module:", len(blueprint.module_ids))
    print("🔗 Tổng số kết nối:", len(blueprint.edges))
    print("🔄 Số module không có input (từ x):", sum(1 for i in range(len(blueprint.module_ids)) if i not in incoming_edges))
    print("🎯 Số module không có output:", sum(1 for i in range(len(blueprint.module_ids)) if i not in outgoing_edges))
    
    print("\n🔀 PHÂN LOẠI KẾT NỐI:")
    multi_input_modules = [i for i, count in incoming_edges.items() if count > 1]
    multi_output_modules = [i for i, count in outgoing_edges.items() if count > 1]
    
    print(f"  • Module nhận nhiều input: {len(multi_input_modules)}")
    for mod_idx in multi_input_modules:
        print(f"    - Module {mod_idx}: {incoming_edges[mod_idx]} inputs")
    
    print(f"  • Module có nhiều output: {len(multi_output_modules)}")
    for mod_idx in multi_output_modules:
        print(f"    - Module {mod_idx}: {outgoing_edges[mod_idx]} outputs")
    
    # Phân tích graph complexity
    max_fan_in = max(incoming_edges.values()) if incoming_edges else 0
    max_fan_out = max(outgoing_edges.values()) if outgoing_edges else 0
    
    print(f"\n📐 ĐỘ PHỨC TẠP:")
    print(f"  • Fan-in lớn nhất: {max_fan_in}")
    print(f"  • Fan-out lớn nhất: {max_fan_out}")
    print(f"  • Số skip connections: {len([e for e in blueprint.edges if e[1] - e[0] > 1])}")
    print(f"  • Số cross connections: {len([e for e in blueprint.edges if abs(e[1] - e[0]) > 2])}")

def generate_complex_blueprint_code():
    """
    Generate code cho blueprint phức tạp (chỉ để kiểm tra, không chạy)
    """
    blueprint, models = create_complex_blueprint_demo()
    
    # Mock module loader
    def mock_module_loader(module_id):
        return models.get(module_id, Model("DEFAULT", "identity", [nn.Identity()]))
    print("model 1:", mock_module_loader("feature_extractor").layer_list)
    
    print("\n🔧 GENERATING COMPLEX BLUEPRINT CODE")
    print("=" * 60)
    
    try:
        code = blueprint.to_code(mock_module_loader)
        
        # Lưu code
        filename = f"{blueprint.ID}.py"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(code)
        print(f"✅ Code saved: {filename}")
        
        # Phân tích code được generate
        analyze_generated_code(code)
        
    except Exception as e:
        print(f"❌ Error generating code: {e}")
        return None
    
    return blueprint, code

def analyze_generated_code(code):
    """
    Phân tích code được generate
    """
    print("\n🔍 PHÂN TÍCH CODE GENERATED")
    print("=" * 40)
    
    lines = code.split('\n')
    
    # Đếm các thành phần
    num_modules = len([l for l in lines if 'self.module_' in l and '=' in l])
    num_adapters = len([l for l in lines if 'adapter' in l and 'self.' in l and '=' in l])
    num_input_adapters = len([l for l in lines if 'input_adapter' in l])
    num_single_adapters = len([l for l in lines if 'single_' in l and 'adapter' in l])
    num_forward_ops = len([l for l in lines if 'outputs[' in l and '] =' in l])
    
    print(f"📦 Số lượng module: {num_modules}")
    print(f"🔌 Tổng số adapter: {num_adapters}")
    print(f"  • Input adapters: {num_input_adapters}")
    print(f"  • Single connection adapters: {num_single_adapters}")
    print(f"  • Internal adapters: {num_adapters - num_input_adapters - num_single_adapters}")
    print(f"⚡ Số operations trong forward: {num_forward_ops}")
    
    # Extract adapter types
    adapter_types = {}
    for line in lines:
        if 'adapter' in line and 'nn.' in line:
            if 'Conv2d' in line:
                adapter_types['Conv2d'] = adapter_types.get('Conv2d', 0) + 1
            elif 'Linear' in line:
                adapter_types['Linear'] = adapter_types.get('Linear', 0) + 1
            elif 'Flatten' in line:
                adapter_types['Flatten'] = adapter_types.get('Flatten', 0) + 1
            elif 'Sequential' in line:
                adapter_types['Sequential'] = adapter_types.get('Sequential', 0) + 1
    
    print(f"🎛️  Loại adapter được sử dụng:")
    for adapter_type, count in adapter_types.items():
        print(f"    - {adapter_type}: {count}")

def visualize_blueprint_structure(blueprint):
    """
    Visualize cấu trúc blueprint (dạng text)
    """
    print("\n🎨 VISUALIZE BLUEPRINT STRUCTURE")
    print("=" * 50)
    
    # Tạo simple visualization
    layers = {}
    for src, dst in blueprint.edges:
        if src not in layers:
            layers[src] = []
        layers[src].append(dst)
    
    print("Graph Structure:")
    for src in sorted(layers.keys()):
        connections = " → ".join([f"M{d}" for d in sorted(layers[src])])
        print(f"  M{src} → {connections}")
    
    print("\nData Flow Patterns:")
    print("  🎯 Multiple Inputs: M8, M9 nhận từ nhiều sources")
    print("  🔄 Skip Connections: M0 → M7 → M4 (bypass M3)")
    print("  📊 Parallel Processing: M1, M2, M3 chạy song song")
    print("  🎭 Cross Connections: M1→M3, M2→M4, M5→M8")
    print("  🌐 Multiple Outputs: M0 feed đến 5 modules khác nhau")

def create_architecture_summary():
    """
    Tạo summary về kiến trúc
    """
    print("\n🏗️  KIẾN TRÚC TỔNG QUAN")
    print("=" * 40)
    
    architecture_features = [
        "🎯 Multi-input modules với shape khác nhau",
        "🔄 Residual connections với skip connections", 
        "📊 Parallel processing paths",
        "🎭 Cross-layer connections",
        "🌐 Multiple direct inputs từ x",
        "🔀 Feature fusion tại multiple points",
        "📐 Spatial dimension changes",
        "🎛️ Channel dimension changes", 
        "⚡ Mixed conv/linear operations",
        "🔗 Complex branching và merging"
    ]
    
    print("Tính năng kiến trúc được demo:")
    for feature in architecture_features:
        print(f"  • {feature}")

# Chạy demo
if __name__ == "__main__":
    print("🧪 COMPLEX BLUEPRINT DEMO - FOR ANALYSIS ONLY")
    print("🚫 THIS IS FOR MODEL INSPECTION, NOT EXECUTION")
    print("=" * 70)
    
    # Tạo và phân tích blueprint phức tạp
    blueprint, models = create_complex_blueprint_demo()
    
    # Phân tích độ phức tạp
    analyze_blueprint_complexity(blueprint)
    
    # Visualize structure
    visualize_blueprint_structure(blueprint)
    
    # Architecture summary
    create_architecture_summary()
    
    # Generate code (chỉ để kiểm tra)
    print("\n" + "🛠️  GENERATING CODE (FOR INSPECTION ONLY)".center(60, "="))
    result = generate_complex_blueprint_code()
    
    if result:
        blueprint, code = result
        print(f"\n🎉 DEMO HOÀN THÀNH!")
        print(f"📁 File: {blueprint.ID}.py")
        print(f"🔢 Tổng modules: {len(blueprint.module_ids)}")
        print(f"🔗 Tổng connections: {len(blueprint.edges)}")
        print(f"🚨 LƯU Ý: Code được tạo để KIỂM TRA KIẾN TRÚC, không chạy thử!")
    else:
        print("\n❌ Có lỗi khi generate code")