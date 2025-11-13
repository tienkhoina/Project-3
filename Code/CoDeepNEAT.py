import copy
import random
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Optional


# ---------------------------
# 1) Representation (Genomes)
# ---------------------------


class ModuleGenome:
    """Biểu diễn 1 module (một block nhỏ).
    Đơn giản hóa: module là danh sách các layer biểu diễn bằng dict.
    Bạn có thể mở rộng thành DAG nội bộ.
    """
    def __init__(self, nodes: Optional[List[Dict[str, Any]]] = None, id: Optional[str] = None):
        self.id = id or str(uuid.uuid4())
        # nodes: list of layer specs, ví dụ {"type": "Conv2d", "filters": 64, ...}
        self.nodes = nodes if nodes is not None else self.random_nodes()
        self.fitness_scores: List[float] = []


    def random_nodes(self) -> List[Dict[str, Any]]:
    # Tạo module ngẫu nhiên cơ bản (ví dụ cho CNN)
        conv_filters = random.choice([16, 32, 64, 128])
        kernel = random.choice([1, 3, 5])
        return [
        {"type": "Conv2d", "filters": conv_filters, "kernel": kernel},
        {"type": "BatchNorm"},
        {"type": "ReLU"},
        {"type": "MaxPool", "kernel": 2}
        ]


    def mutate(self, prob: float = 0.2):
        """Mutate hyperparameters của module.
        Có thể: thay đổi filters, kernel, thêm/bớt layer, thay đổi loại activation.
        """
        if random.random() < prob:
        # Chọn 1 node Conv2d để thay đổi
            convs = [n for n in self.nodes if n.get("type") == "Conv2d"]
            if convs:
                n = random.choice(convs)
                n['filters'] = random.choice([16, 32, 64, 128])
                n['kernel'] = random.choice([1, 3, 5])
            # Thêm/bớt node
        if random.random() < prob * 0.3:
            if random.random() < 0.5 and len(self.nodes) > 1:
            # remove random non-input node
                idx = random.randrange(len(self.nodes))
                self.nodes.pop(idx)
        else:
            # add ReLU or Dropout
            newnode = random.choice([
            {"type": "ReLU"}, {"type": "Dropout", "p": 0.5}
            ])
            self.nodes.insert(random.randrange(len(self.nodes)+1), newnode)


    @staticmethod
    def crossover(a: 'ModuleGenome', b: 'ModuleGenome') -> 'ModuleGenome':
        """Crossover đơn giản: nối nửa đầu của a + nửa sau của b (hoặc ngẫu nhiên ghép list).
        NEAT-style crossover phức tạp hơn với innovation numbers.
        """
        nodes = []
        a_mid = len(a.nodes) // 2
        b_mid = len(b.nodes) // 2
        nodes = a.nodes[:a_mid] + b.nodes[b_mid:]
        child = ModuleGenome(nodes=copy.deepcopy(nodes))
        return child


    def add_fitness(self, f: float):
        self.fitness_scores.append(f)


    def get_fitness(self) -> float:
        return sum(self.fitness_scores) / len(self.fitness_scores) if self.fitness_scores else 0.0
    
    def reset_fitness(self):
        self.fitness_scores = []

class BlueprintGenome:
    """Blueprint là DAG ở mức block: nodes trỏ tới module IDs (hoặc species labels).
    Ở triển khai giản lược, ta dùng list of module IDs biểu diễn chuỗi.
    """
    def __init__(self, slots: Optional[List[str]] = None, id: Optional[str] = None):
        self.id = id or str(uuid.uuid4())
        # slots: danh sách module IDs (tham chiếu tới module genome trong population)
        # Thực tế blueprint có thể là DAG với edges; để đơn giản ta dùng chuỗi tuyến tính
        self.slots = slots if slots is not None else self.random_slots()
        self.fitness_scores: List[float] = []


    def random_slots(self, length_range: Tuple[int, int] = (2, 6)) -> List[str]:
        # slots chứa "species labels" chứ không phải ID cụ thể. Tại đây ta để placeholder 'ANY'.
        L = random.randint(*length_range)
        return ["ANY" for _ in range(L)]


    def mutate(self, prob: float = 0.2, module_ids: Optional[List[str]] = None):
        # Thay module reference tại 1 slot
        if random.random() < prob:
            i = random.randrange(len(self.slots))
        if module_ids:
            self.slots[i] = random.choice(module_ids)
        else:
        # đánh dấu như 'ANY' (sau khi assign sẽ được cụ thể hoá)
            self.slots[i] = "ANY"
        # Thêm/bớt slot
        if random.random() < prob * 0.3:
        if random.random() < 0.5 and len(self.slots) > 1:
        idx = random.randrange(len(self.slots))
        self.slots.pop(idx)
        else:
        self.slots.insert(random.randrange(len(self.slots)+1), "ANY")


    @staticmethod
    def crossover(a: 'BlueprintGenome', b: 'BlueprintGenome') -> 'BlueprintGenome':
    # Single-point crossover on slots list
    if not a.slots or not b.slots:
    return copy.deepcopy(a)
    cut_a = random.randint(0, len(a.slots))
    cut_b = random.randint(0, len(b.slots))
    slots = a.slots[:cut_a] + b.slots[cut_b:]
    return BlueprintGenome(slots=copy.deepcopy(slots))


    def add_fitness(self, f: float):
    self.fitness_scores.append(f)


    def get_fitness(self) -> float:
    return sum(self.fitness_scores) / len(self.fitness_scores) if self.fitness_scores else 0.0


    def reset_fitness(self):
    self.fitness_scores = []

if __name__ == "__main__":
    # Test ModuleGenome
    m1 = ModuleGenome()
    m2 = ModuleGenome()
    m3 = ModuleGenome(nodes = [
        {"type": "Conv2d", "filters": 32, "kernel": 3},
        {"type": "ReLU"},
        {"type": "Conv2d", "filters": 64, "kernel": 3},
        {"type": "ReLU"},
        {"type": "MaxPool", "kernel": 2}
    ])
    print("Module 1:", m1.nodes)
    print("Module 2:", m2.nodes)
    child = ModuleGenome.crossover(m1, m3)
    print(child.id,"Child Module:", child.nodes)
    m1.mutate()
    print("Mutated Module 1:", m1.nodes)