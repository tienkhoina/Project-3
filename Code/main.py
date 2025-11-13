import torch
from abc import ABC, abstractmethod
from torch import nn, optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import random

# ======= Abstract base classes =======
class ModelEvaluation(ABC):
    def __init__(self, model: nn.Module, device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.model = model.to(self.device)
        # Compute number of parameters (trainable)
        self.num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.fitness = 0.0  # Fitness can be accuracy or any other metric to maximize
        self.num_epochs_trained = 0

    @abstractmethod
    def evaluate(self, train_loader, val_loader, criterion=None, optimizer=None, device=None):
        pass

    def compare(self, other):
        # Pareto dominance: self dominates other if
        # self.fitness >= other.fitness AND self.num_params <= other.num_params
        # with at least one strict
        better_in_all = (self.fitness >= other.fitness and self.num_params <= other.num_params)
        better_in_at_least_one = (self.fitness > other.fitness or self.num_params < other.num_params)
        return better_in_all and better_in_at_least_one

    @abstractmethod
    def train_one_epoch(self, train_loader, criterion=None, optimizer=None, device=None):
        pass

    @abstractmethod
    def save_model(self, path, epoch):
        pass

    @abstractmethod
    def load_model(self, path, epoch):
        pass


class MOEA_NASearchSpace(ABC):
    def __init__(self, population_size=5, train_loader=None, val_loader=None, criterion=None, optimizer=None, device=None):
        self.population_size = population_size
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.population: list[tuple] = []
        self.architecture_history = set()

    @abstractmethod
    def encoding_model(self, model: ModelEvaluation):
        pass

    @abstractmethod
    def hash_encoding(self, encoding) -> str:
        pass

    @abstractmethod
    def decoding_model(self, encoding) -> ModelEvaluation:
        pass

    @abstractmethod
    def crossover(self, parent1_encoding, parent2_encoding) -> tuple:
        pass

    @abstractmethod
    def mutation(self, encoding, mutate_rate) -> list:
        pass

    @abstractmethod
    def generate_random_encoding(self):
        pass

    def initialize_population(self, num_epochs_per_model):
        # If there are existing models, finish training them up to num_epochs_per_model
        for enc, model in list(self.population):
            if model.num_epochs_trained < num_epochs_per_model:
                for _ in range(num_epochs_per_model - model.num_epochs_trained):
                    model.train_one_epoch(self.train_loader, self.criterion, self.optimizer, self.device)
                model.evaluate(self.train_loader, self.val_loader, self.criterion, self.optimizer, self.device)
                self.architecture_history.add(self.hash_encoding(enc))

        # Fill until population_size
        while len(self.population) < self.population_size:
            encoding = self.generate_random_encoding()
            if str(encoding) in self.architecture_history:
                continue
            model_eval = self.decoding_model(encoding)  # should return an instance of ModelEvaluation
            for _ in range(num_epochs_per_model):
                model_eval.train_one_epoch(self.train_loader, self.criterion, None, self.device)
            model_eval.evaluate(self.train_loader, self.val_loader, self.criterion, None, self.device)

            # move model to cpu to free gpu memory if needed (best-effort)
            try:
                model_eval.model.to("cpu")
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self.population.append((encoding, model_eval))
            self.architecture_history.add(str(encoding))

    def uniformity_epochs(self, num_epochs_per_model):
        for enc, model in self.population:
            if model.num_epochs_trained < num_epochs_per_model:
                for _ in range(num_epochs_per_model - model.num_epochs_trained):
                    model.train_one_epoch(self.train_loader, self.criterion, None, self.device)
                model.evaluate(self.train_loader, self.val_loader, self.criterion, None, self.device)

    def non_dominated_sorting(self, population):
        fronts = []
        S = {}
        n = {}
        rank = {}

        for p in population:
            key_p = self.hash_encoding(p[0])
            S[key_p] = []
            n[key_p] = 0

        for p in population:
            key_p = self.hash_encoding(p[0])
            for q in population:
                key_q = self.hash_encoding(q[0])
                if key_p == key_q:
                    continue
                if p[1].compare(q[1]):
                    S[key_p].append(q)
                elif q[1].compare(p[1]):
                    n[key_p] += 1

        for p in population:
            key_p = self.hash_encoding(p[0])
            if n[key_p] == 0:
                rank[key_p] = 0
                if len(fronts) == 0:
                    fronts.append([])
                fronts[0].append(p)

        i = 0
        while i < len(fronts):
            next_front = []
            for p in fronts[i]:
                key_p = self.hash_encoding(p[0])
                for q in S[key_p]:
                    key_q = self.hash_encoding(q[0])
                    n[key_q] -= 1
                    if n[key_q] == 0:
                        rank[key_q] = i + 1
                        next_front.append(q)
            if next_front:
                fronts.append(next_front)
            i += 1

        sorted_population = []
        for front in fronts:
            sorted_population.extend(front)
        return sorted_population

    def tournament_selection(self, tournament_size=3):
        import random
        tournament = random.sample(self.population, min(tournament_size, len(self.population)))
        # want highest fitness, and for equal fitness prefer smaller num_params
        tournament.sort(key=lambda x: (x[1].fitness, -x[1].num_params), reverse=True)
        return tournament[0]

    def NSGA_II(self, n_generations, num_epochs_per_model, mutate_rate=0.1):
        for gen in range(n_generations):
            print(f"Generation {gen+1}/{n_generations}")
            offspring = []
            while len(offspring) < self.population_size:
                parent1 = self.tournament_selection()
                parent2 = self.tournament_selection()
                child_enc1, child_enc2 = self.crossover(parent1[0], parent2[0])
                child_enc1 = self.mutation(child_enc1, mutate_rate)
                child_enc2 = self.mutation(child_enc2, mutate_rate)

                new_children = []
                if str(child_enc1) not in self.architecture_history:
                    child_model1 = self.decoding_model(child_enc1)
                    for _ in range(num_epochs_per_model):
                        child_model1.train_one_epoch(self.train_loader, self.criterion, None, self.device)
                    child_model1.evaluate(self.train_loader, self.val_loader, self.criterion, None, self.device)
                    new_children.append((child_enc1, child_model1))
                    self.architecture_history.add(str(child_enc1))

                if len(offspring) + len(new_children) < self.population_size and str(child_enc2) not in self.architecture_history:
                    child_model2 = self.decoding_model(child_enc2)
                    for _ in range(num_epochs_per_model):
                        child_model2.train_one_epoch(self.train_loader, self.criterion, None, self.device)
                    child_model2.evaluate(self.train_loader, self.val_loader, self.criterion, None, self.device)
                    new_children.append((child_enc2, child_model2))
                    self.architecture_history.add(str(child_enc2))

                offspring.extend(new_children)

            combined_population = self.population + offspring
            self.population = self.non_dominated_sorting(combined_population)[:self.population_size]

    def get_pareto_front(self):
        fronts = []
        S = {}
        n = {}
        rank = {}

        for p in self.population:
            key_p = self.hash_encoding(p[0])
            S[key_p] = []
            n[key_p] = 0
            for q in self.population:
                key_q = self.hash_encoding(q[0])
                if key_p == key_q:
                    continue
                if p[1].compare(q[1]):
                    S[key_p].append(q)
                elif q[1].compare(p[1]):
                    n[key_p] += 1
            if n[key_p] == 0:
                rank[key_p] = 0
                if len(fronts) == 0:
                    fronts.append([])
                fronts[0].append(p)

        if not fronts:
            return []

        for model in fronts[0]:
            print(f"Model_encode: {self.hash_encoding(model[0])} Fitness: {model[1].fitness}, Num Params: {model[1].num_params}")