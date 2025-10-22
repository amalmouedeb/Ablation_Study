import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from geopy.distance import geodesic
import warnings
warnings.filterwarnings('ignore')
import joblib
from datetime import datetime
import json
import os
import random
from scipy.spatial.distance import directed_hausdorff
from scipy.spatial.distance import euclidean
from sklearn.metrics import r2_score
from scipy import stats
from scipy.stats import kstest, shapiro, chi2, chisquare, norm

# Configuration
SEQUENCE_LENGTH = 50
BATCH_SIZE = 32
EPOCHS = 100
HIDDEN_SIZE = 128
NUM_MAPS = 20

# Paramètres de l'algorithme génétique
GA_POPULATION_SIZE = 5
GA_GENERATIONS = 3
GA_MUTATION_RATE = 0.1
GA_CROSSOVER_RATE = 0.8

# Configuration de l'ablation study
ABLATION_MODES = {
    'BiLSTM-GA-Attn': {'use_bidirectional': True, 'use_attention': True, 'use_ga_optimization': True},
    'BiLSTM-Attn': {'use_bidirectional': True, 'use_attention': True, 'use_ga_optimization': False},
    'LSTM-GA-Attn': {'use_bidirectional': False, 'use_attention': True, 'use_ga_optimization': True},
    'BiLSTM-GA': {'use_bidirectional': True, 'use_attention': False, 'use_ga_optimization': True},
    'LSTM': {'use_bidirectional': False, 'use_attention': False, 'use_ga_optimization': False}
}

class GeneticAlgorithmOptimizer:
    def __init__(self, population_size=GA_POPULATION_SIZE, generations=GA_GENERATIONS,
                 mutation_rate=GA_MUTATION_RATE, crossover_rate=GA_CROSSOVER_RATE):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

        self.param_space = {
            'hidden_size': [64, 128, 256],
            'num_layers': [1, 2, 3],
            'dropout': [0.1, 0.2, 0.3, 0.4, 0.5],
            'learning_rate': [0.0001, 0.0005, 0.001, 0.005],
            'weight_decay': [1e-6, 1e-5, 1e-4],
            'batch_size': [16, 32, 64]
        }

        self.best_individual = None
        self.best_fitness = float('inf')

    def create_individual(self):
        individual = {}
        for param, values in self.param_space.items():
            individual[param] = random.choice(values)
        return individual

    def create_population(self):
        return [self.create_individual() for _ in range(self.population_size)]

    def evaluate_fitness(self, individual, X_train, X_test, y_train, y_test, mask_train, mask_test):
        try:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

            train_dataset = AISDataset(X_train, y_train, mask_train)
            test_dataset = AISDataset(X_test, y_test, mask_test)

            train_loader = DataLoader(train_dataset, batch_size=individual['batch_size'], shuffle=True)
            val_loader = DataLoader(test_dataset, batch_size=individual['batch_size'], shuffle=False)

            model = BiLSTMTrajectoryReconstructor(
                input_size=4,
                hidden_size=individual['hidden_size'],
                num_layers=individual['num_layers'],
                output_size=4,
                dropout=individual['dropout']
            ).to(device)

            criterion = nn.MSELoss()
            optimizer = optim.Adam(
                model.parameters(),
                lr=individual['learning_rate'],
                weight_decay=individual['weight_decay']
            )

            # Entraînement rapide
            model.train()
            for epoch in range(3):
                for sequences, targets, masks in train_loader:
                    sequences, targets, masks = sequences.to(device), targets.to(device), masks.to(device)
                    optimizer.zero_grad()
                    outputs, _ = model(sequences, masks)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for sequences, targets, masks in val_loader:
                    sequences, targets, masks = sequences.to(device), targets.to(device), masks.to(device)
                    outputs, _ = model(sequences, masks)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()

            val_loss /= len(val_loader)
            complexity_penalty = individual['hidden_size'] * individual['num_layers'] * 0.001
            return val_loss + complexity_penalty

        except Exception as e:
            print(f"❌ Erreur évaluation fitness: {e}")
            return float('inf')

    def crossover(self, parent1, parent2):
        if random.random() < self.crossover_rate:
            child = {}
            for param in self.param_space.keys():
                child[param] = random.choice([parent1[param], parent2[param]])
            return child
        return parent1.copy()

    def mutate(self, individual):
        mutated = individual.copy()
        for param in self.param_space.keys():
            if random.random() < self.mutation_rate:
                mutated[param] = random.choice(self.param_space[param])
        return mutated

    def select_parents(self, population, fitness_scores):
        parents = []
        for _ in range(self.population_size):
            contestants = random.sample(range(len(population)), 3)
            winner_idx = contestants[np.argmin([fitness_scores[i] for i in contestants])]
            parents.append(population[winner_idx])
        return parents

    def optimize(self, X_train, X_test, y_train, y_test, mask_train, mask_test):
        print("🧬 OPTIMISATION PAR ALGORITHME GÉNÉTIQUE")
        population = self.create_population()

        for generation in range(self.generations):
            print(f"🧬 Génération {generation + 1}/{self.generations}")

            fitness_scores = []
            for i, individual in enumerate(population):
                print(f"  Évaluation individu {i+1}/{self.population_size}...")
                fitness = self.evaluate_fitness(individual, X_train, X_test, y_train, y_test, mask_train, mask_test)
                fitness_scores.append(fitness)
                print(f"  Fitness: {fitness:.6f}")

            best_gen_idx = np.argmin(fitness_scores)
            if fitness_scores[best_gen_idx] < self.best_fitness:
                self.best_fitness = fitness_scores[best_gen_idx]
                self.best_individual = population[best_gen_idx].copy()

            parents = self.select_parents(population, fitness_scores)
            new_population = []

            for i in range(0, self.population_size, 2):
                parent1, parent2 = parents[i], parents[(i + 1) % self.population_size]
                child1 = self.mutate(self.crossover(parent1, parent2))
                child2 = self.mutate(self.crossover(parent2, parent1))
                new_population.extend([child1, child2])

            if self.best_individual:
                new_population[0] = self.best_individual.copy()
            population = new_population[:self.population_size]

            print(f"🎯 Meilleure fitness génération {generation + 1}: {self.best_fitness:.6f}")

        print(f"✅ OPTIMISATION TERMINÉE - Fitness: {self.best_fitness:.6f}")
        print(f"🎯 Meilleure configuration: {self.best_individual}")
        return self.best_individual

class AISDataset(Dataset):
    def __init__(self, sequences, targets, masks):
        self.sequences = sequences
        self.targets = targets
        self.masks = masks

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.sequences[idx]),
            torch.FloatTensor(self.targets[idx]),
            torch.FloatTensor(self.masks[idx])
        )

class BiLSTMTrajectoryReconstructor(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=2, output_size=4, dropout=0.3):
        super(BiLSTMTrajectoryReconstructor, self).__init__()

        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        self.relu = nn.ReLU()

    def forward(self, x, mask=None):
        lstm_out, (hidden, cell) = self.bilstm(x)
        lstm_out = self.layer_norm(lstm_out)

        attn_out, attn_weights = self.attention(
            lstm_out, lstm_out, lstm_out,
            key_padding_mask=mask if mask is not None else None
        )

        last_output = attn_out[:, -1, :]
        x = self.relu(self.fc1(last_output))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x, attn_weights

class AblationBiLSTMTrajectoryReconstructor(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=2, output_size=4,
                 dropout=0.3, use_attention=True, use_bidirectional=True):
        super(AblationBiLSTMTrajectoryReconstructor, self).__init__()

        self.use_attention = use_attention
        self.use_bidirectional = use_bidirectional

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=use_bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )

        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_size * (2 if use_bidirectional else 1),
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
            self.layer_norm = nn.LayerNorm(hidden_size * (2 if use_bidirectional else 1))

        lstm_output_size = hidden_size * (2 if use_bidirectional else 1)
        self.fc1 = nn.Linear(lstm_output_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x, mask=None):
        lstm_out, (hidden, cell) = self.lstm(x)

        if self.use_attention:
            lstm_out = self.layer_norm(lstm_out)
            attn_out, attn_weights = self.attention(
                lstm_out, lstm_out, lstm_out,
                key_padding_mask=mask if mask is not None else None
            )
            last_output = attn_out[:, -1, :]
        else:
            if self.use_bidirectional:
                last_forward = hidden[-2, :, :]
                last_backward = hidden[-1, :, :]
                last_output = torch.cat((last_forward, last_backward), dim=1)
            else:
                last_output = hidden[-1, :, :]

        x = self.relu(self.fc1(last_output))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        attn_weights = None if not self.use_attention else attn_weights
        return x, attn_weights

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calcule la distance de Haversine entre deux points en mètres"""
    R = 6371000
    lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
    dlat, dlon = lat2_rad - lat1_rad, lon2_rad - lon1_rad
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

def frechet_distance(p, q):
    """Distance de Fréchet version itérative"""
    n, m = len(p), len(q)
    if n == 0 or m == 0 or n > 500 or m > 500:
        return float('inf')

    ca = np.full((n, m), -1.0)
    ca[0, 0] = euclidean(p[0], q[0])

    for i in range(1, n):
        ca[i, 0] = max(ca[i-1, 0], euclidean(p[i], q[0]))
    for j in range(1, m):
        ca[0, j] = max(ca[0, j-1], euclidean(p[0], q[j]))
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(min(ca[i-1, j], ca[i-1, j-1], ca[i, j-1]), euclidean(p[i], q[j]))

    return ca[n-1, m-1]

def hausdorff_distance(p, q):
    """Distance de Hausdorff"""
    try:
        return max(directed_hausdorff(p, q)[0], directed_hausdorff(q, p)[0])
    except:
        return float('inf')

def dtw_distance(p, q):
    """Distance DTW version optimisée"""
    n, m = len(p), len(q)
    if n == 0 or m == 0:
        return float('inf')

    if n > 500 or m > 500:
        p, q = p[::max(1, n//200)], q[::max(1, m//200)]
        n, m = len(p), len(q)

    dtw_matrix = np.full((n+1, m+1), float('inf'))
    dtw_matrix[0, 0] = 0

    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = euclidean(p[i-1], q[j-1])
            dtw_matrix[i, j] = cost + min(dtw_matrix[i-1, j], dtw_matrix[i, j-1], dtw_matrix[i-1, j-1])

    return dtw_matrix[n, m]

def normalize_metric(value, max_value):
    """Normalise une métrique entre 0 et 1"""
    if value == float('inf') or value == float('-inf'):
        return 1.0
    return min(value / max_value, 1.0)

def perform_statistical_tests(errors_list, test_name="Erreurs de reconstruction"):
    """Effectue les tests statistiques de normalité"""
    if len(errors_list) < 3:
        return {
            'mean': np.nan, 'std': np.nan,
            'ks_stat': np.nan, 'ks_pvalue': np.nan,
            'sw_stat': np.nan, 'sw_pvalue': np.nan,
            'chi2_stat': np.nan, 'chi2_pvalue': np.nan,
            'gaussian_fit': False
        }

    errors = np.array(errors_list)
    mean = np.mean(errors)
    std = np.std(errors)

    # Test de Kolmogorov-Smirnov
    try:
        ks_stat, ks_pvalue = kstest(errors, 'norm', args=(mean, std))
    except:
        ks_stat, ks_pvalue = np.nan, np.nan

    # Test de Shapiro-Wilk (limité à 5000 échantillons)
    try:
        sw_stat, sw_pvalue = shapiro(errors[:min(5000, len(errors))])
    except:
        sw_stat, sw_pvalue = np.nan, np.nan

    # Test du Chi-carré pour la normalité
    try:
        # Créer des bins pour le test chi2
        hist, bin_edges = np.histogram(errors, bins='auto', density=True)
        expected = norm.pdf((bin_edges[:-1] + bin_edges[1:]) / 2, mean, std)
        expected = expected / np.sum(expected) * np.sum(hist)

        # Éviter les bins vides
        valid_bins = (hist > 0) & (expected > 0)
        if np.sum(valid_bins) > 1:
            chi2_stat, chi2_pvalue = chisquare(hist[valid_bins], expected[valid_bins])
        else:
            chi2_stat, chi2_pvalue = np.nan, np.nan
    except:
        chi2_stat, chi2_pvalue = np.nan, np.nan

    # Déterminer si la distribution suit une loi normale
    gaussian_fit = (
        not np.isnan(ks_pvalue) and ks_pvalue > 0.05 and
        not np.isnan(sw_pvalue) and sw_pvalue > 0.05
    )

    return {
        'mean': mean,
        'std': std,
        'ks_stat': ks_stat,
        'ks_pvalue': ks_pvalue,
        'sw_stat': sw_stat,
        'sw_pvalue': sw_pvalue,
        'chi2_stat': chi2_stat,
        'chi2_pvalue': chi2_pvalue,
        'gaussian_fit': gaussian_fit
    }

def prepare_bilstm_data_normalized(segments_df, sequence_length=50, test_size=0.2):
    """Prépare les données avec normalisation"""
    print("📊 Préparation des données...")

    all_sequences, all_targets, all_masks = [], [], []
    segment_scalers, segment_metadata = {}, {}

    for segment_id, segment_data in segments_df.groupby('SEGMENT_ID'):
        segment_data = segment_data.sort_values('UTC').reset_index(drop=True)

        if len(segment_data) < sequence_length + 1:
            continue

        lat_to_meters, lon_to_meters = 111320, 111320 * np.cos(np.radians(segment_data['LATITUDE'].mean()))
        lat_m = (segment_data['LATITUDE'] - segment_data['LATITUDE'].mean()) * lat_to_meters
        lon_m = (segment_data['LONGITUDE'] - segment_data['LONGITUDE'].mean()) * lon_to_meters

        segment_features = np.column_stack([
            lat_m.values,
            lon_m.values,
            segment_data['SOG'].values * 0.514444,
            segment_data['COG'].values
        ])

        segment_metadata[segment_id] = {
            'lat_mean': segment_data['LATITUDE'].mean(),
            'lon_mean': segment_data['LONGITUDE'].mean(),
            'lat_to_meters': lat_to_meters,
            'lon_to_meters': lon_to_meters
        }

        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(segment_features)
        segment_scalers[segment_id] = scaler

        for i in range(len(segment_data) - sequence_length):
            all_sequences.append(features_normalized[i:i + sequence_length])
            all_targets.append(features_normalized[i + sequence_length])
            all_masks.append(np.ones(sequence_length))

    sequences = np.array(all_sequences)
    targets = np.array(all_targets)
    masks = np.array(all_masks)

    print(f"✅ {len(sequences)} séquences créées")

    X_train, X_test, y_train, y_test, mask_train, mask_test = train_test_split(
        sequences, targets, masks, test_size=test_size, random_state=42
    )

    return (X_train, X_test, y_train, y_test, mask_train, mask_test,
            segment_scalers, segment_metadata)

def train_bilstm_model(X_train, X_test, y_train, y_test, mask_train, mask_test,
                      best_params=None, epochs=100):
    """Entraîne le modèle BiLSTM"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Utilisation de: {device}")

    if best_params is None:
        best_params = {
            'hidden_size': HIDDEN_SIZE, 'num_layers': 2, 'dropout': 0.3,
            'learning_rate': 0.001, 'weight_decay': 1e-5, 'batch_size': BATCH_SIZE
        }

    train_dataset = AISDataset(X_train, y_train, mask_train)
    test_dataset = AISDataset(X_test, y_test, mask_test)
    train_loader = DataLoader(train_dataset, batch_size=best_params['batch_size'], shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=best_params['batch_size'], shuffle=False)

    model = BiLSTMTrajectoryReconstructor(
        input_size=4,
        hidden_size=best_params['hidden_size'],
        num_layers=best_params['num_layers'],
        output_size=4,
        dropout=best_params['dropout']
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=best_params['learning_rate'], weight_decay=best_params['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    print("🚀 Début de l'entraînement...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for sequences, targets, masks in train_loader:
            sequences, targets, masks = sequences.to(device), targets.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs, _ = model(sequences, masks)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for sequences, targets, masks in val_loader:
                sequences, targets, masks = sequences.to(device), targets.to(device), masks.to(device)
                outputs, _ = model(sequences, masks)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if epoch % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_bilstm_model.pth')

    print(f"✅ Entraînement terminé - Meilleure val_loss: {best_val_loss:.6f}")
    return model, train_losses, val_losses

def train_ablation_model(X_train, X_test, y_train, y_test, mask_train, mask_test,
                        ablation_config, best_params=None, epochs=50):
    """Entraîne un modèle d'ablation"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Utilisation de: {device}")

    if not ablation_config['use_ga_optimization'] and best_params is None:
        best_params = {
            'hidden_size': HIDDEN_SIZE, 'num_layers': 2, 'dropout': 0.3,
            'learning_rate': 0.001, 'weight_decay': 1e-5, 'batch_size': BATCH_SIZE
        }

    train_dataset = AISDataset(X_train, y_train, mask_train)
    test_dataset = AISDataset(X_test, y_test, mask_test)
    train_loader = DataLoader(train_dataset, batch_size=best_params['batch_size'], shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=best_params['batch_size'], shuffle=False)

    model = AblationBiLSTMTrajectoryReconstructor(
        input_size=4,
        hidden_size=best_params['hidden_size'],
        num_layers=best_params['num_layers'],
        output_size=4,
        dropout=best_params['dropout'],
        use_attention=ablation_config['use_attention'],
        use_bidirectional=ablation_config['use_bidirectional']
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=best_params['learning_rate'], weight_decay=best_params['weight_decay'])

    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    print("🚀 Début de l'entraînement...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for sequences, targets, masks in train_loader:
            sequences, targets, masks = sequences.to(device), targets.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs, _ = model(sequences, masks)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for sequences, targets, masks in val_loader:
                sequences, targets, masks = sequences.to(device), targets.to(device), masks.to(device)
                outputs, _ = model(sequences, masks)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if epoch % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

    print(f"✅ Entraînement terminé - Val Loss finale: {val_loss:.6f}")
    return model, train_losses, val_losses

def create_artificial_gaps(segment_data, gap_start_ratio=0.3, gap_length_ratio=0.2):
    """Crée des gaps artificiels"""
    segment_data = segment_data.copy()
    n_points = len(segment_data)
    gap_start = int(n_points * gap_start_ratio)
    gap_length = int(n_points * gap_length_ratio)
    gap_end = min(gap_start + gap_length, n_points)

    segment_with_gaps = segment_data.copy()
    segment_with_gaps.loc[gap_start:gap_end, ['LATITUDE', 'LONGITUDE', 'SOG', 'COG']] = np.nan

    return segment_with_gaps, gap_start, gap_end

def reconstruct_gap_bidirectional(model, segment_data, segment_scalers, segment_metadata, sequence_length=50):
    """Reconstruction bidirectionnelle du gap"""
    device = next(model.parameters()).device
    segment_data = segment_data.sort_values('UTC').reset_index(drop=True)
    segment_id = segment_data['SEGMENT_ID'].iloc[0]

    if segment_id not in segment_scalers or segment_id not in segment_metadata:
        print(f"❌ Segment {segment_id} non trouvé dans les métadonnées")
        return None, 0, 0

    segment_with_gaps, gap_start, gap_end = create_artificial_gaps(segment_data)
    scaler, metadata = segment_scalers[segment_id], segment_metadata[segment_id]

    lat_m = (segment_with_gaps['LATITUDE'] - metadata['lat_mean']) * metadata['lat_to_meters']
    lon_m = (segment_with_gaps['LONGITUDE'] - metadata['lon_mean']) * metadata['lon_to_meters']
    sog_ms = segment_with_gaps['SOG'] * 0.514444

    features_with_gaps = np.column_stack([lat_m.values, lon_m.values, sog_ms.values, segment_with_gaps['COG'].values])
    features_filled = pd.DataFrame(features_with_gaps).interpolate(method='linear', limit_direction='both').values
    features_normalized = scaler.transform(features_filled)

    # Reconstruction avant → après
    forward_predictions = {}
    for i in range(gap_start, gap_end):
        if i < sequence_length:
            continue
        start_idx = max(0, i - sequence_length)
        input_sequence = features_normalized[start_idx:i]
        if len(input_sequence) < sequence_length:
            padding = np.zeros((sequence_length - len(input_sequence), 4))
            input_sequence = np.vstack([padding, input_sequence])

        input_tensor = torch.FloatTensor(input_sequence).unsqueeze(0).to(device)
        with torch.no_grad():
            predicted_normalized, _ = model(input_tensor)
            forward_predictions[i] = predicted_normalized.cpu().numpy()[0]

    # Reconstruction après → avant
    backward_predictions = {}
    segment_data_reversed = segment_data.iloc[::-1].reset_index(drop=True)
    gap_start_rev = len(segment_data) - gap_end - 1
    gap_end_rev = len(segment_data) - gap_start - 1

    lat_m_rev = (segment_data_reversed['LATITUDE'] - metadata['lat_mean']) * metadata['lat_to_meters']
    lon_m_rev = (segment_data_reversed['LONGITUDE'] - metadata['lon_mean']) * metadata['lon_to_meters']
    sog_ms_rev = segment_data_reversed['SOG'] * 0.514444

    features_reversed = np.column_stack([lat_m_rev.values, lon_m_rev.values, sog_ms_rev.values, segment_data_reversed['COG'].values])
    features_reversed[gap_start_rev:gap_end_rev] = np.nan
    features_reversed_filled = pd.DataFrame(features_reversed).interpolate(method='linear', limit_direction='both').values
    features_reversed_normalized = scaler.transform(features_reversed_filled)

    for i in range(gap_start_rev, gap_end_rev):
        if i < sequence_length:
            continue
        start_idx = max(0, i - sequence_length)
        input_sequence = features_reversed_normalized[start_idx:i]
        if len(input_sequence) < sequence_length:
            padding = np.zeros((sequence_length - len(input_sequence), 4))
            input_sequence = np.vstack([padding, input_sequence])

        input_tensor = torch.FloatTensor(input_sequence).unsqueeze(0).to(device)
        with torch.no_grad():
            predicted_normalized, _ = model(input_tensor)
            original_index = len(segment_data) - i - 1
            backward_predictions[original_index] = predicted_normalized.cpu().numpy()[0]

    # Fusion des prédictions
    for i in range(gap_start, gap_end):
        if i in forward_predictions and i in backward_predictions:
            forward_weight = (gap_end - i) / (gap_end - gap_start)
            backward_weight = (i - gap_start) / (gap_end - gap_start)

            if i - gap_start < 5:
                forward_weight, backward_weight = 0.2, 0.8
            elif gap_end - i < 5:
                forward_weight, backward_weight = 0.8, 0.2
            else:
                forward_weight, backward_weight = 0.5, 0.5

            fused_prediction = (forward_predictions[i] * forward_weight + backward_predictions[i] * backward_weight)
            features_normalized[i] = fused_prediction
        elif i in forward_predictions:
            features_normalized[i] = forward_predictions[i]
        elif i in backward_predictions:
            features_normalized[i] = backward_predictions[i]

    # Dénormalisation
    features_denormalized = scaler.inverse_transform(features_normalized)
    lat_reconstructed_deg = (features_denormalized[:, 0] / metadata['lat_to_meters']) + metadata['lat_mean']
    lon_reconstructed_deg = (features_denormalized[:, 1] / metadata['lon_to_meters']) + metadata['lon_mean']
    sog_reconstructed_kn = features_denormalized[:, 2] / 0.514444

    reconstructed_df = segment_data.copy()
    reconstructed_df['LATITUDE_RECONSTRUCTED'] = reconstructed_df['LATITUDE']
    reconstructed_df['LONGITUDE_RECONSTRUCTED'] = reconstructed_df['LONGITUDE']
    reconstructed_df['SOG_RECONSTRUCTED'] = reconstructed_df['SOG']
    reconstructed_df['COG_RECONSTRUCTED'] = reconstructed_df['COG']

    for i in range(gap_start, gap_end):
        if i < len(reconstructed_df):
            reconstructed_df.at[i, 'LATITUDE_RECONSTRUCTED'] = lat_reconstructed_deg[i]
            reconstructed_df.at[i, 'LONGITUDE_RECONSTRUCTED'] = lon_reconstructed_deg[i]
            reconstructed_df.at[i, 'SOG_RECONSTRUCTED'] = sog_reconstructed_kn[i]
            reconstructed_df.at[i, 'COG_RECONSTRUCTED'] = features_denormalized[i, 3]

    return reconstructed_df, gap_start, gap_end

def calculate_distance_meters(lat1, lon1, lat2, lon2):
    """Calcule la distance en mètres"""
    try:
        return geodesic((lat1, lon1), (lat2, lon2)).meters
    except:
        return float('inf')

def calculate_r2_score(original_df, reconstructed_df):
    """Calcule le R² pour les coordonnées reconstruites"""
    gap_indices = reconstructed_df[
        (reconstructed_df['LATITUDE_RECONSTRUCTED'] != reconstructed_df['LATITUDE']) |
        (reconstructed_df['LONGITUDE_RECONSTRUCTED'] != reconstructed_df['LONGITUDE'])
    ].index

    if len(gap_indices) == 0:
        return float('-inf')

    original_lats, reconstructed_lats = [], []
    original_lons, reconstructed_lons = [], []

    for idx in gap_indices:
        if idx < len(original_df):
            original_lats.append(original_df.iloc[idx]['LATITUDE'])
            original_lons.append(original_df.iloc[idx]['LONGITUDE'])
            reconstructed_lats.append(reconstructed_df.iloc[idx]['LATITUDE_RECONSTRUCTED'])
            reconstructed_lons.append(reconstructed_df.iloc[idx]['LONGITUDE_RECONSTRUCTED'])

    if len(original_lats) < 2:
        return float('-inf')

    r2_lat = r2_score(original_lats, reconstructed_lats)
    r2_lon = r2_score(original_lons, reconstructed_lons)

    return (r2_lat + r2_lon) / 2  # R² moyen

def evaluate_reconstruction_complete(original_df, reconstructed_df, segment_scalers, segment_metadata, segment_id):
    """Évalue la reconstruction avec métriques RMSE, R² et DTW uniquement"""
    errors = {}

    # Trouver les indices de reconstruction
    gap_indices = reconstructed_df[
        (reconstructed_df['LATITUDE_RECONSTRUCTED'] != reconstructed_df['LATITUDE']) |
        (reconstructed_df['LONGITUDE_RECONSTRUCTED'] != reconstructed_df['LONGITUDE'])
    ].index

    if len(gap_indices) == 0:
        return {'error': 'Aucun point reconstruit'}

    # Métriques de position - RMSE uniquement
    position_errors_m = []
    for idx in gap_indices:
        if idx < len(original_df):
            dist_m = calculate_distance_meters(
                original_df.iloc[idx]['LATITUDE'], original_df.iloc[idx]['LONGITUDE'],
                reconstructed_df.iloc[idx]['LATITUDE_RECONSTRUCTED'], reconstructed_df.iloc[idx]['LONGITUDE_RECONSTRUCTED']
            )
            if dist_m != float('inf'):
                position_errors_m.append(dist_m)

    if position_errors_m:
        errors['position_rmse_m'] = np.sqrt(np.mean(np.square(position_errors_m)))
        errors['position_rmse_norm'] = normalize_metric(errors['position_rmse_m'], 1500)
    else:
        errors['position_rmse_m'] = float('inf')
        errors['position_rmse_norm'] = 1.0

    # R² score
    r2_score_value = calculate_r2_score(original_df, reconstructed_df)
    errors['r2_score'] = r2_score_value
    errors['r2_norm'] = max(0, 1 - normalize_metric(1 - r2_score_value, 2)) if r2_score_value != float('-inf') else 0.0

    # DTW
    try:
        original_coords, reconstructed_coords = [], []
        for idx in gap_indices:
            if idx < len(original_df):
                original_coords.append([original_df.iloc[idx]['LATITUDE'], original_df.iloc[idx]['LONGITUDE']])
                reconstructed_coords.append([reconstructed_df.iloc[idx]['LATITUDE_RECONSTRUCTED'],
                                           reconstructed_df.iloc[idx]['LONGITUDE_RECONSTRUCTED']])

        if len(original_coords) > 1 and len(reconstructed_coords) > 1:
            # Limiter le nombre de points
            if len(original_coords) > 100:
                step = len(original_coords) // 50
                original_coords = original_coords[::step]
                reconstructed_coords = reconstructed_coords[::step]

            original_coords = np.array(original_coords)
            reconstructed_coords = np.array(reconstructed_coords)

            dtw = dtw_distance(original_coords, reconstructed_coords)
            errors['dtw_m'] = dtw
            errors['dtw_norm'] = normalize_metric(dtw, 2000)
        else:
            errors['dtw_m'] = float('inf')
            errors['dtw_norm'] = 1.0
    except Exception as e:
        print(f"⚠️  Erreur métrique DTW: {e}")
        errors['dtw_m'] = float('inf')
        errors['dtw_norm'] = 1.0

    errors['points_reconstruits'] = len(gap_indices)
    errors['segment_id'] = segment_id
    errors['position_errors'] = position_errors_m  # Stocker les erreurs brutes pour les tests statistiques

    return errors

def evaluate_ablation_model(model, segments_df, segment_scalers, segment_metadata, num_segments=10):
    """Évaluation pour ablation study"""
    evaluation_results = []
    all_segment_ids = segments_df['SEGMENT_ID'].unique()
    selected_segments = np.random.choice(all_segment_ids, size=min(num_segments, len(all_segment_ids)), replace=False)

    print(f"🔍 Évaluation sur {len(selected_segments)} segments...")

    for i, segment_id in enumerate(selected_segments):
        print(f"  Segment {i+1}/{len(selected_segments)}: {segment_id}")
        segment_data = segments_df[segments_df['SEGMENT_ID'] == segment_id]
        if len(segment_data) > SEQUENCE_LENGTH + 50:
            try:
                reconstructed_df, gap_start, gap_end = reconstruct_gap_bidirectional(
                    model, segment_data, segment_scalers, segment_metadata, SEQUENCE_LENGTH
                )
                if reconstructed_df is not None:
                    errors = evaluate_reconstruction_complete(
                        segment_data, reconstructed_df, segment_scalers, segment_metadata, segment_id
                    )
                    if 'error' not in errors:
                        evaluation_results.append(errors)
            except Exception as e:
                print(f"❌ Erreur évaluation segment {segment_id}: {e}")
                continue

    print(f"✅ Évaluation terminée: {len(evaluation_results)} segments valides")
    return evaluation_results

def run_ablation_study(segments_df, X_train, X_test, y_train, y_test, mask_train, mask_test,
                      segment_scalers, segment_metadata, main_model_evaluation=None):
    """Exécute l'étude d'ablation"""
    print("🔬 DÉMARRAGE DE L'ÉTUDE D'ABLATION")
    print("=" * 60)

    ablation_results = {}

    # Ajouter le full_model si fourni
    if main_model_evaluation is not None:
        ablation_results['BiLSTM-GA-Attn'] = {
            'config': {'use_bidirectional': True, 'use_attention': True, 'use_ga_optimization': True},
            'model_params': 'N/A',
            'evaluation': main_model_evaluation,
            'train_loss': float('inf'),
            'val_loss': float('inf')
        }
        print("✅ BiLSTM-GA-Attn ajouté")

    # Modèles d'ablation
    for mode_name, ablation_config in ABLATION_MODES.items():
        if mode_name == 'BiLSTM-GA-Attn' and main_model_evaluation is not None:
            continue  # Déjà ajouté

        print(f"\n🧪 {mode_name.upper()}")
        print(f"   Configuration: {ablation_config}")

        if ablation_config['use_ga_optimization']:
            print("   🧬 Optimisation GA...")
            ga_optimizer = GeneticAlgorithmOptimizer()
            best_params = ga_optimizer.optimize(X_train, X_test, y_train, y_test, mask_train, mask_test)
        else:
            best_params = {
                'hidden_size': HIDDEN_SIZE, 'num_layers': 2, 'dropout': 0.3,
                'learning_rate': 0.001, 'weight_decay': 1e-5, 'batch_size': BATCH_SIZE
            }
            print("   ⚙️  Paramètres par défaut")

        model, train_losses, val_losses = train_ablation_model(
            X_train, X_test, y_train, y_test, mask_train, mask_test,
            ablation_config, best_params, epochs=30
        )

        evaluation_results = evaluate_ablation_model(
            model, segments_df, segment_scalers, segment_metadata, num_segments=10
        )

        ablation_results[mode_name] = {
            'config': ablation_config,
            'model_params': sum(p.numel() for p in model.parameters()),
            'evaluation': evaluation_results,
            'train_loss': train_losses[-1] if train_losses else float('inf'),
            'val_loss': val_losses[-1] if val_losses else float('inf')
        }

        print(f"✅ {mode_name} terminé")

    return ablation_results

def analyze_ablation_results(ablation_results):
    """Analyse les résultats avec métriques RMSE, R² et DTW uniquement"""
    print("\n📊 ANALYSE DES RÉSULTATS - RMSE, R², DTW")
    print("=" * 70)

    comparison_data = []

    for mode_name, results in ablation_results.items():
        if results['evaluation'] and len(results['evaluation']) > 0:
            metrics_df = pd.DataFrame(results['evaluation'])

            # Filtrer les métriques valides
            valid_metrics = metrics_df[
                (metrics_df['position_rmse_m'] != float('inf')) &
                (metrics_df['position_rmse_m'].notna()) &
                (metrics_df['r2_score'] != float('-inf'))
            ]

            if len(valid_metrics) > 0:
                # Récupérer toutes les erreurs de position pour les tests statistiques
                all_position_errors = []
                for eval_result in results['evaluation']:
                    if 'position_errors' in eval_result:
                        all_position_errors.extend(eval_result['position_errors'])

                # Effectuer les tests statistiques
                stats_results = perform_statistical_tests(all_position_errors, f"Erreurs {mode_name}")

                comparison_data.append({
                    'mode': mode_name,
                    # Métriques originales
                    'position_rmse_m': valid_metrics['position_rmse_m'].mean(),
                    'r2_score': valid_metrics['r2_score'].mean(),
                    'dtw_m': valid_metrics['dtw_m'].mean(),
                    # Métriques normalisées
                    'position_rmse_norm': valid_metrics['position_rmse_norm'].mean(),
                    'r2_norm': valid_metrics['r2_norm'].mean(),
                    'dtw_norm': valid_metrics['dtw_norm'].mean(),
                    # Tests statistiques
                    'mean': stats_results['mean'],
                    'std': stats_results['std'],
                    'ks_stat': stats_results['ks_stat'],
                    'ks_pvalue': stats_results['ks_pvalue'],
                    'sw_stat': stats_results['sw_stat'],
                    'sw_pvalue': stats_results['sw_pvalue'],
                    'chi2_stat': stats_results['chi2_stat'],
                    'chi2_pvalue': stats_results['chi2_pvalue'],
                    'gaussian_fit': stats_results['gaussian_fit'],
                    'model_params': results['model_params'],
                    'val_loss': results['val_loss'],
                    'n_segments': len(valid_metrics)
                })

    comparison_df = pd.DataFrame(comparison_data)
    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values('position_rmse_norm')

    return comparison_df

def display_selected_metrics(comparison_df):
    """Affiche uniquement les métriques RMSE, R² et DTW"""
    print("\n🎯 MÉTRIQUES SÉLECTIONNÉES (0-1) - Plus bas = meilleur (sauf R²)")
    print("=" * 80)

    for _, row in comparison_df.iterrows():
        print(f"\n🔹 {row['mode'].upper()}:")
        print(f"   📍 RMSE Normalisé:  {row['position_rmse_norm']:.3f}")
        print(f"   📊 R² Normalisé:    {row['r2_norm']:.3f}")
        print(f"   🎯 DTW Normalisé:   {row['dtw_norm']:.3f}")

        # Gérer les valeurs de val_loss
        val_loss = row['val_loss']
        if isinstance(val_loss, (int, float)) and val_loss != float('inf'):
            print(f"   ⚡ Val Loss:        {val_loss:.6f}")
        else:
            print(f"   ⚡ Val Loss:        {val_loss}")

        # Afficher les valeurs originales pour référence
        print(f"   📍 RMSE (m):       {row['position_rmse_m']:.1f} m")
        print(f"   📊 R²:             {row['r2_score']:.3f}")
        print(f"   🎯 DTW (m):        {row['dtw_m']:.1f} m")

        if isinstance(row['model_params'], (int, float)):
            params_str = f"{row['model_params']:,}"
        else:
            params_str = str(row['model_params'])
        print(f"   🔧 Paramètres:      {params_str}")
        print(f"   📊 Segments:        {row['n_segments']}")

def display_statistical_tests(comparison_df):
    """Affiche les résultats des tests statistiques"""
    print("\n📊 TESTS STATISTIQUES DE NORMALITÉ")
    print("=" * 100)
    print(f"{'Modèle':<20} {'Gaussian':<10} {'Mean(µ)':<10} {'Std(σ)':<10} {'KS-Stat':<10} {'KS-PValue':<10} {'SW-Stat':<10} {'SW-PValue':<10} {'Chi2-Stat':<10} {'Chi2-PValue':<10}")
    print("-" * 100)

    for _, row in comparison_df.iterrows():
        gaussian = "✓" if row['gaussian_fit'] else "✗"
        print(f"{row['mode']:<20} {gaussian:<10} {row['mean']:.1f}{'':<9} {row['std']:.1f}{'':<9} "
              f"{row['ks_stat']:.3f}{'':<7} {row['ks_pvalue']:.3f}{'':<7} "
              f"{row['sw_stat']:.3f}{'':<7} {row['sw_pvalue']:.3f}{'':<7} "
              f"{row['chi2_stat']:.3f}{'':<7} {row['chi2_pvalue']:.3f}")

def plot_statistical_results(comparison_df):
    """Visualise les résultats des tests statistiques"""
    if comparison_df.empty:
        print("❌ Aucune donnée à visualiser")
        return

    # Graphique des distributions d'erreurs
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Histogramme des erreurs avec courbe normale
    for i, (_, row) in enumerate(comparison_df.iterrows()):
        if not np.isnan(row['mean']) and not np.isnan(row['std']):
            x = np.linspace(0, row['mean'] + 3*row['std'], 100)
            y = norm.pdf(x, row['mean'], row['std'])
            axes[0,0].plot(x, y, label=f"{row['mode']} (µ={row['mean']:.1f}, σ={row['std']:.1f})", linewidth=2)

    axes[0,0].set_title('Distribution des Erreurs - Ajustement Gaussien')
    axes[0,0].set_xlabel('Erreur (m)')
    axes[0,0].set_ylabel('Densité de probabilité')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # 2. P-values des tests KS
    models = comparison_df['mode']
    ks_pvalues = comparison_df['ks_pvalue']
    sw_pvalues = comparison_df['sw_pvalue']

    x = np.arange(len(models))
    width = 0.35

    axes[0,1].bar(x - width/2, ks_pvalues, width, label='Kolmogorov-Smirnov', alpha=0.7)
    axes[0,1].bar(x + width/2, sw_pvalues, width, label='Shapiro-Wilk', alpha=0.7)
    axes[0,1].axhline(y=0.05, color='r', linestyle='--', label='Seuil α=0.05')
    axes[0,1].set_title('P-values des Tests de Normalité')
    axes[0,1].set_xlabel('Modèles')
    axes[0,1].set_ylabel('P-value')
    axes[0,1].set_xticks(x)
    axes[0,1].set_xticklabels(models, rotation=45)
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    # 3. Moyenne et écart-type des erreurs
    means = comparison_df['mean']
    stds = comparison_df['std']

    bars = axes[1,0].bar(models, means, yerr=stds, capsize=5, alpha=0.7, color='skyblue', error_kw={'elinewidth': 2})
    axes[1,0].set_title('Moyenne et Écart-type des Erreurs')
    axes[1,0].set_xlabel('Modèles')
    axes[1,0].set_ylabel('Erreur (m)')
    axes[1,0].tick_params(axis='x', rotation=45)
    axes[1,0].grid(True, alpha=0.3)

    # Ajouter les valeurs sur les barres
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        axes[1,0].text(bar.get_x() + bar.get_width()/2., height + stds.iloc[bars.index(bar)] + 5,
                      f'{mean:.1f}', ha='center', va='bottom')

    # 4. Statuts d'ajustement gaussien
    gaussian_fit = comparison_df['gaussian_fit'].astype(int)
    colors = ['red' if not fit else 'green' for fit in comparison_df['gaussian_fit']]

    bars = axes[1,1].bar(models, gaussian_fit, color=colors, alpha=0.7)
    axes[1,1].set_title('Ajustement à la Distribution Gaussienne')
    axes[1,1].set_xlabel('Modèles')
    axes[1,1].set_ylabel('Ajustement (0=Non, 1=Oui)')
    axes[1,1].set_yticks([0, 1])
    axes[1,1].set_yticklabels(['Non', 'Oui'])
    axes[1,1].tick_params(axis='x', rotation=45)
    axes[1,1].grid(True, alpha=0.3)

    # Ajouter les pourcentages
    for bar, fit in zip(bars, comparison_df['gaussian_fit']):
        height = bar.get_height()
        axes[1,1].text(bar.get_x() + bar.get_width()/2., height/2,
                      'Gaussien' if fit else 'Non-gaussien',
                      ha='center', va='center', color='white', fontweight='bold')

    plt.tight_layout()
    plt.savefig('statistical_analysis_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_selected_results(comparison_df):
    """Visualise uniquement les métriques RMSE, R² et DTW"""
    if comparison_df.empty:
        print("❌ Aucune donnée à visualiser")
        return

    metrics_norm = ['position_rmse_norm', 'r2_norm', 'dtw_norm']
    metric_names = ['RMSE Normalisé', 'R² Normalisé', 'DTW Normalisé']

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    colors = plt.cm.Set3(np.linspace(0, 1, len(comparison_df)))

    for i, (metric, name) in enumerate(zip(metrics_norm, metric_names)):
        bars = axes[i].bar(comparison_df['mode'], comparison_df[metric], color=colors, alpha=0.8)
        axes[i].set_title(f'{name}\n(Plus {"haut" if metric == "r2_norm" else "bas"} = meilleur)', fontsize=12)
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, alpha=0.3)

        if metric == 'r2_norm':  # Pour R², plus haut = meilleur
            axes[i].set_ylim(0, 1)
        else:  # Pour RMSE et DTW, plus bas = meilleur
            axes[i].set_ylim(0, 1)

        for bar in bars:
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    plt.suptitle('ÉTUDE D\'ABLATION - COMPARAISON DES MODÈLES', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('ablation_study_selected_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Fonction principale"""
    print("🚢 SYSTÈME DE RECONSTRUCTION BiLSTM - ÉTUDE D'ABLATION COMPLÈTE")
    print("=" * 70)

    # CHARGEMENT DES DONNÉES
    try:
        from google.colab import files
        import pandas as pd

        print("📁 Téléchargement du fichier...")
        uploaded = files.upload()

        # Trouver le nom du fichier uploadé
        filename = list(uploaded.keys())[0]
        segments_df = pd.read_csv(filename)
        print(f"✅ Données chargées: {segments_df.shape[0]} points, {segments_df['SEGMENT_ID'].nunique()} segments")

    except Exception as e:
        print(f"❌ Erreur chargement: {e}")
        print("📁 Utilisation des données simulées...")
        # Créer des données simulées pour tester
        segments_df = create_sample_data()
        print(f"✅ Données simulées créées: {segments_df.shape[0]} points, {segments_df['SEGMENT_ID'].nunique()} segments")

    # Préparation des données
    (X_train, X_test, y_train, y_test, mask_train, mask_test,
     segment_scalers, segment_metadata) = prepare_bilstm_data_normalized(segments_df)

    # Optimisation GA pour BiLSTM-GA-Attn
    print("\n🎯 PHASE 1: OPTIMISATION BiLSTM-GA-Attn")
    ga_optimizer = GeneticAlgorithmOptimizer()
    best_params = ga_optimizer.optimize(X_train, X_test, y_train, y_test, mask_train, mask_test)

    # Entraînement full model (BiLSTM-GA-Attn)
    print("\n🎯 PHASE 2: ENTRAÎNEMENT BiLSTM-GA-Attn")
    main_model, train_losses, val_losses = train_bilstm_model(
        X_train, X_test, y_train, y_test, mask_train, mask_test, best_params, EPOCHS
    )

    # Évaluation full model
    print(f"\n🎯 PHASE 3: ÉVALUATION BiLSTM-GA-Attn")
    full_model_results = evaluate_ablation_model(main_model, segments_df, segment_scalers, segment_metadata, 15)

    # Ablation study pour les 5 modèles
    print(f"\n🎯 PHASE 4: ÉTUDE D'ABLATION COMPLÈTE")
    ablation_results = run_ablation_study(
        segments_df, X_train, X_test, y_train, y_test, mask_train, mask_test,
        segment_scalers, segment_metadata, full_model_results
    )

    # Analyse des résultats
    comparison_df = analyze_ablation_results(ablation_results)

    # Affichage des résultats
    display_selected_metrics(comparison_df)
    display_statistical_tests(comparison_df)

    # Visualisations
    plot_selected_results(comparison_df)
    plot_statistical_results(comparison_df)

    # Sauvegarde des résultats
    print(f"\n💾 SAUVEGARDE DES RÉSULTATS...")
    comparison_df.to_csv('ablation_study_results.csv', index=False)

    with open('ablation_study_summary.json', 'w') as f:
        json.dump(ablation_results, f, indent=2, default=str)

    print("✅ RÉSULTATS SAUVEGARDÉS:")
    print("   - ablation_study_results.csv")
    print("   - ablation_study_summary.json")
    print("   - ablation_study_selected_metrics.png")
    print("   - statistical_analysis_results.png")

    print("\n" + "=" * 70)
    print("✅ PROCESSUS TERMINÉ AVEC SUCCÈS!")
    print("=" * 70)

def create_sample_data():
    """Crée des données d'exemple si aucun fichier n'est uploadé"""
    np.random.seed(42)
    n_segments = 10
    points_per_segment = 200

    segments = []
    for seg_id in range(n_segments):
        base_lat = 45.0 + np.random.uniform(-5, 5)
        base_lon = -5.0 + np.random.uniform(-5, 5)

        for i in range(points_per_segment):
            segments.append({
                'SEGMENT_ID': f'SEG_{seg_id:03d}',
                'UTC': f'2024-01-01 {i:02d}:00:00',
                'LATITUDE': base_lat + np.random.normal(0, 0.01),
                'LONGITUDE': base_lon + np.random.normal(0, 0.01),
                'SOG': np.random.uniform(0, 20),
                'COG': np.random.uniform(0, 360)
            })

    return pd.DataFrame(segments)

if __name__ == "__main__":
    main()