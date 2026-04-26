import pandas as pd
from sklearn.cluster import DBSCAN
import random

def categorize_rc_clusters():
    filepath = 'data/rc101.csv'
    df = pd.read_csv(filepath)
    
    # Índices de clientes (ignorar depósito 0)
    clientes_idx = df['CUST NO.'] != 0
    X = df.loc[clientes_idx, ['XCOORD.', 'YCOORD.']].values
    
    # eps=5 detecta perfectamente los 5 clusters y deja ~50 nodos como ruido (aleatorios)
    dbscan = DBSCAN(eps=5, min_samples=3)
    labels = dbscan.fit_predict(X)
    
    unique_labels = sorted(list(set(labels)))
    if -1 in unique_labels:
        unique_labels.remove(-1)
        
    print(f"Encontrados {len(unique_labels)} clusters físicos.")
    print(f"Nodos aleatorios (ruido): {list(labels).count(-1)}")
    
    # Asignar cada uno de los 5 clusters a una categoría unica
    cluster_to_cat = {}
    for i, label in enumerate(unique_labels):
        cluster_to_cat[label] = (i % 5) + 1  # Categoría 1 a 5
    
    nuevas_categorias = []
    for lbl in labels:
        if lbl != -1:
            # Pertenecen a un cluster bien definido
            nuevas_categorias.append(cluster_to_cat[lbl])
        else:
            # Son parte de los nodos aleatorios, categoría al azar 1-5
            nuevas_categorias.append(random.randint(1, 5))
            
    # Aplicar la nueva categoría
    df.loc[clientes_idx, 'Category'] = nuevas_categorias
    
    # Depósito
    df.loc[df['CUST NO.'] == 0, 'Category'] = 0
    df['Category'] = df['Category'].astype(int)
    
    df.to_csv(filepath, index=False)
    print(f"Archivo {filepath} actualizado con las nuevas categorías aleatorias/agrupadas.")

if __name__ == '__main__':
    # Configurar la semilla aleatoria para resultados reproducibles (opcional pero util)
    random.seed(42)
    categorize_rc_clusters()
