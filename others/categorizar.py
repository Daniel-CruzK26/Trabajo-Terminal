import pandas as pd
from sklearn.cluster import DBSCAN

def categorize_clusters():
    filepath = 'data/c101.csv'
    df = pd.read_csv(filepath)
    
    # Obtenemos los índices de los clientes
    clientes_idx = df['CUST NO.'] != 0
    X = df.loc[clientes_idx, ['XCOORD.', 'YCOORD.']].values
    
    # DBSCAN con eps=10 encuentra 9-10 clusters físicos, como se espera
    dbscan = DBSCAN(eps=10, min_samples=2)
    labels = dbscan.fit_predict(X)
    
    unique_labels = sorted(list(set(labels)))
    if -1 in unique_labels:
        unique_labels.remove(-1)
        
    print(f"Encontrados {len(unique_labels)} clusters físicos.")
    
    # Mapeamos los clusters físicos a 5 categorías permitidas (1 a 5)
    mapping = {}
    for i, label in enumerate(unique_labels):
        mapping[label] = (i % 5) + 1  # 1 a 5
        
    mapping[-1] = 1 # Ruido a la 1
    
    nuevas_categorias = [mapping[lbl] for lbl in labels]
    df.loc[clientes_idx, 'Category'] = nuevas_categorias
    
    # Depósito
    df.loc[df['CUST NO.'] == 0, 'Category'] = 0
    df['Category'] = df['Category'].astype(int)
    
    df.to_csv(filepath, index=False)
    print(f"Archivo {filepath} actualizado con las nuevas categorías (1 a 5).")

if __name__ == '__main__':
    categorize_clusters()
