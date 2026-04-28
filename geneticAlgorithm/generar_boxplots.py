import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(base_path):
    data = []
    nodos_list = ['25 nodos', '50 nodos', '100 nodos']
    rutas_list = ['1 ruta', '3 rutas']
    
    for nodos in nodos_list:
        for rutas in rutas_list:
            file_path = os.path.join(base_path, nodos, rutas, 'metricas_individuales.json')
            if os.path.exists(file_path):
                with open(file_path, 'r') as f:
                    metrics = json.load(f)
                    for run in metrics:
                        run['Nodos'] = int(nodos.split()[0])  # Just the number
                        run['Rutas'] = int(rutas.split()[0])  # Just the number
                        data.append(run)
            else:
                print(f"Warning: File not found {file_path}")
                
    return pd.DataFrame(data)

def generate_boxplots(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    metrics = ['IGD', 'Hypervolume', 'Spacing']
    
    for metric in metrics:
        plt.figure(figsize=(10, 6))
        ax = sns.boxplot(data=df, x='Nodos', y=metric, hue='Rutas', palette="Set2")
        
        plt.title(f'Distribución de {metric} por Tamaño del Grafo y Número de Rutas', fontsize=14)
        plt.xlabel('Número de Nodos', fontsize=12)
        plt.ylabel(metric, fontsize=12)
        
        # Adjust legend
        plt.legend(title='Número de Rutas')
        
        # Save plot
        output_path = os.path.join(output_dir, f'boxplot_{metric.lower()}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gráfica guardada: {output_path}")

if __name__ == '__main__':
    base_dir = '/Users/daniel_k26/Documents/Docs/Engineering/Trabajo Terminal/Workspace/geneticAlgorithm/GA_results'
    df = load_data(base_dir)
    
    if not df.empty:
        print(f"Datos cargados correctamente: {len(df)} registros.")
        generate_boxplots(df, base_dir)
    else:
        print("No se encontraron datos.")
