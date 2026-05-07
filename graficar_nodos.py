import pandas as pd
import matplotlib.pyplot as plt

def graficar_nodos(csv_file, output_file):
    # Cargar los datos
    df = pd.read_csv(csv_file)
    
    # Crear la figura
    plt.figure(figsize=(10, 8))
    
    # Definir colores para las categorías
    colores = {
        0: 'black',      # Depósito
        1: '#1f77b4',    # Azul
        2: '#ff7f0e',    # Naranja
        3: '#2ca02c',    # Verde
        4: '#d62728',    # Rojo
        5: '#9467bd'     # Morado
    }
    
    # Etiquetas para la leyenda
    etiquetas = {
        0: 'Depósito (Cat 0)',
        1: 'Categoría 1',
        2: 'Categoría 2',
        3: 'Categoría 3',
        4: 'Categoría 4',
        5: 'Categoría 5'
    }
    
    # Graficar cada categoría por separado para construir la leyenda
    for categoria in sorted(df['Category'].unique()):
        subset = df[df['Category'] == categoria]
        
        # El depósito tiene un marcador de estrella, los demás son círculos
        if categoria == 0:
            plt.scatter(subset['XCOORD.'], subset['YCOORD.'], 
                        c=colores.get(categoria, 'gray'), 
                        marker='*', s=200, label=etiquetas.get(categoria, f'Cat {categoria}'), 
                        zorder=5, edgecolors='black')
        else:
            plt.scatter(subset['XCOORD.'], subset['YCOORD.'], 
                        c=colores.get(categoria, 'gray'), 
                        marker='o', s=60, label=etiquetas.get(categoria, f'Cat {categoria}'), 
                        alpha=0.8, edgecolors='black')
            
    # Configurar título y ejes
    num_nodos = len(df) - 1 # Sin contar el depósito
    plt.title(f'Visualización de {num_nodos} Nodos por Categoría ({csv_file})')
    plt.xlabel('Coordenada X')
    plt.ylabel('Coordenada Y')
    
    # Leyenda
    plt.legend(title='Categorías', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Cuadrícula y ajuste
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    # Guardar y cerrar
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Gráfica guardada en: {output_file}")
    plt.close()

if __name__ == "__main__":
    graficar_nodos('data/rc25.csv', 'rc25_nodos.png')
    graficar_nodos('data/rc50.csv', 'rc50_nodos.png')
    graficar_nodos('data/rc100.csv', 'rc100_nodos.png')
