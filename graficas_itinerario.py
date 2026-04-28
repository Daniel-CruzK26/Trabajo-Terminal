import matplotlib.pyplot as plt
import numpy as np

def graficar_itinerario(individuo, df_nodos, nombre_archivo):
    """
    Grafica un individuo (itinerario compuesto de varias rutas) sobre el mapa de nodos.
    
    Args:
        individuo (list of list of int): El individuo a graficar (lista de rutas, donde cada ruta es una lista de nodos).
        df_nodos (pd.DataFrame): DataFrame con la información de los nodos (XCOORD., YCOORD., Category).
        nombre_archivo (str): Nombre del archivo para guardar la imagen generada.
    """
    plt.figure(figsize=(10, 8))
    
    # 1. Extraer coordenadas
    x_coords = df_nodos['XCOORD.'].values
    y_coords = df_nodos['YCOORD.'].values
    categorias = df_nodos['Category'].values
    
    # 2. Graficar todos los nodos en un color suave (gris) de fondo
    # Diferenciar el depósito (nodo 0) de los demás
    plt.scatter(x_coords[1:], y_coords[1:], c='lightgray', marker='o', s=30, label='Nodos no visitados')
    plt.scatter(x_coords[0], y_coords[0], c='black', marker='*', s=200, label='Depósito (0)', zorder=5)
    
    # Colores para las distintas rutas
    colores_rutas = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    # 3. Graficar cada ruta
    for i, ruta in enumerate(individuo):
        if not ruta:
            continue
            
        color = colores_rutas[i % len(colores_rutas)]
        
        # Secuencia completa de nodos de la ruta: [0, nodo_1, nodo_2, ..., 0]
        ruta_completa = [0] + ruta + [0]
        
        # Coordenadas X e Y para la ruta
        x_ruta = [x_coords[nodo] for nodo in ruta_completa]
        y_ruta = [y_coords[nodo] for nodo in ruta_completa]
        
        # Dibujar líneas de la ruta
        plt.plot(x_ruta, y_ruta, color=color, linestyle='-', linewidth=2, alpha=0.8, label=f'Ruta {i+1}')
        
        # Dibujar flechas para indicar la dirección
        for j in range(len(ruta_completa) - 1):
            nodo_origen = ruta_completa[j]
            nodo_destino = ruta_completa[j+1]
            dx = x_coords[nodo_destino] - x_coords[nodo_origen]
            dy = y_coords[nodo_destino] - y_coords[nodo_origen]
            
            # Usar annotate para dibujar una flecha en el centro del segmento
            plt.annotate('', xy=(x_coords[nodo_destino], y_coords[nodo_destino]), 
                         xytext=(x_coords[nodo_origen], y_coords[nodo_origen]),
                         arrowprops=dict(arrowstyle="->", color=color, lw=1.5, alpha=0.8))
        
        # Resaltar los nodos visitados en esta ruta
        x_visitados = [x_coords[nodo] for nodo in ruta]
        y_visitados = [y_coords[nodo] for nodo in ruta]
        plt.scatter(x_visitados, y_visitados, color=color, edgecolors='black', s=60, zorder=4)
        
        # Anotar el orden de visita (opcional)
        for j, nodo in enumerate(ruta):
            plt.annotate(str(nodo), (x_coords[nodo], y_coords[nodo]), 
                         textcoords="offset points", xytext=(0,5), ha='center', fontsize=8,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=1, alpha=0.8))
    
    plt.title("Visualización del Itinerario")
    plt.xlabel("Coordenada X")
    plt.ylabel("Coordenada Y")
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.0))
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # Guardar la gráfica
    plt.savefig(nombre_archivo, dpi=300, bbox_inches='tight')
    plt.close()
