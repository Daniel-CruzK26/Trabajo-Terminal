import matplotlib.pyplot as plt
import pandas as pd
import os

def leer_datos(archivo):
    x_coords = []
    y_coords = []
    
    with open(archivo, 'r') as f:
        lineas = f.readlines()
        
        inicio_datos = False
        for linea in lineas:
            linea = linea.strip()
            if not linea:
                continue
                
            partes = linea.split()
            
            # Detectamos el inicio de datos (punto 0), pero saltamos agregarlo a x_coords y_coords
            if not inicio_datos and partes[0] == '0' and len(partes) >= 3:
                inicio_datos = True
                continue # Omitimos el punto 0
                
            if inicio_datos and len(partes) >= 3:
                try:
                    # partes[0] es el ID del nodo, partes[1] es X, partes[2] es Y
                    x_coords.append(float(partes[1]))
                    y_coords.append(float(partes[2]))
                except ValueError:
                    pass
                
    return x_coords, y_coords

def graficar_multiples_archivos(archivos):
    # Crear una figura con 1 fila y 3 columnas (diferentes gráficas)
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, archivo in enumerate(archivos):
        ax = axs[i]
        
        try:
            x, y = leer_datos(archivo)
            
            if not x or not y:
                ax.set_title(f"Sin datos: {archivo}")
                continue

            # Graficamos los clientes (sin el punto 0)
            ax.scatter(x, y, c='black', marker='o', s=30, label='Clientes')
                
            # Extraer el nombre de la instancia (ej. c108) para el título
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.grid(True, linestyle='--', alpha=0.6)
            
            
        except FileNotFoundError:
            ax.set_title(f"Archivo no encontrado:\n{archivo}", color='red')
            
    plt.tight_layout()
    
    nombre_salida = 'grafica_multiple.png'
    plt.savefig(nombre_salida, dpi=300, bbox_inches='tight')
    print(f"Gráfica guardada exitosamente como '{nombre_salida}'")

def graficar_csv_categorias(archivo):
    try:
        df = pd.read_csv(archivo)
        
        # Separar clientes y depósito para graficarlos distinto
        df_clientes = df[df['CUST NO.'] != 0]
        df_deposito = df[df['CUST NO.'] == 0]
        
        plt.figure(figsize=(10, 8))
        
        # Nodos clientes coloreados por categoría
        scatter = plt.scatter(df_clientes['XCOORD.'], df_clientes['YCOORD.'], 
                              c=df_clientes['Category'], cmap='tab10', 
                              marker='o', s=60, alpha=0.8, edgecolor='black', zorder=2)
        
        # El depósito resaltado
        if not df_deposito.empty:
            plt.scatter(df_deposito['XCOORD.'], df_deposito['YCOORD.'], 
                        c='white', marker='s', s=150, label='Depósito (0)', 
                        edgecolors='red', linewidth=3, zorder=3)
            plt.legend()
            
        cbar = plt.colorbar(scatter)
        cbar.set_label('Categoría / Cluster')
        
        nombre_base = os.path.basename(archivo)
        plt.title(f'Nodos agrupados por Categoría - {nombre_base}', fontsize=14)
        plt.xlabel('X (XCOORD)')
        plt.ylabel('Y (YCOORD)')
        plt.grid(True, linestyle='--', alpha=0.6, zorder=1)
        
        nombre_salida = f'grafica_categorias_{nombre_base.replace(".csv", ".png")}'
        plt.savefig(nombre_salida, dpi=300, bbox_inches='tight')
        print(f"Gráfica de clusters guardada exitosamente como '{nombre_salida}'")
        
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {archivo}")
    except Exception as e:
        print(f"Error al procesar el archivo CSV: {e}")

if __name__ == '__main__':
    archivo_csv = 'data/rc25.csv'
    graficar_csv_categorias(archivo_csv)