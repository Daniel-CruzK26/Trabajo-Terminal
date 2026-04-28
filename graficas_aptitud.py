import matplotlib.pyplot as plt

def graficar_aptitud(fitness_poblacion, frentes_pareto=None, filename='grafica_aptitud.png'):
    """
    Grafica la aptitud de los individuos de la población.
    Eje X: Costo de cada individuo (Minimizar)
    Eje Y: Profit de cada individuo (Maximizar)
    
    Si se proporcionan los frentes de Pareto, grafica cada frente con un color distinto
    y conecta sus puntos para visualizar las fronteras.
    """
    plt.figure(figsize=(9, 6))
    
    if frentes_pareto:
        # Paleta de colores para diferenciar cada frente
        colores = ['red', 'blue', 'green', 'darkorange', 'purple', 'cyan', 'magenta', 'gold', 'brown', 'pink']
        
        for i, frente in enumerate(frentes_pareto):
            profits_frente = [fitness_poblacion[idx][0] for idx in frente]
            costos_frente = [fitness_poblacion[idx][1] for idx in frente]
            
            color_act = colores[i % len(colores)]
            
            # Dibujar los puntos del frente
            plt.scatter(costos_frente, profits_frente, 
                        color=color_act, alpha=0.8, edgecolors='black', s=100, 
                        label=f'Frente {i+1}')
            
            # Conectar los puntos secuencialmente (ordenados por Costo)
            puntos_ordenados = sorted(zip(costos_frente, profits_frente))
            xc = [p[0] for p in puntos_ordenados]
            yc = [p[1] for p in puntos_ordenados]
            plt.plot(xc, yc, color=color_act, alpha=0.4, linestyle='-')
            
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        # Si no hay frentes, graficar todos los puntos del mismo color
        profits = [f[0] for f in fitness_poblacion]
        costos = [f[1] for f in fitness_poblacion]
        plt.scatter(costos, profits, c='dodgerblue', alpha=0.8, edgecolors='black', s=100)
    
    plt.title('Clasificación de Frentes de Pareto (Profit vs Costo)')
    plt.xlabel('Costo (Distancia Recorrida)')
    plt.ylabel('Profit (Beneficio Acumulado)')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Resaltar que es un problema donde la esquina superior izquierda es el ideal
    plt.tight_layout()
    plt.savefig(f"geneticAlgorithm/GA_results/{filename}", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Gráfica guardada como '{filename}'.")

def graficar_evolucion(historial_graficas):
    """
    Toma un diccionario con el historial de evaluaciones y traza subgráficos múltiples.
    historial_graficas = { generacion: (fitness_poblacion, frentes_pareto) }
    """
    generaciones = sorted(list(historial_graficas.keys()))
    num_graficas = len(generaciones)
    
    # Preparamos un plot de 2x2
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Evolución del Algoritmo Genético (Frentes de Pareto)', fontsize=16)
    
    colores = ['red', 'blue', 'green', 'darkorange', 'purple', 'cyan', 'magenta', 'gold', 'brown', 'pink']
    
    for i, gen in enumerate(generaciones):
        if i >= 4:
            break # Por seguridad, solo usamos máximo 4 cuadrantes
            
        ax = axs[i // 2, i % 2]
        fitness_poblacion, frentes_pareto = historial_graficas[gen]
        
        if frentes_pareto:
            for j, frente in enumerate(frentes_pareto):
                profits_frente = [fitness_poblacion[idx][0] for idx in frente]
                costos_frente = [fitness_poblacion[idx][1] for idx in frente]
                
                color_act = colores[j % len(colores)]
                
                # Puntos
                ax.scatter(costos_frente, profits_frente, 
                            color=color_act, alpha=0.7, edgecolors='black', s=40,
                            label=f'F {j+1}' if j < 5 else "") # solo leyendas de primeros 5 frentes
                
                # Lineas
                puntos_ordenados = sorted(zip(costos_frente, profits_frente))
                xc = [p[0] for p in puntos_ordenados]
                yc = [p[1] for p in puntos_ordenados]
                ax.plot(xc, yc, color=color_act, alpha=0.4, linestyle='-')
        else:
            profits = [f[0] for f in fitness_poblacion]
            costos = [f[1] for f in fitness_poblacion]
            ax.scatter(costos, profits, c='dodgerblue', alpha=0.7, edgecolors='black', s=40)
            
        ax.set_title(f'Generación {gen}')
        ax.set_xlabel('Costo')
        ax.set_ylabel('Profit')
        ax.grid(True, linestyle='--', alpha=0.6)
        
    plt.tight_layout()
    # Ajuste para evitar choque con el título principal
    fig.subplots_adjust(top=0.92) 
    plt.savefig('grafica_evolucion.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Gráfica guardada como 'grafica_evolucion.png'.")
