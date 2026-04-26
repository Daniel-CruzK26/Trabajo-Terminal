import os
import random

def procesar_archivo(ruta_txt):
    if not os.path.exists(ruta_txt):
        print(f"No se encontró el archivo: {ruta_txt}")
        return

    ruta_csv = ruta_txt.replace('.txt', '.csv')
    
    with open(ruta_txt, 'r') as f:
        lineas = f.readlines()
        
    inicio_datos = 0
    for i, linea in enumerate(lineas):
        if 'CUST NO.' in linea:
            inicio_datos = i + 1
            break
            
    if inicio_datos == 0 or inicio_datos >= len(lineas):
        print(f"No se pudo encontrar el encabezado CUST NO. en {ruta_txt}")
        return

    with open(ruta_csv, 'w') as f:
        f.write("CUST NO.,Category,XCOORD.,YCOORD.,READY TIME,DUE DATE,SERVICE TIME,DEMAND\n")
        
        for linea in lineas[inicio_datos:]:
            linea = linea.strip()
            if not linea:
                continue
            
            partes = linea.split()
            if len(partes) < 7:
                continue
                
            cust_no = partes[0]
            xcoord = partes[1]
            ycoord = partes[2]
            demand = partes[3]
            ready_time = partes[4]
            due_date = partes[5]
            service_time = partes[6]
            
            category = random.randint(1, 5)
            
            nueva_linea = f"{cust_no},{category},{xcoord},{ycoord},{ready_time},{due_date},{service_time},{demand}\n"
            f.write(nueva_linea)
            
    print(f"Convertido existosamente: {ruta_txt} -> {ruta_csv}")

if __name__ == '__main__':
    directorio_actual = os.path.dirname(os.path.abspath(__file__))
    
    archivos_a_procesar = [
        'data/c101.txt',
        'data/r101.txt',
        'data/rc101.txt'
    ]
    
    for archivo in archivos_a_procesar:
        ruta_completa = os.path.join(directorio_actual, archivo)
        procesar_archivo(ruta_completa)
